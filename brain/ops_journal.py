"""brain_v2.pkl 的「单一写者」操作日志。

为什么需要:brain_v2.pkl 只能由 consolidator_daemon 一家写(见 grpc_predict
里 _maybe_save 的说明)。仪表盘以前在 /api/feedback、/api/grow_brain、
/api/agi/autonomous_acquire、/api/consolidate 里直接 save() 或跑一轮巩固,
和 consolidator 争同一个文件:

  - 仪表盘写的改动,会被 consolidator 下一次用它自己内存里的旧大脑 save() 覆盖掉;
  - 反过来,仪表盘拿旧快照 save(),会把 consolidator 刚促入的新记忆冲掉。

现在仪表盘只往 `<brain>.ops.jsonl` 追加一行操作,consolidator 每轮先领走
(原子 rename)、在自己的大脑上重放、save() 成功后再删。

已知取舍:如果 consolidator 在 save() 之后、删除领取文件之前崩溃,下次启动会把
这批操作再放一遍(feedback 会多加一次)。比起静默丢数据,这个代价可以接受。
"""
import glob
import json
import os
import time

SUFFIX = ".ops.jsonl"
KNOWN_OPS = ("feedback", "grow", "add_memory", "consolidate")


def journal_path(brain_path):
    return brain_path + SUFFIX


def append_op(brain_path, op, **fields):
    """追加一条操作。返回写入的记录。"""
    if op not in KNOWN_OPS:
        raise ValueError(f"unknown op: {op}")
    rec = {"op": op, "ts": time.time(), **fields}
    line = json.dumps(rec, ensure_ascii=False)
    path = journal_path(brain_path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    return rec


def has_pending(brain_path):
    path = journal_path(brain_path)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    return bool(glob.glob(glob.escape(path) + ".claimed.*"))


def claim(brain_path, skip=()):
    """领走当前日志。返回 (ops, 领取文件列表)。

    先捡上次没处理完的领取文件(崩溃残留),再 rename 当前日志。
    rename 失败(Windows 上仪表盘正好开着文件)就这轮先不领,下轮再说。
    `skip` 里的领取文件照样返回,但不再读出操作(调用方已经重放过,只是还没 save 成功)。
    """
    path = journal_path(brain_path)
    files = sorted(glob.glob(glob.escape(path) + ".claimed.*"))
    if os.path.exists(path):
        dst = "%s.claimed.%d.%d" % (path, os.getpid(), time.time_ns())
        try:
            os.replace(path, dst)
            files.append(dst)
        except OSError:
            pass
    ops, usable = [], []
    for fp in files:
        if fp in skip:
            usable.append(fp)
            continue
        got = []
        try:
            # 断电 / 磁盘写满可能把末行截在半个汉字上,不能让它卡死整批
            with open(fp, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue          # 半行(写到一半断电)直接跳过
                    if isinstance(rec, dict) and rec.get("op") in KNOWN_OPS:
                        got.append(rec)
        except OSError:
            continue                      # 没读成就别交出去,否则会被当成处理完删掉
        ops += got
        usable.append(fp)
    return ops, usable


def release(files):
    """删除处理完的领取文件,返回确实已不在盘上的那些。"""
    gone = []
    for fp in files:
        try:
            os.remove(fp)
        except FileNotFoundError:
            pass
        except OSError:
            continue
        gone.append(fp)
    return gone


def apply(brain, ops):
    """在 brain 上重放操作。返回各类计数;consolidate 请求只计数不执行
    (由调用方决定怎么跑那一轮)。"""
    out = {"feedback": 0, "grow": 0, "add_memory": 0, "consolidate": 0,
           "skipped": 0, "consolidate_min_age": None}
    for rec in ops:
        op = rec.get("op")
        try:
            if op == "feedback":
                topic = rec.get("topic")
                delta = float(rec.get("delta", 0.0))
                if not topic or not (-1.0 <= delta <= 1.0):
                    out["skipped"] += 1
                    continue
                if brain.feedback(topic, delta) is None:
                    out["skipped"] += 1
                else:
                    out["feedback"] += 1
            elif op == "grow":
                delta = int(rec.get("delta", 0))
                if not (1 <= delta <= 4096):
                    out["skipped"] += 1
                    continue
                brain.grow_neurons(delta=delta, reason=str(rec.get("reason") or "journal"))
                out["grow"] += 1
            elif op == "add_memory":
                topic, content = rec.get("topic"), rec.get("content")
                if not topic or not content:
                    out["skipped"] += 1
                    continue
                brain.add_memory(
                    topic, content,
                    source=str(rec.get("source") or "journal"),
                    credibility=max(0.0, min(1.0, float(rec.get("credibility", 0.7)))),
                    meta=rec.get("meta") if isinstance(rec.get("meta"), dict) else None,
                    on_conflict="supersede",
                )
                out["add_memory"] += 1
            elif op == "consolidate":
                out["consolidate"] += 1
                age = rec.get("min_age_seconds")
                if isinstance(age, (int, float)) and age >= 0:
                    cur = out["consolidate_min_age"]
                    out["consolidate_min_age"] = int(age) if cur is None else min(cur, int(age))
        except Exception:
            out["skipped"] += 1
    return out
