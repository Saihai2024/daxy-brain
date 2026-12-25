"""回归测试:2026-12-25 全功能测试里复现出来的大脑核心 bug。

每个用例都先在修复前的代码上跑红过(复现方式见 PR 描述),修复后转绿。
全部用临时目录里的小脑,不碰 brain/models/brain_v2.pkl,不需要 PG。
"""
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import brain.daxy_agi_core as agi_core  # noqa: E402
from brain import ops_journal  # noqa: E402
from brain.cognitive_brain import CognitiveBrain  # noqa: E402

QA = {
    "光速是多少": "光速约每秒30万公里",
    "量子纠缠是什么": "量子纠缠是粒子间的非局域关联",
    "熵的定义": "熵是系统混乱度的量度",
    "图灵机是什么": "图灵机是一种抽象计算模型",
}


@pytest.fixture(autouse=True)
def _isolated_agi(tmp_path, monkeypatch):
    """AGI 引擎是进程级单例,状态文件默认写进仓库:每个用例换临时路径并重置。"""
    monkeypatch.setattr(agi_core, "DEFAULT_AGI_STATE_PATH", tmp_path / "agi_state.json")
    monkeypatch.setattr(agi_core, "_GLOBAL_AGI_ENGINE", None)
    yield


def _brain(tmp_path, name="b.pkl", qa=QA):
    b = CognitiveBrain(path=str(tmp_path / name))
    for t, c in qa.items():
        b.add_memory(t, c, source="test", dedup_threshold=None)
    return b


def test_long_topics_sharing_tail_get_distinct_keys_and_answers(tmp_path):
    tail = "的主要原理和实际应用场景有哪些呢"          # 恰好 16 字
    t1, t2 = "量子纠缠" + tail, "深度学习" + tail
    b = _brain(tmp_path, qa={t1: "A-量子", t2: "B-深度"})
    assert not np.array_equal(b.encode(t1), b.encode(t2))
    assert b.answer(t1, sampling=False)[0] == "A-量子"
    assert b.answer(t2, sampling=False)[0] == "B-深度"


def test_short_text_encoding_unchanged_by_v3(tmp_path):
    """≤16 字的文本,v3 编码必须与 v2 逐位相同(现有短 topic 记忆不受影响)。"""
    import brain.cognitive_brain as cb
    b = _brain(tmp_path)
    text = "量子纠缠是什么意思"
    chars = text[-cb.CONTEXT_LEN:]
    uni = np.zeros(cb.PERC_DIM, dtype=np.float32)
    for i, ch in enumerate(reversed(chars)):
        uni += (cb.CONTEXT_DECAY ** i) * b.perc(ch)
    uni /= np.linalg.norm(uni)
    bi = np.zeros(cb.PERC_DIM, dtype=np.float32)
    for j in range(len(chars) - 1):
        if chars[j:j + 2] not in cb._STOP_BIGRAMS:
            bi += b.perc("B|" + chars[j:j + 2])
    bi /= np.linalg.norm(bi)
    v2 = cb.BIGRAM_ALPHA * uni + (1 - cb.BIGRAM_ALPHA) * bi
    v2 /= np.linalg.norm(v2)
    np.testing.assert_allclose(b.context_vector(text), v2, rtol=1e-6, atol=1e-7)


def test_encoder_migration_rebuilds_key_buffer(tmp_path):
    b = _brain(tmp_path)
    b.save()
    raw = pickle.load(open(b.path, "rb"))
    raw["encoder_version"] = 1                       # 假装是旧编码器写的
    rng = np.random.default_rng(0)
    raw["keys_idx"] = [np.sort(rng.choice(b.assoc_dim, b.assoc_topk, replace=False)).astype(np.uint16)
                       for _ in raw["memory"]]
    pickle.dump(raw, open(b.path, "wb"))
    b2 = CognitiveBrain(path=b.path)
    K = b2._key_stack()
    expect = np.stack([b2.encode(m["topic"]) for m in b2.memory])
    assert np.array_equal(K, expect)
    assert all(b2.answer(t)[0] == c for t, c in QA.items())


def test_delta_from_other_encoder_version_is_rejected(tmp_path):
    a = _brain(tmp_path)
    a.save()
    reader = CognitiveBrain(path=a.path)
    a.add_memory("新增主题甲", "甲", source="test", dedup_threshold=None)
    a.save()
    d = pickle.load(open(a.path + ".delta", "rb"))
    d["encoder_version"] = 2
    pickle.dump(d, open(a.path + ".delta", "wb"))
    assert reader.apply_delta() == (False, 0)


def test_decay_unused_does_not_compound_across_calls(tmp_path):
    b = _brain(tmp_path, qa={"闲置主题": "闲置内容"})
    m = b.memory[0]
    m["credibility"], m["last_seen"] = 1.0, time.time() - 10 * 86400
    for _ in range(10):
        b.decay_unused()
    # 闲置 10 天 × 0.001/天 = 只该扣 0.01,不该是 10 次 × 0.01
    assert m["credibility"] == pytest.approx(0.99, abs=1e-4)


def test_answer_sampling_false_is_deterministic(tmp_path):
    b = CognitiveBrain(path=str(tmp_path / "b.pkl"))
    for i in range(3):
        b.add_memory("机器学习的定义", f"定义{i}", source="test", dedup_threshold=None)
    outs = {b.answer("机器学习的定义", sampling=False)[0] for _ in range(40)}
    assert len(outs) == 1


@pytest.mark.parametrize("prompt", [None, "", "   "])
def test_answer_empty_prompt(tmp_path, prompt):
    b = _brain(tmp_path)
    ans, dbg = b.answer(prompt)
    assert ans is None and dbg["reason"] == "empty_prompt"


def test_learn_dialogue_matches_long_topic(tmp_path):
    long_t = "长" * 300
    b = _brain(tmp_path, qa={long_t: "长内容"})
    b.memory[0]["credibility"] = 0.5
    b.learn_dialogue(long_t, "长内容")
    assert b.memory[0]["hits"] == 2


def test_agi_engine_follows_latest_brain(tmp_path):
    a = _brain(tmp_path, "a.pkl")
    _ = a.agi
    b = _brain(tmp_path, "b.pkl")
    assert b.agi.brain is b


# ---------------- 单一写者:操作日志 ----------------

def test_dashboard_feedback_survives_consolidator_save(tmp_path):
    """复现:仪表盘 feedback + save,consolidator 随后用自己的内存大脑 save,
    仪表盘的改动被覆盖。现在仪表盘只写日志,consolidator 重放后落盘。"""
    daemon = _brain(tmp_path)
    daemon.save()
    dash = CognitiveBrain(path=daemon.path)
    dash.feedback("熵的定义", -0.3)
    ops_journal.append_op(dash.path, "feedback", topic="熵的定义", delta=-0.3)
    # consolidator 本轮又促入一条新记忆
    daemon.add_memory("新促入的主题", "新内容", source="test", dedup_threshold=None)
    ops, files = ops_journal.claim(daemon.path)
    res = ops_journal.apply(daemon, ops)
    daemon.save()
    ops_journal.release(files)
    assert res["feedback"] == 1
    after = CognitiveBrain(path=daemon.path)
    m = next(x for x in after.memory if x["topic"] == "熵的定义")
    assert m["credibility"] == pytest.approx(0.7, abs=1e-6)
    assert any(x["topic"] == "新促入的主题" for x in after.memory)
    assert not ops_journal.has_pending(daemon.path)


def test_journal_add_memory_grow_and_bad_lines(tmp_path):
    b = _brain(tmp_path)
    p = b.path
    ops_journal.append_op(p, "add_memory", topic="日志新主题", content="日志新内容",
                          source="agi", credibility=0.8)
    ops_journal.append_op(p, "grow", delta=128, reason="ui")
    ops_journal.append_op(p, "feedback", topic="不存在的主题", delta=0.1)
    with open(ops_journal.journal_path(p), "a", encoding="utf-8") as f:
        f.write('{"op": "feedback", "topic": "半行\n')         # 断电留下的半行
    dim0 = b.assoc_dim
    ops, files = ops_journal.claim(p)
    res = ops_journal.apply(b, ops)
    assert res["add_memory"] == 1 and res["grow"] == 1 and res["skipped"] == 1
    assert b.assoc_dim == dim0 + 128
    assert b.answer("日志新主题")[0] == "日志新内容"
    ops_journal.release(files)
    assert not ops_journal.has_pending(p)


def test_journal_rejects_unknown_op(tmp_path):
    with pytest.raises(ValueError):
        ops_journal.append_op(str(tmp_path / "b.pkl"), "rm_rf")


def test_consolidator_run_pass_applies_journal_without_pg(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import argparse
    import consolidator_daemon as cd
    b = _brain(tmp_path)
    b.save()
    ops_journal.append_op(b.path, "feedback", topic="光速是多少", delta=-0.2)
    ops_journal.append_op(b.path, "consolidate", min_age_seconds=0)
    seen = {}

    def fake_pg_pass(brain, args):
        seen["min_age"] = args.min_age_seconds
        return {"promoted": 0, "quarantined": 0, "vision_promoted": 0,
                "grew": None, "hebbian_steps": 0}

    monkeypatch.setattr(cd, "_pg_pass", fake_pg_pass)
    r = cd.run_pass(b, argparse.Namespace(min_age_seconds=60, batch_size=10))
    assert seen["min_age"] == 0                      # 手动巩固请求生效
    assert r["journal"]["feedback"] == 1
    after = CognitiveBrain(path=b.path)              # 没有新促入也要落盘
    m = next(x for x in after.memory if x["topic"] == "光速是多少")
    assert m["credibility"] == pytest.approx(0.8, abs=1e-6)
    assert not ops_journal.has_pending(b.path)


def _journal_daemon(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import argparse
    import consolidator_daemon as cd
    monkeypatch.setattr(cd, "_JOURNAL_APPLIED", set())
    monkeypatch.setattr(cd, "_pg_pass", lambda brain, args: {
        "promoted": 0, "quarantined": 0, "vision_promoted": 0, "grew": None, "hebbian_steps": 0})
    return cd, argparse.Namespace(min_age_seconds=60, batch_size=10)


def test_journal_survives_failed_save(tmp_path, monkeypatch):
    """save 失败后,下一轮必须真的 save 成功才能删日志,且不重复重放。"""
    cd, args = _journal_daemon(monkeypatch)
    b = _brain(tmp_path)
    b.save()
    ops_journal.append_op(b.path, "feedback", topic="光速是多少", delta=-0.2)
    real_save = b.save

    def boom():
        raise OSError("disk full")

    monkeypatch.setattr(b, "save", boom)
    for _ in range(2):
        with pytest.raises(OSError):
            cd.run_pass(b, args)
        assert ops_journal.has_pending(b.path)
    monkeypatch.setattr(b, "save", real_save)
    cd.run_pass(b, args)
    after = CognitiveBrain(path=b.path)
    m = next(x for x in after.memory if x["topic"] == "光速是多少")
    assert m["credibility"] == pytest.approx(0.8, abs=1e-6)
    assert not ops_journal.has_pending(b.path)


def test_consolidate_request_released_when_pg_down(tmp_path, monkeypatch):
    cd, args = _journal_daemon(monkeypatch)
    b = _brain(tmp_path)
    b.save()

    def pg_down(brain, args):
        raise ConnectionError("pg down")

    monkeypatch.setattr(cd, "_pg_pass", pg_down)
    ops_journal.append_op(b.path, "consolidate", min_age_seconds=0)
    with pytest.raises(ConnectionError):
        cd.run_pass(b, args)
    assert not ops_journal.has_pending(b.path)


def test_migration_keeps_old_pickle_for_rollback(tmp_path):
    b = _brain(tmp_path)
    b.encoder_version = 2
    b.save()
    old = Path(b.path).read_bytes()
    m = CognitiveBrain(path=b.path)
    m.save()
    m.save()                                         # 第二次 save 会覆盖 .bak,专用备份不能动
    assert Path(b.path + ".encoder_v2.bak").read_bytes() == old
    fresh = CognitiveBrain(path=b.path)
    fresh.save()
    assert not list(tmp_path.glob("*.encoder_v3.bak"))


def test_journal_line_cut_inside_a_character_is_skipped(tmp_path):
    p = str(tmp_path / "b.pkl")
    ops_journal.append_op(p, "feedback", topic="好", delta=0.1)
    with open(ops_journal.journal_path(p), "ab") as f:
        f.write('{"op": "feedback", "topic": "光'.encode()[:-1])
    ops, files = ops_journal.claim(p)
    assert [o["topic"] for o in ops] == ["好"] and len(files) == 1


def test_unreadable_journal_is_not_handed_out_for_deletion(tmp_path, monkeypatch):
    p = str(tmp_path / "b.pkl")
    ops_journal.append_op(p, "feedback", topic="好", delta=0.1)

    def denied(*a, **k):
        raise PermissionError("locked")

    monkeypatch.setattr(ops_journal, "open", denied, raising=False)
    assert ops_journal.claim(p) == ([], [])
    monkeypatch.undo()
    assert len(ops_journal.claim(p)[0]) == 1


def test_undeletable_journal_is_not_replayed_twice(tmp_path, monkeypatch):
    cd, args = _journal_daemon(monkeypatch)
    b = _brain(tmp_path)
    ops_journal.append_op(b.path, "feedback", topic="光速是多少", delta=-0.1)
    monkeypatch.setattr(ops_journal, "release", lambda files: [])
    for _ in range(3):
        cd.run_pass(b, args)
    m = next(x for x in b.memory if x["topic"] == "光速是多少")
    assert m["credibility"] == pytest.approx(0.9, abs=1e-6)


def test_promoted_rows_are_saved_after_failed_save(tmp_path, monkeypatch):
    cd, args = _journal_daemon(monkeypatch)
    b = _brain(tmp_path)
    b.save()
    idle, real_save = cd._pg_pass, b.save

    def boom():
        raise OSError("disk full")

    def promote(brain, args):
        brain.add_memory("新主题甲", "新内容", source="web_corpus", credibility=0.8)
        brain.save()

    monkeypatch.setattr(b, "save", boom)
    monkeypatch.setattr(cd, "_pg_pass", promote)
    with pytest.raises(OSError):
        cd.run_pass(b, args)
    monkeypatch.setattr(b, "save", real_save)
    monkeypatch.setattr(cd, "_pg_pass", idle)
    cd.run_pass(b, args)
    assert any(m["topic"] == "新主题甲" for m in CognitiveBrain(path=b.path).memory)


def test_rollback_copy_comes_from_bak_when_main_is_corrupt(tmp_path):
    b = _brain(tmp_path)
    b.encoder_version = 2
    b.save()
    good = Path(b.path).read_bytes()
    Path(b.path + ".bak").write_bytes(good)
    Path(b.path).write_bytes(b"")
    CognitiveBrain(path=b.path).save()
    assert Path(b.path + ".encoder_v2.bak").read_bytes() == good
