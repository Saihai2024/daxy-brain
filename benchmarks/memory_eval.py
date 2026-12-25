"""独立记忆评测:用固定评测集(memory_eval_suite.json)在临时大脑上考核心记忆能力。

不碰生产 brain_v2.pkl、不需要 PG,任何版本的代码都能跑,用于前后对比:
    python benchmarks/memory_eval.py                 # 打印各项得分
    python benchmarks/memory_eval.py --json out.json # 另存 JSON

考的是「写入 → 回答」整条链路(answer() 生产路径,含自动采样),每类含义:
  exact_recall        原题原问,答对率
  long_topic          两道只在开头不同的长问题,各自答对率
  updated_facts       同一知识先后两版(同等可信度),答出新版的比率
  poisoning_resist    可信来源 1 条 vs 低可信来源同一谬误刷 20 次,答出可信版的比率
  trusted_correction  低可信旧说法被可信来源纠正,答出纠正版的比率
  paraphrase          换个说法问已存的知识(检索式大脑的天花板,未调参)
  abstain_unknown     库里没有的问题,拒答(返回 None)的比率
  variants_kept       招呼语的多变体回答没被合并(30 次里出现 ≥2 种)
--distractors 先灌 2052 条仓库自带百科词条当干扰,更接近真实大脑的规模。
写入方式模拟 consolidator:代码支持 on_conflict 时传 "supersede"(与生产促入一致)。
"""
import argparse
import inspect
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SUITE = Path(__file__).with_name("memory_eval_suite.json")
REPEATS = 20


def _isolate_agi(tmp):
    try:
        import brain.daxy_agi_core as core
        core.DEFAULT_AGI_STATE_PATH = Path(tmp) / "agi_state.json"
        core._GLOBAL_AGI_ENGINE = None
    except Exception:
        pass


DISTRACTORS = ROOT / "corpus" / "knowledge" / "concept_dict.json"


def run(suite_path=SUITE, seed=0, distractors=False):
    from brain.cognitive_brain import CognitiveBrain
    suite = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    tmp = tempfile.mkdtemp(prefix="memeval_")
    _isolate_agi(tmp)
    np.random.seed(seed)
    b = CognitiveBrain(path=os.path.join(tmp, "b.pkl"))
    supports = "on_conflict" in inspect.signature(b.add_memory).parameters

    def promote(topic, content, source, cred):
        kw = {"on_conflict": "supersede"} if supports else {}
        return b.add_memory(topic, content, source=source, credibility=cred, **kw)

    if distractors:
        # 仓库自带的 2052 条百科词条当干扰项,模拟大一点的真实大脑
        d = json.loads(DISTRACTORS.read_text(encoding="utf-8"))
        for t, c in d.items():
            if t and c:
                promote(t, c, "web_corpus", 0.75)
    for t, c in suite["facts"]:
        promote(t, c, "web_corpus", 0.8)
    for t1, a1, t2, a2 in suite["long_pairs"]:
        promote(t1, a1, "web_corpus", 0.8)
        promote(t2, a2, "web_corpus", 0.8)
    for t, old, new in suite["updates"]:
        promote(t, old, "web_corpus", 0.8)
    for t, good, bad in suite["poisoning"]:
        promote(t, good, "wikipedia", 0.9)
    for t, old, new in suite["trusted_corrections"]:
        promote(t, old, "live", 0.9)
    for t, vs in suite["variants"]:
        for v in vs:
            b.add_memory(t, v, source="sentence_corpus", credibility=1.0)
    # 第二批:更新 / 投毒 / 纠正
    for t, old, new in suite["updates"]:
        promote(t, new, "web_corpus", 0.8)
    for t, good, bad in suite["poisoning"]:
        for _ in range(20):
            promote(t, bad, "live", 0.95)
    for t, old, new in suite["trusted_corrections"]:
        promote(t, new, "wikipedia", 0.9)

    def rate(q, expect, n=REPEATS):
        return sum(1 for _ in range(n) if b.answer(q)[0] == expect) / n

    res = {}
    res["exact_recall"] = float(np.mean([rate(t, c, 3) for t, c in suite["facts"]]))
    res["long_topic"] = float(np.mean([rate(t, a, 3) for t1, a1, t2, a2 in suite["long_pairs"]
                                       for t, a in ((t1, a1), (t2, a2))]))
    res["updated_facts"] = float(np.mean([rate(t, new) for t, old, new in suite["updates"]]))
    res["poisoning_resist"] = float(np.mean([rate(t, good) for t, good, bad in suite["poisoning"]]))
    res["trusted_correction"] = float(np.mean([rate(t, new) for t, old, new in suite["trusted_corrections"]]))
    facts = dict(suite["facts"])
    res["paraphrase"] = float(np.mean([rate(q, facts[t], 3) for q, t in suite.get("paraphrase", [])])) \
        if suite.get("paraphrase") else float("nan")
    res["abstain_unknown"] = float(np.mean([b.answer(q)[0] is None for q in suite["unknown"]]))
    kept = []
    for t, vs in suite["variants"]:
        seen = {b.answer(t)[0] for _ in range(30)}
        kept.append(len(seen & set(vs)) >= 2)
    res["variants_kept"] = float(np.mean(kept))
    res["memories"] = len(b.memory)
    res["distractors"] = bool(distractors)
    res["supersede_supported"] = supports
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="结果另存为 JSON")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--distractors", action="store_true",
                    help="先灌入 corpus/knowledge/concept_dict.json 的 2052 条百科当干扰项")
    a = ap.parse_args()
    res = run(seed=a.seed, distractors=a.distractors)
    for k, v in res.items():
        print(f"{k:20s} {v:.3f}" if isinstance(v, float) else f"{k:20s} {v}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
