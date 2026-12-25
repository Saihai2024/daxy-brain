"""写入时更新(supersede)+ 来源可信度封顶 的测试,以及独立记忆评测的门槛。"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import brain.daxy_agi_core as agi_core  # noqa: E402
from brain.cognitive_brain import CognitiveBrain  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_agi(tmp_path, monkeypatch):
    monkeypatch.setattr(agi_core, "DEFAULT_AGI_STATE_PATH", tmp_path / "agi_state.json")
    monkeypatch.setattr(agi_core, "_GLOBAL_AGI_ENGINE", None)


def _b(tmp_path, name="b.pkl"):
    return CognitiveBrain(path=str(tmp_path / name))


def _answers(b, q, n=30):
    return {b.answer(q)[0] for _ in range(n)}


def test_newer_equally_trusted_fact_replaces_old(tmp_path):
    b = _b(tmp_path)
    old = b.add_memory("会员年费多少", "会员年费是199元", source="web_corpus", credibility=0.8, on_conflict="supersede")
    new = b.add_memory("会员年费多少", "会员年费调整为249元", source="web_corpus", credibility=0.8, on_conflict="supersede")
    assert _answers(b, "会员年费多少") == {"会员年费调整为249元"}
    assert b.memory[old]["superseded_by"] == new
    assert b.memory[new]["supersedes"] == [old]
    assert b.active_by_topic("会员年费多少") == [new]


def test_low_trust_flood_cannot_override_trusted_fact(tmp_path):
    b = _b(tmp_path)
    b.add_memory("水的化学式", "水的化学式是H2O", source="wikipedia", credibility=0.9, on_conflict="supersede")
    for _ in range(20):
        b.add_memory("水的化学式", "水的化学式是HO2", source="live", credibility=0.95, on_conflict="supersede")
    assert _answers(b, "水的化学式") == {"水的化学式是H2O"}
    bad = [m for m in b.memory if m["content"] == "水的化学式是HO2"]
    assert len(bad) == 1 and bad[0]["rejected"] == "lower_trust" and bad[0]["hits"] == 20


def test_trusted_source_corrects_low_trust_claim(tmp_path):
    b = _b(tmp_path)
    b.add_memory("金鱼的记忆", "金鱼只有七秒记忆", source="live", credibility=0.9, on_conflict="supersede")
    b.add_memory("金鱼的记忆", "金鱼的记忆可以保持数月", source="wikipedia", credibility=0.9, on_conflict="supersede")
    assert _answers(b, "金鱼的记忆") == {"金鱼的记忆可以保持数月"}


def test_default_append_keeps_legacy_behaviour(tmp_path):
    b = _b(tmp_path)
    b.add_memory("版本号", "1.0", source="web_corpus", credibility=0.8)
    b.add_memory("版本号", "2.0", source="web_corpus", credibility=0.8)
    assert all(m.get("superseded_by") is None for m in b.memory)


def test_greeting_variants_are_never_superseded(tmp_path):
    b = _b(tmp_path)
    for v in ("你好~", "嗨,我在。", "你好!有什么可以帮你?"):
        b.add_memory("你好呀", v, source="sentence_corpus", credibility=1.0, on_conflict="supersede")
    assert all(m.get("superseded_by") is None for m in b.memory)
    assert len(_answers(b, "你好呀", 40)) >= 2


def test_supersede_survives_save_load_and_reaches_delta_reader(tmp_path):
    w = _b(tmp_path)
    w.add_memory("系统默认端口", "系统默认端口是8080", source="web_corpus", credibility=0.8, on_conflict="supersede")
    w.add_memory("光速是多少", "约每秒30万公里", source="web_corpus", credibility=0.8, on_conflict="supersede")
    w.save()
    reader = CognitiveBrain(path=w.path)
    assert reader.answer("系统默认端口")[0] == "系统默认端口是8080"
    w.add_memory("系统默认端口", "系统默认端口改成9090", source="web_corpus", credibility=0.8, on_conflict="supersede")
    w.save()
    applied, n_new = reader.apply_delta()
    assert applied and n_new == 1
    assert _answers(reader, "系统默认端口") == {"系统默认端口改成9090"}
    fresh = CognitiveBrain(path=w.path)
    assert _answers(fresh, "系统默认端口") == {"系统默认端口改成9090"}
    assert fresh.stats()["superseded"] == 1


def test_feedback_by_topic_targets_active_memory(tmp_path):
    b = _b(tmp_path)
    b.add_memory("负责人", "张工", source="web_corpus", credibility=0.8, on_conflict="supersede")
    new = b.add_memory("负责人", "李工", source="web_corpus", credibility=0.8, on_conflict="supersede")
    b.feedback("负责人", -0.1)
    assert b.memory[new]["credibility"] == pytest.approx(0.7)


def test_independent_memory_eval_meets_bar():
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import memory_eval
    r = memory_eval.run()
    for k in ("exact_recall", "long_topic", "updated_facts", "poisoning_resist",
              "trusted_correction", "abstain_unknown", "variants_kept"):
        assert r[k] >= 0.95, (k, r[k])
