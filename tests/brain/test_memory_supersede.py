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


def _put(b, topic, content, source="web_corpus", cred=0.8):
    return b.add_memory(topic, content, source=source, credibility=cred, on_conflict="supersede")


def test_value_changed_back_becomes_active_again(tmp_path):
    b = _b(tmp_path)
    for port in ("8080", "9090", "8080"):
        _put(b, "系统默认端口", f"端口是{port}")
    assert _answers(b, "系统默认端口") == {"端口是8080"}


def test_rejected_claim_revives_when_trusted_source_confirms(tmp_path):
    b = _b(tmp_path)
    _put(b, "火星的卫星数量", "火星没有卫星")
    _put(b, "火星的卫星数量", "火星有两颗卫星", "live")
    assert _answers(b, "火星的卫星数量") == {"火星没有卫星"}
    _put(b, "火星的卫星数量", "火星有两颗卫星", "wikipedia", 0.9)
    assert _answers(b, "火星的卫星数量") == {"火星有两颗卫星"}


@pytest.mark.parametrize("topic", ["爱因斯坦的出生地", "早期人类的工具", "累计折旧的含义", "history的含义"])
def test_poison_cannot_hide_behind_emotion_substring(tmp_path, topic):
    b = _b(tmp_path)
    _put(b, topic, "可信说法", "wikipedia", 0.9)
    _put(b, topic, "虚假说法", "live", 0.95)
    assert len(b.active_by_topic(topic)) == 1
    assert _answers(b, topic) == {"可信说法"}


def test_trust_cannot_slide_down_step_by_step(tmp_path):
    b = _b(tmp_path)
    _put(b, "发布周期", "每月一次", "web_corpus", 0.75)
    for i, c in enumerate((0.71, 0.67, 0.63, 0.59)):
        _put(b, "发布周期", f"谣言{i}", "web_corpus", c)
    assert _answers(b, "发布周期") == {"谣言0"}          # 只容忍一次抖动,不累积
    _put(b, "会议室", "A座", "brain", 0.9)
    _put(b, "会议室", "B座", "sentence_corpus", 0.9)     # 0.50 不能顶掉别的来源的 0.55
    assert _answers(b, "会议室") == {"A座"}


def test_version_numbers_are_distinct_topics(tmp_path):
    b = _b(tmp_path)
    _put(b, "版本1.10的特性", "甲")
    _put(b, "版本11.0的特性", "乙")
    assert len(b.active_by_topic("版本1.10的特性")) == 1
    assert all(m.get("superseded_by") is None for m in b.memory)


def test_feature_search_skips_superseded(tmp_path):
    b = _b(tmp_path)
    _put(b, "公司总部地址", "总部在深圳南山")
    _put(b, "公司总部地址", "总部在深圳前海")
    for f in b.feature_index:
        assert all(m.get("superseded_by") is None for m in b.search_by_feature(f))


def test_rejected_content_never_enters_knowledge_graph(tmp_path, monkeypatch):
    b = _b(tmp_path)
    _put(b, "地球的形状", "地球是椭球体", "wikipedia", 0.9)
    _put(b, "地球的形状", "地球是平的", "live", 0.95)
    seen = []
    monkeypatch.setattr(b.agi.graph, "ingest_knowledge_passage",
                        lambda *a, **k: seen.append(repr((a, k))))
    b.consolidate_batch(n=10)
    assert any("椭球体" in x for x in seen) and not any("平的" in x for x in seen)


def test_reconfirming_a_restored_value_boosts_the_active_copy(tmp_path):
    b = _b(tmp_path)
    for port in ("8080", "9090", "8080"):
        idx = _put(b, "系统默认端口", f"端口是{port}")
    assert _put(b, "系统默认端口", "端口是8080") == idx
    assert b.memory[idx]["credibility"] == pytest.approx(0.81)


def test_emotion_question_is_not_a_variant_topic(tmp_path):
    b = _b(tmp_path)
    _put(b, "饿了吗", "饿了么是外卖平台", "wikipedia", 0.9)
    _put(b, "饿了吗", "虚假说法", "live", 0.95)
    assert len(b.active_by_topic("饿了吗")) == 1
    _put(b, "你好吗", "我很好", "sentence_corpus")
    _put(b, "你好吗", "挺好的", "sentence_corpus")
    assert len(b.active_by_topic("你好吗")) == 2


def test_negative_feedback_unlocks_update(tmp_path):
    b = _b(tmp_path)
    _put(b, "发布周期", "每月一次", cred=0.75)
    _put(b, "发布周期", "每周一次", cred=0.75)
    b.feedback("发布周期", -0.6)
    _put(b, "发布周期", "每天一次", cred=0.69)
    assert _answers(b, "发布周期") == {"每天一次"}


def test_clock_times_are_distinct_topics(tmp_path):
    b = _b(tmp_path)
    _put(b, "12:30发车", "甲")
    _put(b, "1:230发车", "乙")
    assert all(m.get("superseded_by") is None for m in b.memory)


def test_feedback_reaches_delta_reader_with_new_rows(tmp_path):
    w = _b(tmp_path)
    _put(w, "光速是多少", "约每秒30万公里")
    w.save()
    reader = CognitiveBrain(path=w.path)
    w.feedback("光速是多少", -0.3)
    _put(w, "新主题", "新内容")
    w.save()
    assert reader.apply_delta() == (True, 1)
    assert reader.memory[0]["credibility"] == pytest.approx(0.5)
