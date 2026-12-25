"""gRPC 服务层回归:监听地址、可选口令、在线学习用完整答案。"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

gp = pytest.importorskip("grpc_predict")


class _Ctx:
    def __init__(self, md=()):
        self._md = md
        self.aborted = None

    def invocation_metadata(self):
        return self._md

    def abort(self, code, msg):
        self.aborted = (code, msg)
        raise RuntimeError("aborted")


def test_bind_defaults_to_localhost(monkeypatch):
    monkeypatch.delenv("GRPC_HOST", raising=False)
    monkeypatch.setenv("GRPC_PORT", "9999")
    assert gp._bind_address() == "127.0.0.1:9999"
    monkeypatch.setenv("GRPC_HOST", "::")
    assert gp._bind_address() == "[::]:9999"


def test_token_optional_then_enforced(monkeypatch):
    monkeypatch.delenv("GRPC_TOKEN", raising=False)
    assert gp._token_ok(_Ctx())
    monkeypatch.setenv("GRPC_TOKEN", "s3cret")
    assert not gp._token_ok(_Ctx())
    assert not gp._token_ok(_Ctx((("x-brain-token", "nope"),)))
    assert gp._token_ok(_Ctx((("x-brain-token", "s3cret"),)))


def test_chatbot_rejects_missing_token(monkeypatch):
    monkeypatch.setenv("GRPC_TOKEN", "s3cret")
    svc = object.__new__(gp.ChatServicer)
    ctx = _Ctx()
    with pytest.raises(RuntimeError):
        svc.Chatbot(SimpleNamespace(user_message="你好"), ctx)
    assert ctx.aborted[0] == gp.grpc.StatusCode.UNAUTHENTICATED


def test_online_learning_uses_full_answer_not_preview(monkeypatch):
    monkeypatch.delenv("GRPC_TOKEN", raising=False)
    long_answer = "长" * (gp.MAX_RESPONSE_PREVIEW + 100)
    learned, logged = [], []

    class FakeBrain:
        def answer(self, msg, sim_threshold=0.35):
            return long_answer, {"hemisphere": "left", "sampled": False, "topic": msg}

        def learn_dialogue(self, msg, resp, **kw):
            learned.append(resp)

    svc = object.__new__(gp.ChatServicer)
    svc.brain = FakeBrain()
    svc.thinking = None
    svc.logger = SimpleNamespace(log=lambda p, r, source=None: logged.append(r))
    out = svc.Chatbot(SimpleNamespace(user_message="一个长问题"), _Ctx())
    assert len(out.user_response) == gp.MAX_RESPONSE_PREVIEW     # 给用户的仍是截断预览
    assert learned == [long_answer] and logged == [long_answer]  # 学习/落库用完整答案


@pytest.mark.parametrize("host,token,ok", [
    ("127.0.0.1", "", True), ("localhost", "", True), ("::1", "", True),
    ("0.0.0.0", "", False), ("::", "", False), ("192.168.1.5", "", False),
    ("0.0.0.0", "t", True),
])
def test_refuses_public_listen_without_token(monkeypatch, host, token, ok):
    monkeypatch.setenv("GRPC_HOST", host)
    monkeypatch.setenv("GRPC_TOKEN", token)
    addr = gp._bind_address()
    if ok:
        gp._check_exposure(addr)
    else:
        with pytest.raises(SystemExit):
            gp._check_exposure(addr)
