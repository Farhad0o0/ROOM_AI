"""Tests for the primary Ollama client (llm.local_llm.LocalLLM).

All HTTP access is mocked; no Ollama instance is required.
"""


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass


class FakeStreamResponse:
    def __init__(self, chunks):
        self._chunks = chunks

    def raise_for_status(self):
        pass

    def iter_lines(self):
        for c in self._chunks:
            yield c

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeSession:
    def __init__(self, get_response=None, post_response=None, stream_chunks=None):
        self.get_response = get_response
        self.post_response = post_response
        self.stream_chunks = stream_chunks or []

    def get(self, url, timeout=None):
        if isinstance(self.get_response, Exception):
            raise self.get_response
        return self.get_response

    def post(self, url, json=None, stream=False, timeout=None):
        if stream:
            return FakeStreamResponse(self.stream_chunks)
        if isinstance(self.post_response, Exception):
            raise self.post_response
        return self.post_response


def install_fake_session(monkeypatch, **kwargs):
    from llm.local_llm import LocalLLM

    llm = LocalLLM(model="qwen3:8b")
    llm._session = FakeSession(**kwargs)
    return llm


def test_default_host():
    from llm.local_llm import LocalLLM

    llm = LocalLLM(model="qwen3:8b")
    assert llm.host == "http://localhost:11434"


def test_check_connection_success(monkeypatch):
    from llm.local_llm import LocalLLM

    llm = LocalLLM(model="qwen3:8b")
    llm._session = FakeSession(get_response=FakeResponse({"version": "0.5.0"}))
    assert llm.check_connection() is True


def test_check_connection_failure(monkeypatch):
    import requests

    from llm.local_llm import LocalLLM

    llm = LocalLLM(model="qwen3:8b")
    llm._session = FakeSession(get_response=requests.exceptions.ConnectionError("no"))
    assert llm.check_connection() is False


def test_is_available(monkeypatch):
    from llm.local_llm import LocalLLM

    llm = LocalLLM(model="qwen3:8b")
    llm._session = FakeSession(get_response=FakeResponse({"models": []}))
    assert llm.is_available() is True


def test_list_models(monkeypatch):
    from llm.local_llm import LocalLLM

    llm = install_fake_session(
        monkeypatch,
        get_response=FakeResponse({"models": [{"name": "qwen3:8b"}, {"name": "gemma4:12b"}]}),
    )
    assert llm.list_models() == ["qwen3:8b", "gemma4:12b"]


def test_generate(monkeypatch):
    from llm.local_llm import LocalLLM

    llm = install_fake_session(
        monkeypatch,
        post_response=FakeResponse({"message": {"content": "سلام!"}}),
    )
    assert llm.generate("سلام") == "سلام!"


def test_generate_with_system(monkeypatch):
    from llm.local_llm import LocalLLM

    captured = {}

    def fake_post(url, json=None, stream=False, timeout=None):
        captured["payload"] = json
        return FakeResponse({"message": {"content": "ok"}})

    llm = install_fake_session(monkeypatch, post_response=None)
    llm._session.post = fake_post
    result = llm.generate("سلام", system="تو ROOM_AI هستی")
    assert result == "ok"
    assert captured["payload"]["system"] == "تو ROOM_AI هستی"


def test_stream(monkeypatch):
    from llm.local_llm import LocalLLM

    llm = install_fake_session(
        monkeypatch,
        stream_chunks=[
            b'{"message": {"content": "Hel"}}',
            b'{"message": {"content": "lo"}}',
            b'{"done": true}',
        ],
    )
    tokens = list(llm.chat([{"role": "user", "content": "hi"}], stream=True))
    assert tokens == ["Hel", "lo"]
