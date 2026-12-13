"""The opt-in OpenRouter client, against a local fake server (no network, no real key)."""
import base64
import http.server
import json
import threading
import time

import pytest

from ewaste_rag import config
from ewaste_rag.ollama_client import ModelTimeout, ModelUnavailable
from ewaste_rag.openrouter_client import MissingKeyError, OpenRouterClient

KEY_ENV = "TEST_OPENROUTER_KEY"


class _Server:
    def __init__(self, handler_fn):
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, dict(self.headers), body))
                status, payload = handler_fn(body)
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())

            def log_message(self, *args):
                pass

        self.requests: list = []
        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/api/v1"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()


def reply(content):
    return 200, {"choices": [{"message": {"content": content}}]}


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv(KEY_ENV, "sk-test")


def client(url, **kw):
    return OpenRouterClient(url, key_env=KEY_ENV, **kw)


def test_request_shape(key):
    schema = {"type": "object"}
    with _Server(lambda body: reply('{"category":"router"}')) as server:
        out = client(server.url).chat("SYS", "USER", [b"\xff\xd8jpeg"], schema)
    path, headers, body = server.requests[0]
    assert out == '{"category":"router"}' and path == "/api/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-test"
    assert body["model"] == config.OPENROUTER_MODEL and body["temperature"] == config.TEMPERATURE
    assert body["messages"][0] == {"role": "system", "content": "SYS"}
    text, image = body["messages"][1]["content"]
    assert text == {"type": "text", "text": "USER"}
    prefix = "data:image/jpeg;base64,"
    assert image["image_url"]["url"].startswith(prefix)
    assert base64.b64decode(image["image_url"]["url"][len(prefix):]) == b"\xff\xd8jpeg"
    assert body["response_format"]["json_schema"]["schema"] == schema
    assert body["provider"] == {"require_parameters": True}


def test_no_images_sends_text_only(key):
    with _Server(lambda body: reply("{}")) as server:
        client(server.url).chat("s", "u", [], {})
    assert server.requests[0][2]["messages"][1]["content"] == [{"type": "text", "text": "u"}]


def test_missing_key_is_refused(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    with pytest.raises(MissingKeyError, match=KEY_ENV):
        client("http://127.0.0.1:9")


@pytest.mark.parametrize("payload", [
    (401, {"error": {"message": "bad key"}}),
    (200, {"no": "choices"}),
    (200, {"choices": []}),
    (200, {"choices": [{"message": {"content": None}}]}),
    (200, {"choices": [{"message": {"content": "  "}}]}),
])
def test_errors_become_model_unavailable(key, payload):
    with _Server(lambda body: payload) as server, pytest.raises(ModelUnavailable):
        client(server.url).chat("s", "u", [], {})


def test_unreachable_and_timeout(key):
    with pytest.raises(ModelUnavailable):
        client("http://127.0.0.1:9").chat("s", "u", [], {})  # nothing listening
    with _Server(lambda body: (time.sleep(0.5) or 200, {})) as slow, pytest.raises(ModelTimeout):
        client(slow.url, timeout=0.1).chat("s", "u", [], {})
