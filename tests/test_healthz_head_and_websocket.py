"""HEAD /healthz stays a public probe, and a websocket is not an HTTP auth decision.

No Postgres, Ollama, or rerank model. The HTTP server is never started.
"""

import asyncio
import unittest

import server


TOKEN = "unit-test-bearer"


class App:
    def __init__(self):
        self.scopes = []

    async def __call__(self, scope, receive, send):
        self.scopes.append(scope)
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})


def run(gate, scope):
    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    asyncio.run(gate(scope, receive, send))
    return sent


def status_of(sent):
    return next(msg["status"] for msg in sent if msg["type"] == "http.response.start")


def body_of(sent):
    return b"".join(
        msg.get("body", b"") for msg in sent if msg["type"] == "http.response.body")


def header_map(sent):
    headers = next(msg["headers"] for msg in sent if msg["type"] == "http.response.start")
    return {k.lower(): v for k, v in headers}


class HealthzHeadAndWebsocketTests(unittest.TestCase):
    def test_head_healthz_ignores_a_query_token(self):
        # HEAD is a probe. A token in the query string must not be required,
        # echoed, or treated as authorization for a later path.
        secret = "query-token-should-not-echo"
        app = App()
        sent = run(server._BearerGate(app, TOKEN), {
            "type": "http",
            "method": "HEAD",
            "path": "/healthz",
            "query_string": b"token=" + secret.encode(),
            "headers": [(b"authorization", b"Bearer " + secret.encode())],
        })
        self.assertEqual(status_of(sent), 200)
        self.assertEqual(body_of(sent), b"ok")
        self.assertEqual(app.scopes, [])
        self.assertNotIn(secret.encode(), body_of(sent))
        self.assertNotIn(TOKEN.encode(), body_of(sent))
        for value in header_map(sent).values():
            self.assertNotIn(secret.encode(), value)
            self.assertNotIn(TOKEN.encode(), value)

        app = App()
        sent = run(server._BearerGate(app, TOKEN), {
            "type": "http",
            "method": "GET",
            "path": "/mcp",
            "query_string": b"token=" + TOKEN.encode(),
            "headers": [],
        })
        self.assertEqual(status_of(sent), 401)
        self.assertEqual(body_of(sent), b'{"error":"unauthorized"}')
        self.assertEqual(header_map(sent).get(b"www-authenticate"), b"Bearer")
        self.assertEqual(app.scopes, [])
        self.assertNotIn(TOKEN.encode(), body_of(sent))

    def test_websocket_path_token_is_not_rewritten(self):
        # Auth and the /t/<token> rewrite apply only to HTTP. A websocket
        # carrying that path must be forwarded unchanged, not 401'd and not
        # stripped down to /mcp.
        app = App()
        scope = {
            "type": "websocket",
            "path": "/t/%s/mcp" % TOKEN,
            "headers": [],
        }
        sent = run(server._BearerGate(app, TOKEN), scope)
        self.assertEqual(app.scopes, [scope])
        self.assertEqual(app.scopes[0]["path"], "/t/%s/mcp" % TOKEN)
        self.assertNotEqual(app.scopes[0]["path"], "/mcp")
        self.assertEqual(status_of(sent), 204)
        self.assertEqual(body_of(sent), b"")


if __name__ == "__main__":
    unittest.main()
