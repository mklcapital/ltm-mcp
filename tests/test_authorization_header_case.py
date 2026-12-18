"""Authorization header names are matched case-insensitively.

No Postgres, Ollama, or HTTP server. A wrong header name does not authorize.
"""

import unittest

import server

TOKEN = "unit-test-bearer"


class RecordingApp:
    def __init__(self):
        self.calls = []

    async def __call__(self, scope, receive, send):
        self.calls.append(scope.get("path"))
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})


class AuthorizationHeaderCaseTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.app = RecordingApp()
        self.gate = server._BearerGate(self.app, TOKEN)

    async def _call(self, header_name, header_value):
        sent = []

        async def send(msg):
            sent.append(msg)

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        scope = {
            "type": "http",
            "path": "/mcp",
            "raw_path": b"/mcp",
            "query_string": b"",
            "headers": [(header_name, header_value)],
        }
        await self.gate(scope, receive, send)
        return sent

    async def test_mixed_case_authorization_authorizes(self):
        # ASGI lowercases names, but the gate does too. A client or test
        # double that preserves `Authorization` must still get through,
        # and the token must not be copied onto the path.
        for name in (b"Authorization", b"AUTHORIZATION"):
            self.app.calls.clear()
            sent = await self._call(name, b"Bearer " + TOKEN.encode())
            self.assertEqual(self.app.calls, ["/mcp"], name)
            self.assertEqual(sent[0]["status"], 204, name)
            self.assertEqual(sent[1]["body"], b"")
            dumped = repr(sent)
            self.assertNotIn(TOKEN, dumped)

    async def test_wrong_header_name_is_401(self):
        # Lowercasing must not turn a different header into authorization.
        sent = await self._call(b"Authorisation", b"Bearer " + TOKEN.encode())
        self.assertEqual(self.app.calls, [])
        self.assertEqual(sent[0]["status"], 401)
        headers = dict(sent[0]["headers"])
        self.assertEqual(headers[b"www-authenticate"], b"Bearer")
        self.assertEqual(headers[b"content-type"], b"application/json")
        self.assertEqual(sent[1]["body"], b'{"error":"unauthorized"}')
        self.assertNotIn(TOKEN.encode(), sent[1]["body"])
        self.assertNotIn(b"Authorisation", sent[1]["body"])
