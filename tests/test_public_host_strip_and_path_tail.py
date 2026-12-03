"""Whitespace around a public host is stripped, and a path token stays one segment.

No Postgres, Ollama, or rerank model. The HTTP server is never started.
"""

import asyncio
import json
import os
import unittest
from unittest.mock import patch

import server


TOKEN = "unit-test-bearer"


class PublicHostStripTests(unittest.TestCase):
    def setUp(self):
        settings = server.mcp.settings
        self._saved = (
            settings.stateless_http,
            settings.host,
            settings.port,
            settings.transport_security,
            server.HTTP_HOST,
        )
        server.HTTP_HOST = "127.0.0.1"

    def tearDown(self):
        settings = server.mcp.settings
        (
            settings.stateless_http,
            settings.host,
            settings.port,
            settings.transport_security,
            server.HTTP_HOST,
        ) = self._saved

    def _run(self, public_host):
        calls = {}

        def fake_run(app, **kwargs):
            calls["app"] = app
            calls["kwargs"] = kwargs

        with patch.dict(os.environ, {"LTM_PUBLIC_HOST": public_host}):
            with patch.object(server, "_load_or_create_token", return_value=TOKEN):
                with patch.object(server.mcp, "streamable_http_app", return_value=object()):
                    with patch("uvicorn.run", fake_run):
                        server.run_http()
        return calls

    def test_surrounding_whitespace_does_not_widen_the_allowlist(self):
        # strip() runs before the host is trusted. A whitespace-only value
        # must add nothing; padding around a real host must not be trusted.
        port = server.HTTP_PORT
        loopback = [
            "127.0.0.1",
            "127.0.0.1:%s" % port,
            "localhost",
            "localhost:%s" % port,
        ]
        calls = self._run("  \t\n ")
        security = server.mcp.settings.transport_security
        self.assertEqual(calls["kwargs"]["host"], "127.0.0.1")
        self.assertEqual(calls["kwargs"]["port"], port)
        self.assertIs(calls["kwargs"]["access_log"], False)
        self.assertEqual(server.mcp.settings.host, "127.0.0.1")
        self.assertEqual(security.allowed_hosts, loopback)
        self.assertEqual(security.allowed_origins, [])
        self.assertNotIn(TOKEN, json.dumps(calls["kwargs"]))
        self.assertNotIn(TOKEN, json.dumps(security.allowed_hosts))

        calls = self._run("  ltm.example.com  ")
        security = server.mcp.settings.transport_security
        self.assertEqual(calls["kwargs"]["host"], "127.0.0.1")
        self.assertIs(calls["kwargs"]["access_log"], False)
        self.assertEqual(security.allowed_hosts, loopback + ["ltm.example.com"])
        self.assertEqual(security.allowed_origins, ["https://ltm.example.com"])
        self.assertNotIn("  ltm.example.com  ", security.allowed_hosts)
        self.assertNotIn("https://  ltm.example.com  ", security.allowed_origins)
        self.assertFalse(any(origin.startswith("http://") for origin in security.allowed_origins))
        self.assertNotIn("ltm.example.com", calls["kwargs"]["host"])
        self.assertNotIn(TOKEN, json.dumps(calls["kwargs"]))
        self.assertNotIn(TOKEN, json.dumps(security.allowed_origins))


def _drive(scope):
    seen = {}
    sent = []

    async def app(inner_scope, _receive, send):
        seen["scope"] = dict(inner_scope)
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def drive():
        gate = server._BearerGate(app, TOKEN)

        async def send(msg):
            sent.append(msg)

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        await gate(scope, receive, send)

    asyncio.run(drive())
    return seen, sent


class PathTokenTailTests(unittest.TestCase):
    def test_extra_suffix_is_kept_and_a_glued_token_is_rejected(self):
        # The token is one path segment. A longer tail is the MCP route;
        # a token with extra characters glued on is not the token.
        query = b"q=1&token=not-the-bearer"
        seen, sent = _drive({
            "type": "http",
            "path": "/t/%s/mcp/extra" % TOKEN,
            "headers": [],
            "query_string": query,
        })
        self.assertEqual(sent[0]["status"], 204)
        forwarded = seen["scope"]
        self.assertEqual(forwarded["path"], "/mcp/extra")
        self.assertEqual(forwarded["raw_path"], b"/mcp/extra")
        self.assertEqual(forwarded["query_string"], query)
        self.assertNotIn(TOKEN, forwarded["path"])
        self.assertNotIn(TOKEN.encode(), forwarded["raw_path"])
        self.assertNotIn(b"not-the-bearer", forwarded["raw_path"])

        seen, sent = _drive({
            "type": "http",
            "path": "/t/%sextra/mcp" % TOKEN,
            "headers": [],
            "query_string": query,
        })
        self.assertNotIn("scope", seen)
        self.assertEqual(sent[0]["status"], 401)
        headers = {k.decode(): v.decode() for k, v in sent[0]["headers"]}
        self.assertEqual(headers.get("www-authenticate"), "Bearer")
        self.assertEqual(sent[1]["body"], b'{"error":"unauthorized"}')
        dumped = json.dumps(sent, default=lambda o: o.decode() if isinstance(o, bytes) else str(o))
        self.assertNotIn(TOKEN, dumped)
        self.assertNotIn("not-the-bearer", dumped)
