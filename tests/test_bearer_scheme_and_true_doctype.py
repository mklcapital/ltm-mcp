"""Bearer scheme matching is exact, and a boolean doc_type stays bound.

`bearer <token>` must not authorize: the gate checks the `Bearer ` prefix.
A True doc_type filter must stay a bound boolean, not disappear and widen
the search.

No Postgres, Ollama, or HTTP server.
"""

import unittest
from unittest.mock import patch

import server

TOKEN = "unit-test-bearer"


class RecordingApp:
    def __init__(self):
        self.calls = []

    async def __call__(self, scope, receive, send):
        self.calls.append(scope.get("path"))
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})


class BearerSchemeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.app = RecordingApp()
        self.gate = server._BearerGate(self.app, TOKEN)

    async def _call(self, header_value):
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
            "headers": [(b"authorization", header_value)],
        }
        await self.gate(scope, receive, send)
        return sent

    async def test_lowercase_and_uppercase_bearer_scheme_are_401(self):
        for scheme in (b"bearer ", b"BEARER "):
            self.app.calls.clear()
            sent = await self._call(scheme + TOKEN.encode())
            self.assertEqual(self.app.calls, [], scheme)
            self.assertEqual(sent[0]["status"], 401, scheme)
            headers = dict(sent[0]["headers"])
            self.assertEqual(headers[b"www-authenticate"], b"Bearer")
            self.assertEqual(sent[1]["body"], b'{"error":"unauthorized"}')
            self.assertNotIn(TOKEN.encode(), sent[1]["body"])

        sent = await self._call(b"Bearer " + TOKEN.encode())
        self.assertEqual(self.app.calls, ["/mcp"])
        self.assertEqual(sent[0]["status"], 204)
        self.assertNotIn(TOKEN, repr(sent))


class ScriptedConn:
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def run(self, sql, **params):
        self.calls.append((sql, params))
        return self.responder(sql, params)


def search_row():
    return (
        11, 22, "lease", "Lease", "disk", "/vault", "Taxes/a.pdf",
        None, "pdftotext", 0.91, "TRUE-DOCTYPE-SNIPPET",
    )


class TrueDocTypeTests(unittest.TestCase):
    def test_true_doc_type_stays_a_bound_boolean(self):
        def responder(sql, params):
            if "indisvalid" in sql:
                return []
            if "FROM emb_mxbai" in sql:
                return [search_row()]
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn), \
             patch.object(server, "embed_query", lambda text: "[0.2]"), \
             patch.object(server, "rerank_available", lambda: False):
            out = server.ltm_search("lease", k=1, rerank=False, doc_type=True)

        search_calls = [c for c in conn.calls if "FROM emb_mxbai" in c[0]]
        self.assertEqual(len(search_calls), 1)
        sql, params = search_calls[0]
        self.assertIn("d.doc_type ILIKE :dt", sql)
        self.assertIs(params["dt"], True)
        self.assertIsInstance(params["dt"], bool)
        self.assertNotIn("True", sql)
        self.assertNotIn(" OR ", sql)
        self.assertEqual(params["k"], 1)
        self.assertIsInstance(params["k"], int)
        self.assertNotIsInstance(params["k"], bool)
        self.assertEqual(out["results"][0]["snippet"], "TRUE-DOCTYPE-SNIPPET")
        self.assertEqual(out["results"][0]["doc_type"], "lease")
        self.assertFalse(out["reranked"])
