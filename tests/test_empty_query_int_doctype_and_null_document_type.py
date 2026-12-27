"""An empty search query still binds a vector, an integer doc_type stays a
bound parameter, a document fetch labels a null type as untyped, and a
Bearer header with no token does not authorize.

No Postgres, Ollama, or HTTP server.
"""

import json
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


class ScriptedConn:
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def run(self, sql, **params):
        self.calls.append((sql, params))
        return self.responder(sql, params)


def document_row(doc_id, text, relpath, doc_type, extraction):
    return (
        doc_id,
        None,
        "/vault",
        relpath,
        "application/pdf",
        doc_type,
        None,
        None,
        12,
        1,
        99999,
        extraction,
        False,
        None,
        text,
    )


class EmptyQueryAndIntDocTypeTests(unittest.TestCase):
    def test_empty_query_still_embeds_and_does_not_enter_sql(self):
        seen = {}

        def embed(query):
            seen["query"] = query
            return "[0.100000]"

        def responder(sql, params):
            if "indisvalid" in sql:
                return []
            if "FROM emb_mxbai" in sql:
                return []
            raise AssertionError("unexpected SQL: %s" % sql)

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn), patch.object(
            server, "embed_query", embed
        ), patch.object(server, "rerank_available", lambda: False):
            out = server.ltm_search("", k=1, rerank=False)

        self.assertEqual(seen["query"], "")
        self.assertEqual(out["query"], "")
        self.assertEqual(out["results"], [])
        self.assertEqual(
            out["confidence"], "LOW — no matches (filters may be too narrow)"
        )
        search = [call for call in conn.calls if "FROM emb_mxbai" in call[0]]
        self.assertEqual(len(search), 1)
        sql, params = search[0]
        self.assertEqual(params["e"], "[0.100000]")
        self.assertEqual(params["k"], 1)
        self.assertIsInstance(params["k"], int)
        self.assertNotIsInstance(params["k"], bool)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn(" OR ", sql)

    def test_integer_doc_type_is_bound_not_interpolated(self):
        def responder(sql, params):
            if "indisvalid" in sql:
                return []
            if "FROM emb_mxbai" in sql:
                self.assertEqual(params["dt"], 1)
                self.assertIsInstance(params["dt"], int)
                self.assertNotIsInstance(params["dt"], bool)
                return [
                    (
                        7,
                        22,
                        "lease",
                        "Lease",
                        "vault",
                        "/vault",
                        "Taxes/a.pdf",
                        None,
                        "pdftotext",
                        0.91,
                        "INT-DOCTYPE-SNIPPET",
                    )
                ]
            raise AssertionError("unexpected SQL: %s" % sql)

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn), patch.object(
            server, "embed_query", lambda q: "[0.200000]"
        ), patch.object(server, "rerank_available", lambda: False):
            out = server.ltm_search("QUERY-INT-DOCTYPE", k=1, rerank=False, doc_type=1)

        self.assertEqual(len(out["results"]), 1)
        self.assertEqual(out["results"][0]["snippet"], "INT-DOCTYPE-SNIPPET")
        search = [call for call in conn.calls if "FROM emb_mxbai" in call[0]]
        self.assertEqual(len(search), 1)
        sql, params = search[0]
        self.assertIn("d.doc_type ILIKE :dt", sql)
        self.assertEqual(params["dt"], 1)
        self.assertIsInstance(params["dt"], int)
        self.assertNotIsInstance(params["dt"], bool)
        self.assertNotIn("QUERY-INT-DOCTYPE", sql)
        self.assertNotIn(" OR ", sql)
        self.assertNotIn("ILIKE 1", sql)
        self.assertNotIn("ILIKE '1'", sql)


class NullDocumentTypeTests(unittest.TestCase):
    def test_null_document_type_is_untyped_and_null_extraction_stays_null(self):
        def responder(sql, params):
            if "WHERE id = :v" in sql:
                self.assertEqual(params["v"], 22)
                self.assertIsInstance(params["v"], int)
                self.assertNotIsInstance(params["v"], bool)
                return [
                    document_row(
                        22,
                        "DOC-NULL-TYPE-TEXT",
                        "Taxes/a.pdf",
                        None,
                        None,
                    )
                ]
            if "ILIKE" in sql:
                raise AssertionError("integer id must not fall through to fragment search")
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document(22)

        self.assertTrue(out["found"])
        self.assertEqual(out["doc_type"], "untyped")
        self.assertIsNone(out["extraction"])
        self.assertEqual(out["text"], "DOC-NULL-TYPE-TEXT")
        self.assertEqual(out["path"], "/vault/Taxes/a.pdf")
        dumped = json.dumps(out)
        self.assertNotIn("None", dumped)
        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertEqual(params["v"], 22)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("22", sql)


class BearerWithoutTokenTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_bearer_header_without_a_token_is_401(self):
        for header in (b"Bearer", b"Bearer "):
            self.app.calls.clear()
            sent = await self._call(header)
            self.assertEqual(self.app.calls, [], header)
            self.assertEqual(sent[0]["status"], 401, header)
            headers = dict(sent[0]["headers"])
            self.assertEqual(headers[b"www-authenticate"], b"Bearer")
            self.assertEqual(sent[1]["body"], b'{"error":"unauthorized"}')
            self.assertNotIn(TOKEN.encode(), sent[1]["body"])

        sent = await self._call(b"Bearer " + TOKEN.encode())
        self.assertEqual(self.app.calls, ["/mcp"])
        self.assertEqual(sent[0]["status"], 204)
        self.assertNotIn(TOKEN, repr(sent))
