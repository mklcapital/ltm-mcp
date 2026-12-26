"""A longer bearer or path token must not authorize, and a document fetch
keeps null title and source as JSON null.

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


def document_row(doc_id, text, relpath, title, source):
    return (
        doc_id,
        source,
        "/vault",
        relpath,
        "application/pdf",
        "lease",
        title,
        None,
        12,
        1,
        99999,
        "pdftotext",
        False,
        None,
        text,
    )


class TokenSuffixTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.app = RecordingApp()
        self.gate = server._BearerGate(self.app, TOKEN)

    async def _call(self, path, header_value=None):
        sent = []

        async def send(msg):
            sent.append(msg)

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        headers = []
        if header_value is not None:
            headers.append((b"authorization", header_value))
        scope = {
            "type": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": headers,
        }
        await self.gate(scope, receive, send)
        return sent

    async def test_token_plus_one_char_is_401(self):
        longer = TOKEN + "x"
        self.assertNotEqual(longer, TOKEN)

        sent = await self._call("/mcp", b"Bearer " + longer.encode())
        self.assertEqual(self.app.calls, [])
        self.assertEqual(sent[0]["status"], 401)
        headers = dict(sent[0]["headers"])
        self.assertEqual(headers[b"www-authenticate"], b"Bearer")
        self.assertEqual(sent[1]["body"], b'{"error":"unauthorized"}')
        self.assertNotIn(TOKEN.encode(), sent[1]["body"])
        self.assertNotIn(longer.encode(), sent[1]["body"])

        sent = await self._call("/t/%s/mcp" % longer)
        self.assertEqual(self.app.calls, [])
        self.assertEqual(sent[0]["status"], 401)
        self.assertNotIn(TOKEN.encode(), sent[1]["body"])
        self.assertNotIn(longer.encode(), sent[1]["body"])

        sent = await self._call("/mcp", b"Bearer " + TOKEN.encode())
        self.assertEqual(self.app.calls, ["/mcp"])
        self.assertEqual(sent[0]["status"], 204)

        self.app.calls.clear()
        sent = await self._call("/t/%s/mcp" % TOKEN)
        self.assertEqual(self.app.calls, ["/mcp"])
        self.assertEqual(sent[0]["status"], 204)
        self.assertNotIn(TOKEN, repr(sent))


class NullDocumentFieldTests(unittest.TestCase):
    def test_null_title_and_source_stay_json_null(self):
        def responder(sql, params):
            if "WHERE id = :v" in sql:
                self.assertEqual(params["v"], 22)
                self.assertIsInstance(params["v"], int)
                self.assertNotIsInstance(params["v"], bool)
                return [document_row(22, "DOC-NULL-TITLE-TEXT", "Taxes/a.pdf", None, None)]
            if "ILIKE" in sql:
                raise AssertionError("integer id must not fall through to fragment search")
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document(22)

        self.assertTrue(out["found"])
        self.assertIsNone(out["title"])
        self.assertIsNone(out["source"])
        self.assertEqual(out["text"], "DOC-NULL-TITLE-TEXT")
        self.assertEqual(out["path"], "/vault/Taxes/a.pdf")
        dumped = json.dumps(out)
        self.assertNotIn("None", dumped)
        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertEqual(params["v"], 22)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("22", sql)
