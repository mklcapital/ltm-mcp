"""Boolean document ids stay path lookups, and bearer tokens are case-sensitive.

`True` must not become document id 1, and `False` must not become id 0.
An uppercased copy of the bearer or path token must not authorize.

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


class ScriptedConn:
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def run(self, sql, **params):
        self.calls.append((sql, params))
        return self.responder(sql, params)


def document_row(doc_id, text, relpath):
    return (
        doc_id,
        "disk",
        "/vault",
        relpath,
        "application/pdf",
        "lease",
        "Lease",
        None,
        12,
        1,
        99999,
        "pdftotext",
        False,
        None,
        text,
    )


class BoolDocumentIdTests(unittest.TestCase):
    def test_true_and_false_are_path_lookups_not_integer_ids(self):
        rows = {
            "True": [document_row(31, "TRUE-PATH-TEXT", "True")],
            "False": [document_row(32, "FALSE-PATH-TEXT", "False")],
        }

        def responder(sql, params):
            if "WHERE id = :v" in sql:
                raise AssertionError("boolean id must not become an integer lookup")
            if "relpath = :v" in sql:
                return rows.get(params["v"], [])
            if "ILIKE" in sql:
                raise AssertionError("exact path hit must not fall through to fragment search")
            return []

        for value, text, path in (
            (True, "TRUE-PATH-TEXT", "/vault/True"),
            (False, "FALSE-PATH-TEXT", "/vault/False"),
        ):
            conn = ScriptedConn(responder)
            with patch.object(server, "db", lambda: conn):
                out = server.ltm_get_document(value)

            self.assertTrue(out["found"], value)
            self.assertEqual(out["text"], text)
            self.assertEqual(out["path"], path)
            self.assertEqual(len(conn.calls), 1, value)
            sql, params = conn.calls[0]
            self.assertIn("relpath = :v", sql)
            self.assertNotIn("WHERE id", sql)
            self.assertEqual(params["v"], str(value))
            self.assertIsInstance(params["v"], str)
            self.assertNotIn("ILIKE", sql)


class TokenCaseTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_uppercased_bearer_and_path_tokens_are_401(self):
        wrong = TOKEN.upper()
        self.assertNotEqual(wrong, TOKEN)

        sent = await self._call("/mcp", b"Bearer " + wrong.encode())
        self.assertEqual(self.app.calls, [])
        self.assertEqual(sent[0]["status"], 401)
        headers = dict(sent[0]["headers"])
        self.assertEqual(headers[b"www-authenticate"], b"Bearer")
        self.assertEqual(sent[1]["body"], b'{"error":"unauthorized"}')
        self.assertNotIn(TOKEN.encode(), sent[1]["body"])
        self.assertNotIn(wrong.encode(), sent[1]["body"])

        sent = await self._call("/t/%s/mcp" % wrong)
        self.assertEqual(self.app.calls, [])
        self.assertEqual(sent[0]["status"], 401)
        self.assertNotIn(TOKEN.encode(), sent[1]["body"])
        self.assertNotIn(wrong.encode(), sent[1]["body"])

        sent = await self._call("/mcp", b"Bearer " + TOKEN.encode())
        self.assertEqual(self.app.calls, ["/mcp"])
        self.assertEqual(sent[0]["status"], 204)

        self.app.calls.clear()
        sent = await self._call("/t/%s/mcp" % TOKEN)
        self.assertEqual(self.app.calls, ["/mcp"])
        self.assertEqual(sent[0]["status"], 204)
        self.assertNotIn(TOKEN, repr(sent))
