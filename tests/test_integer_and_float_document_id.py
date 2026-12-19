"""Document ids that arrive as JSON numbers.

Search returns `doc_id` as an integer. A client that passes that number back
must hit the integer lookup. A float such as 22.0 is not document 22.

No Postgres or Ollama.
"""

import unittest
from unittest.mock import patch

import server

SECRET = "DOC-22-FULL-TEXT-SHOULD-NOT-LEAK"


def doc_row():
    return (
        22, "disk", "/vault", "Taxes/a.pdf", "application/pdf", "lease",
        "Lease", None, 100, 2, len(SECRET), "pdftotext", 1, None, SECRET,
    )


class ScriptedConn:
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def run(self, sql, **params):
        self.calls.append((sql, params))
        return self.responder(sql, params)


class IntegerAndFloatDocumentIdTests(unittest.TestCase):
    def fetch(self, path_or_id, responder):
        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document(path_or_id)
        return out, conn

    def test_integer_id_is_an_integer_lookup(self):
        def responder(sql, params):
            if "WHERE id = :v" in sql and params.get("v") == 22:
                return [doc_row()]
            return []

        out, conn = self.fetch(22, responder)
        self.assertTrue(out["found"])
        self.assertEqual(out["doc_id"], 22)
        self.assertEqual(out["text"], SECRET)
        self.assertEqual(out["path"], "/vault/Taxes/a.pdf")
        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertEqual(params["v"], 22)
        self.assertIsInstance(params["v"], int)
        self.assertNotIsInstance(params["v"], bool)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("22", sql)

    def test_float_id_is_a_path_lookup_and_does_not_return_document_22(self):
        def responder(sql, params):
            # Only the integer lookup would find document 22. A float must
            # not be truncated into that id and must not return its text.
            if "WHERE id = :v" in sql:
                return [doc_row()]
            return []

        out, conn = self.fetch(22.0, responder)
        self.assertFalse(out["found"])
        self.assertNotIn("text", out)
        self.assertNotIn(SECRET, str(out))
        self.assertIn("22.0", out["error"])
        self.assertGreaterEqual(len(conn.calls), 1)
        for sql, params in conn.calls:
            self.assertNotIn("WHERE id = :v", sql)
            self.assertNotEqual(params.get("v"), 22)
            self.assertNotIn(SECRET, sql)
        self.assertEqual(conn.calls[0][1]["v"], "22.0")
        self.assertIn("relpath = :v", conn.calls[0][0])
        self.assertEqual(conn.calls[1][1]["v"], "%22.0%")


if __name__ == "__main__":
    unittest.main()
