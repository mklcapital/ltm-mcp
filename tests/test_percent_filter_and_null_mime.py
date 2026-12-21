"""Percent path filters stay bound, and a null MIME stays JSON null.

`path_contains="%"` must not be interpolated into SQL. A document row with a
NULL mime must not stringify as the word None.

No Postgres or Ollama.
"""

import json
import unittest
from unittest.mock import patch

import server


class ScriptedConn:
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def run(self, sql, **params):
        self.calls.append((sql, params))
        return self.responder(sql, params)


def search_row():
    return (
        11, 22, "lease", "Lease", "disk", "/vault", "Taxes/100%.pdf",
        None, "pdftotext", 0.91, "PERCENT-SNIPPET",
    )


def document_row():
    return (
        22, "disk", "/vault", "Taxes/a.pdf", None, "lease",
        "Lease", None, 100, 2, 99999, "pdftotext", 0, None,
        "DOC-NULL-MIME-TEXT",
    )


class PercentPathFilterTests(unittest.TestCase):
    def test_percent_path_contains_is_bound_and_not_interpolated(self):
        def responder(sql, params):
            if "indisvalid" in sql:
                return []
            if "FROM emb_mxbai" in sql:
                return [search_row()]
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn), \
             patch.object(server, "embed_query", lambda text: "[0.1]"), \
             patch.object(server, "rerank_available", lambda: False):
            out = server.ltm_search("lease", k=1, rerank=False, path_contains="%")

        self.assertEqual(len(out["results"]), 1)
        self.assertEqual(out["results"][0]["snippet"], "PERCENT-SNIPPET")
        self.assertEqual(out["results"][0]["path"], "/vault/Taxes/100%.pdf")
        search_calls = [c for c in conn.calls if "FROM emb_mxbai" in c[0]]
        self.assertEqual(len(search_calls), 1)
        sql, params = search_calls[0]
        self.assertEqual(params["pc"], "%%%")
        self.assertIn(":pc", sql)
        self.assertNotIn("%%%", sql)
        self.assertNotIn("ILIKE '%", sql)
        self.assertNotIn(" OR ", sql)
        self.assertEqual(params["k"], 1)
        self.assertIsInstance(params["k"], int)
        self.assertNotIsInstance(params["k"], bool)


class NullMimeTests(unittest.TestCase):
    def test_null_mime_stays_json_null(self):
        def responder(sql, params):
            if "WHERE id = :v" in sql and params.get("v") == 22:
                return [document_row()]
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document(22)

        self.assertTrue(out["found"])
        self.assertIsNone(out["mime"])
        self.assertEqual(out["text"], "DOC-NULL-MIME-TEXT")
        self.assertEqual(out["path"], "/vault/Taxes/a.pdf")
        dumped = json.dumps(out)
        self.assertNotIn("None", dumped)
        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertEqual(params["v"], 22)
        self.assertIsInstance(params["v"], int)
        self.assertNotIsInstance(params["v"], bool)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("22", sql)


if __name__ == "__main__":
    unittest.main()
