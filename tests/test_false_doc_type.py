"""A falsy doc_type is still a filter, not a request for every document.

No Postgres, Ollama, or rerank model. The HTTP server is never started.
"""

import json
import unittest
from unittest.mock import patch

import server


class ScriptedConn:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def run(self, sql, **params):
        self.calls.append((sql, params))
        if sql.startswith("SELECT"):
            return self.rows
        return []


class FalseDocTypeTests(unittest.TestCase):
    def test_false_doc_type_stays_a_bound_filter(self):
        # `if doc_type:` would drop this predicate and return every type.
        # False is a value, not "no filter": it is bound, and it is not
        # interpolated into the SQL.
        rows = [
            (
                7, 22, "lease", "Alpha", "files", "/vault", "Taxes/a.pdf",
                "2024-05-06", "text", 0.91, "ALPHA-SNIPPET",
            ),
        ]
        conn = ScriptedConn(rows)
        with patch.multiple(
            server,
            db=lambda: conn,
            embed_query=lambda _text: "[0.100000]",
            hnsw_ready=lambda _con: False,
            rerank_available=lambda: False,
        ):
            out = server.ltm_search("taxes", k=1, rerank=False, doc_type=False)

        self.assertEqual(len(out["results"]), 1)
        self.assertEqual(out["results"][0]["snippet"], "ALPHA-SNIPPET")
        self.assertEqual(out["results"][0]["doc_type"], "lease")
        self.assertEqual(out["results"][0]["path"], "/vault/Taxes/a.pdf")
        self.assertFalse(out["reranked"])
        self.assertNotIn("note", out)
        self.assertEqual(
            out["confidence"],
            "high (cosine only — enable rerank for a calibrated verdict)",
        )
        dumped = json.dumps(out)
        self.assertNotIn("False", dumped)
        self.assertNotIn("DROP", dumped)

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertIn("WHERE d.doc_type ILIKE :dt ", sql)
        self.assertNotIn(" AND ", sql)
        self.assertNotIn(" OR ", sql)
        self.assertNotIn("SET", sql)
        self.assertNotIn("False", sql)
        self.assertNotIn("false", sql)
        self.assertIs(params["dt"], False)
        self.assertIs(type(params["dt"]), bool)
        self.assertNotIn("pc", params)
        self.assertEqual(params["k"], 1)
        self.assertIs(type(params["k"]), int)
        self.assertNotIsInstance(params["k"], bool)
        self.assertNotEqual(params["k"], 50)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])


if __name__ == "__main__":
    unittest.main()
