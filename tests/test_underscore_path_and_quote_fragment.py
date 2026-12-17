"""Exact paths keep LIKE wildcards literal, and a fragment quote stays bound.

No Postgres, Ollama, or rerank model. The HTTP server is never started.
"""

import json
import unittest
from unittest.mock import patch

import server


def doc(doc_id, relpath, text, root="/vault"):
    return (
        doc_id, "files", root, relpath, "application/pdf", "tax return",
        "Title", "2024-05-06", 10, 1, 99999, "text", 0, "2024-05-07", text,
    )


class ScriptedConn:
    def __init__(self, exact_rows, ilike_rows):
        self.exact_rows = exact_rows
        self.ilike_rows = ilike_rows
        self.calls = []

    def run(self, sql, **params):
        self.calls.append((sql, params))
        if "ILIKE" in sql:
            return self.ilike_rows
        return self.exact_rows


class UnderscorePathAndQuoteFragmentTests(unittest.TestCase):
    def test_exact_underscore_path_is_not_a_wildcard(self):
        # `_` is a LIKE wildcard. The exact-path query must bind it as text
        # and return that document, not a sibling the wildcard would match.
        conn = ScriptedConn(
            [doc(22, "Taxes/a_b.pdf", "UNDERSCORE-DOC-TEXT")],
            [doc(99, "Taxes/axb.pdf", "WILDCARD-SHOULD-NOT-LEAK")],
        )
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document("Taxes/a_b.pdf")

        self.assertTrue(out["found"])
        self.assertNotIn("ambiguous", out)
        self.assertEqual(out["doc_id"], 22)
        self.assertEqual(out["text"], "UNDERSCORE-DOC-TEXT")
        self.assertEqual(out["path"], "/vault/Taxes/a_b.pdf")
        self.assertFalse(out["truncated"])
        self.assertEqual(out["char_count"], 99999)
        dumped = json.dumps(out)
        self.assertNotIn("WILDCARD-SHOULD-NOT-LEAK", dumped)
        self.assertNotIn("Taxes/axb.pdf", dumped)

        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE relpath = :v OR (root || '/' || relpath) = :v", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("WHERE id", sql)
        self.assertEqual(params["v"], "Taxes/a_b.pdf")
        self.assertNotIn("%", params["v"])
        self.assertNotIn("Taxes/a_b.pdf", sql)

    def test_quote_fragment_is_bound_and_ambiguous(self):
        # A quote in a fragment must not be interpolated into the SQL, and
        # two matches must not return either document's text.
        key = "a' OR '1'='1"
        conn = ScriptedConn(
            [],
            [
                doc(8, "Taxes/a.pdf", "LEAK-ONE-FULL-TEXT"),
                doc(9, "Taxes/b.pdf", "LEAK-TWO-FULL-TEXT"),
            ],
        )
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document(key)

        self.assertFalse(out["found"])
        self.assertTrue(out["ambiguous"])
        self.assertNotIn("text", out)
        dumped = json.dumps(out)
        self.assertNotIn("LEAK-ONE-FULL-TEXT", dumped)
        self.assertNotIn("LEAK-TWO-FULL-TEXT", dumped)
        self.assertEqual(len(out["candidates"]), 2)
        self.assertEqual(out["candidates"][0]["doc_id"], 8)
        self.assertEqual(out["candidates"][0]["path"], "/vault/Taxes/a.pdf")
        self.assertEqual(out["candidates"][1]["doc_id"], 9)
        self.assertEqual(out["candidates"][1]["path"], "/vault/Taxes/b.pdf")
        self.assertNotIn("text", out["candidates"][0])
        self.assertNotIn("text", out["candidates"][1])

        self.assertEqual(len(conn.calls), 2)
        exact_sql, exact_params = conn.calls[0]
        ilike_sql, ilike_params = conn.calls[1]
        self.assertNotIn("ILIKE", exact_sql)
        self.assertEqual(exact_params["v"], key)
        self.assertIn("ILIKE :v", ilike_sql)
        self.assertNotIn(" OR ", ilike_sql)
        self.assertNotIn("1'='1", ilike_sql)
        self.assertNotIn(key, ilike_sql)
        self.assertEqual(ilike_params["v"], "%" + key + "%")
        self.assertNotIn("WHERE id", exact_sql)
        self.assertNotIn("WHERE id", ilike_sql)


if __name__ == "__main__":
    unittest.main()
