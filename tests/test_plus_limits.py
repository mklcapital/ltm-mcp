"""A leading plus is a sign for int(), then the existing clamps still apply.

`k=\"+2\"` is limit 2. `k=\"+0\"` is 0 and is raised to 1, not left unbounded.
`max_chars=\"+199\"` is 199 and is raised to the 200-character floor.
Neither string is interpolated into SQL. No Postgres, Ollama, or rerank model.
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


def _search(conn, **kwargs):
    with patch.multiple(
        server,
        db=lambda: conn,
        embed_query=lambda _text: "[0.100000]",
        hnsw_ready=lambda _con: False,
        rerank_available=lambda: False,
    ):
        return server.ltm_search("taxes", rerank=False, **kwargs)


def _rows():
    return [
        (1, 21, "lease", "Alpha", "files", "/vault", "Taxes/a.pdf",
         "2024-05-06", "text", 0.91, "ALPHA-SNIPPET"),
        (2, 22, "lease", "Beta", "files", "/vault", "Taxes/b.pdf",
         "2024-05-07", "text", 0.5, "BETA-SNIPPET"),
        (3, 23, "lease", "Gamma", "files", "/vault", "Taxes/c.pdf",
         "2024-05-08", "text", 0.1, "GAMMA-SHOULD-NOT-LEAK"),
    ]


class PlusKTests(unittest.TestCase):
    def test_plus_two_is_two_and_plus_zero_clamps_to_one(self):
        conn = ScriptedConn(_rows())
        out = _search(conn, k="+2")
        self.assertEqual(
            [hit["snippet"] for hit in out["results"]],
            ["ALPHA-SNIPPET", "BETA-SNIPPET"],
        )
        self.assertNotIn("GAMMA-SHOULD-NOT-LEAK", json.dumps(out))
        self.assertFalse(out["reranked"])
        self.assertNotIn("note", out)
        self.assertEqual(
            out["confidence"],
            "high (cosine only — enable rerank for a calibrated verdict)",
        )
        self.assertEqual(out["results"][0]["path"], "/vault/Taxes/a.pdf")

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertIn("LIMIT :k", sql)
        self.assertNotIn(" OR ", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual(params["k"], 2)
        self.assertIs(type(params["k"]), int)
        self.assertIsNot(type(params["k"]), bool)
        self.assertNotEqual(params["k"], 1)
        self.assertNotEqual(params["k"], 8)
        self.assertNotEqual(params["k"], 50)
        self.assertNotIn("+2", sql)
        self.assertNotIn("+", sql)
        self.assertEqual(params["e"], "[0.100000]")
        self.assertNotIn("[0.100000]", sql)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])

        conn = ScriptedConn(_rows())
        out = _search(conn, k="+0")
        self.assertEqual(
            [hit["snippet"] for hit in out["results"]],
            ["ALPHA-SNIPPET"],
        )
        self.assertNotIn("BETA-SNIPPET", json.dumps(out))
        self.assertNotIn("GAMMA-SHOULD-NOT-LEAK", json.dumps(out))
        self.assertEqual(len(out["results"]), 1)
        self.assertFalse(out["reranked"])
        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertEqual(params["k"], 1)
        self.assertIs(type(params["k"]), int)
        self.assertIsNot(type(params["k"]), bool)
        self.assertNotIn("+0", sql)
        self.assertNotIn("LIMIT 0", sql)
        self.assertNotIn("LIMIT 8", sql)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])


class PlusMaxCharsTests(unittest.TestCase):
    def test_plus_199_is_the_200_floor(self):
        text = ("A" * 250) + "SUFFIX-MUST-DROP"
        row = (
            22, "files", "/vault", "Taxes/a.pdf", "application/pdf", "lease",
            "Alpha", "2024-05-06", 4096, 3, 99999, "text", 0, "2024-05-07", text,
        )
        conn = ScriptedConn([row])
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document("22", max_chars="+199")
        self.assertTrue(out["found"])
        self.assertEqual(out["text"], "A" * 200)
        self.assertEqual(len(out["text"]), 200)
        self.assertNotEqual(len(out["text"]), 199)
        self.assertTrue(out["truncated"])
        self.assertEqual(out["char_count"], 99999)
        self.assertEqual(out["path"], "/vault/Taxes/a.pdf")
        self.assertNotIn("SUFFIX-MUST-DROP", json.dumps(out))
        self.assertNotIn("None", json.dumps(out))

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual(params["v"], 22)
        self.assertIs(type(params["v"]), int)
        self.assertNotIn("SUFFIX-MUST-DROP", sql)
        self.assertNotIn("+199", sql)
        self.assertNotIn("199", sql)


if __name__ == "__main__":
    unittest.main()
