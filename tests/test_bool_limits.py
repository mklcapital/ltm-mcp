"""Boolean k and max_chars clamp instead of dumping the default page.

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


def _search(conn, **kwargs):
    with patch.multiple(
        server,
        db=lambda: conn,
        embed_query=lambda _text: "[0.100000]",
        hnsw_ready=lambda _con: False,
        rerank_available=lambda: False,
    ):
        return server.ltm_search("taxes", rerank=False, **kwargs)


class BoolKTests(unittest.TestCase):
    def test_bool_k_returns_one_hit_not_the_default_page(self):
        # bool is an int subclass. int(True) is 1 and int(False) is 0, which
        # the floor then raises to 1. Either boolean must not fall through to
        # the default page of 8, and the bound limit must be an int, not a bool.
        rows = [
            (1, 21, "lease", "Alpha", "files", "/vault", "Taxes/a.pdf",
             "2024-05-06", "text", 0.91, "ALPHA-SNIPPET"),
            (2, 22, "lease", "Beta", "files", "/vault", "Taxes/b.pdf",
             "2024-05-07", "text", 0.5, "BETA-SHOULD-NOT-LEAK"),
            (3, 23, "lease", "Gamma", "files", "/vault", "Taxes/c.pdf",
             "2024-05-08", "text", 0.1, "GAMMA-SHOULD-NOT-LEAK"),
        ]
        for flag in (True, False):
            conn = ScriptedConn(rows)
            out = _search(conn, k=flag)
            self.assertEqual(
                [hit["snippet"] for hit in out["results"]],
                ["ALPHA-SNIPPET"],
            )
            dumped = json.dumps(out)
            self.assertNotIn("BETA-SHOULD-NOT-LEAK", dumped)
            self.assertNotIn("GAMMA-SHOULD-NOT-LEAK", dumped)
            self.assertEqual(out["results"][0]["path"], "/vault/Taxes/a.pdf")
            self.assertFalse(out["reranked"])
            self.assertNotIn("note", out)
            self.assertEqual(
                out["confidence"],
                "high (cosine only — enable rerank for a calibrated verdict)",
            )

            selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
            self.assertEqual(len(selects), 1)
            sql, params = selects[0]
            self.assertIn("LIMIT :k", sql)
            self.assertNotIn("LIMIT 8", sql)
            self.assertNotIn(" OR ", sql)
            self.assertNotIn("ILIKE", sql)
            self.assertEqual(params["k"], 1)
            self.assertIs(type(params["k"]), int)
            self.assertIsNot(type(params["k"]), bool)
            self.assertNotEqual(params["k"], 8)
            self.assertNotEqual(params["k"], 50)
            self.assertEqual(params["e"], "[0.100000]")
            self.assertNotIn("[0.100000]", sql)
            self.assertNotIn("BETA-SHOULD-NOT-LEAK", sql)
            self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])


class BoolMaxCharsTests(unittest.TestCase):
    def test_bool_max_chars_uses_the_floor_not_the_whole_document(self):
        # int(True) is 1 and int(False) is 0. Both are below the 200-character
        # floor, so neither may return the suffix past that floor.
        text = ("A" * 250) + "SUFFIX-MUST-DROP"
        row = (
            22, "files", "/vault", "Taxes/a.pdf", "application/pdf", "lease",
            "Alpha", "2024-05-06", 4096, 3, 99999, "text", 0, "2024-05-07", text,
        )
        for flag in (True, False):
            conn = ScriptedConn([row])
            with patch.object(server, "db", lambda: conn):
                out = server.ltm_get_document("22", max_chars=flag)
            self.assertTrue(out["found"])
            self.assertEqual(out["text"], "A" * 200)
            self.assertEqual(len(out["text"]), 200)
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
            self.assertNotIn("250", sql)


if __name__ == "__main__":
    unittest.main()
