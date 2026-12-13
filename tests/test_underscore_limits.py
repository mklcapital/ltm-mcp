"""Underscores are digit separators for int(), and not digits for ids.

`k` and `max_chars` go through int(), so \"1_0\" is 10 and \"2_01\" is 201.
A document id uses str.isdigit(), so \"1_0\" stays a path lookup and must
not become document 10. No Postgres, Ollama, or rerank model.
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


class UnderscoreKTests(unittest.TestCase):
    def test_underscore_k_is_ten_not_one(self):
        rows = [
            (1, 21, "lease", "Alpha", "files", "/vault", "Taxes/a.pdf",
             "2024-05-06", "text", 0.91, "ALPHA-SNIPPET"),
            (2, 22, "lease", "Beta", "files", "/vault", "Taxes/b.pdf",
             "2024-05-07", "text", 0.5, "BETA-SNIPPET"),
            (3, 23, "lease", "Gamma", "files", "/vault", "Taxes/c.pdf",
             "2024-05-08", "text", 0.1, "GAMMA-SNIPPET"),
        ]
        conn = ScriptedConn(rows)
        out = _search(conn, k="1_0")
        self.assertEqual(
            [hit["snippet"] for hit in out["results"]],
            ["ALPHA-SNIPPET", "BETA-SNIPPET", "GAMMA-SNIPPET"],
        )
        self.assertEqual(len(out["results"]), 3)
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
        self.assertNotIn("LIMIT 8", sql)
        self.assertNotIn("LIMIT 1", sql)
        self.assertNotIn(" OR ", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual(params["k"], 10)
        self.assertIs(type(params["k"]), int)
        self.assertIsNot(type(params["k"]), bool)
        self.assertNotEqual(params["k"], 1)
        self.assertNotEqual(params["k"], 8)
        self.assertNotEqual(params["k"], 50)
        self.assertNotIn("1_0", sql)
        self.assertEqual(params["e"], "[0.100000]")
        self.assertNotIn("[0.100000]", sql)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])


class UnderscoreMaxCharsTests(unittest.TestCase):
    def test_underscore_max_chars_is_201_not_the_floor(self):
        text = ("A" * 250) + "SUFFIX-MUST-DROP"
        row = (
            22, "files", "/vault", "Taxes/a.pdf", "application/pdf", "lease",
            "Alpha", "2024-05-06", 4096, 3, 99999, "text", 0, "2024-05-07", text,
        )
        conn = ScriptedConn([row])
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document("22", max_chars="2_01")
        self.assertTrue(out["found"])
        self.assertEqual(out["text"], "A" * 201)
        self.assertEqual(len(out["text"]), 201)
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
        self.assertNotIn("2_01", sql)


class UnderscoreDocumentIdTests(unittest.TestCase):
    def test_underscore_id_is_a_path_not_document_ten(self):
        text = "PATH-1_0-TEXT"
        row = (
            10, "files", "/vault", "1_0", "application/pdf", "lease",
            "Alpha", "2024-05-06", 4096, 3, 99999, "text", 0, "2024-05-07", text,
        )
        conn = ScriptedConn([row])
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document("1_0")
        self.assertTrue(out["found"])
        self.assertFalse(out.get("ambiguous", False))
        self.assertEqual(out["text"], "PATH-1_0-TEXT")
        self.assertEqual(out["doc_id"], 10)
        self.assertEqual(out["path"], "/vault/1_0")
        self.assertNotIn("DOC-10-SHOULD-NOT-LEAK", json.dumps(out))
        self.assertNotIn("None", json.dumps(out))

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertIn("relpath = :v", sql)
        self.assertNotIn("WHERE id =", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual(params["v"], "1_0")
        self.assertIs(type(params["v"]), str)
        self.assertNotEqual(params["v"], 10)
        self.assertNotEqual(params["v"], 1)
        self.assertNotIn("PATH-1_0-TEXT", sql)
        self.assertNotIn("DOC-10", sql)


if __name__ == "__main__":
    unittest.main()
