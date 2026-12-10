"""A falsy doc_type still filters, and a padded max_chars string still caps text.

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


class ZeroDocTypeTests(unittest.TestCase):
    def test_zero_doc_type_is_still_a_filter(self):
        # `0` is falsy but not None. Dropping it would search the whole corpus.
        # The bound value stays an int, and the hit keeps its own type.
        row = (
            7, 22, "lease", "Alpha", "files", "/vault", "Taxes/a.pdf",
            "2024-05-06", "text", 0.91, "LEASE-SNIPPET",
        )
        conn = ScriptedConn([row])
        with patch.multiple(
            server,
            db=lambda: conn,
            embed_query=lambda _text: "[0.100000]",
            hnsw_ready=lambda _con: False,
            rerank_available=lambda: False,
        ):
            out = server.ltm_search("taxes", k=1, rerank=False, doc_type=0)

        self.assertEqual(len(out["results"]), 1)
        hit = out["results"][0]
        self.assertEqual(hit["doc_type"], "lease")
        self.assertNotEqual(hit["doc_type"], "0")
        self.assertEqual(hit["snippet"], "LEASE-SNIPPET")
        self.assertEqual(hit["path"], "/vault/Taxes/a.pdf")
        self.assertFalse(out["reranked"])
        self.assertNotIn("note", out)
        self.assertEqual(
            out["confidence"],
            "high (cosine only — enable rerank for a calibrated verdict)",
        )
        dumped = json.dumps(out)
        self.assertNotIn("None", dumped)

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertIn("d.doc_type ILIKE :dt", sql)
        self.assertNotIn(" OR ", sql)
        self.assertNotIn("ILIKE 0", sql)
        self.assertNotIn("ILIKE '0'", sql)
        self.assertNotIn(":pc", sql)
        self.assertEqual(params["dt"], 0)
        self.assertIs(type(params["dt"]), int)
        self.assertNotIn("pc", params)
        self.assertEqual(params["k"], 1)
        self.assertEqual(params["e"], "[0.100000]")
        self.assertNotIn("[0.100000]", sql)
        self.assertNotIn("LEASE-SNIPPET", sql)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])


class SpacedMaxCharsTests(unittest.TestCase):
    def test_padded_max_chars_still_drops_the_suffix(self):
        # int() accepts surrounding spaces. A parser that rejected them and
        # fell back to the 20000 default would return the suffix.
        text = ("A" * 201) + "SUFFIX-MUST-DROP"
        row = (
            22, "files", "/vault", "Taxes/a.pdf", "application/pdf", "tax return",
            "Title", "2024-05-06", 4096, 3, 99999, "text", 0,
            "2024-05-06T00:00:00", text,
        )
        conn = ScriptedConn([row])
        with patch.multiple(server, db=lambda: conn):
            out = server.ltm_get_document("22", max_chars="  201  ")

        self.assertTrue(out["found"])
        self.assertTrue(out["truncated"])
        self.assertEqual(out["text"], "A" * 201)
        self.assertEqual(len(out["text"]), 201)
        self.assertNotIn("SUFFIX-MUST-DROP", out["text"])
        self.assertEqual(out["char_count"], 99999)
        self.assertEqual(out["path"], "/vault/Taxes/a.pdf")
        self.assertEqual(out["doc_id"], 22)
        dumped = json.dumps(out)
        self.assertNotIn("SUFFIX-MUST-DROP", dumped)
        self.assertNotIn("None", dumped)

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual(params["v"], 22)
        self.assertIs(type(params["v"]), int)
        self.assertNotIn("201", sql)
        self.assertNotIn("SUFFIX-MUST-DROP", sql)


if __name__ == "__main__":
    unittest.main()
