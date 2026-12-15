"""k truncates toward zero, and a zero byte count is not a missing date.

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


class TruncatingKTests(unittest.TestCase):
    def test_k_one_point_nine_keeps_one_hit(self):
        # int(1.9) is 1, then the floor of 1 applies. Rounding would return
        # both hits. 0.9 is a different case: it is 0 and then clamped up.
        rows = [
            (
                7, 22, "lease", "Alpha", "files", "/vault", "Taxes/a.pdf",
                "2024-05-06", "text", 0.91, "ALPHA-SNIPPET",
            ),
            (
                8, 23, "lease", "Beta", "files", "/vault", "Taxes/b.pdf",
                "2024-05-07", "text", 0.2, "BETA-SHOULD-NOT-LEAK",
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
            out = server.ltm_search("taxes", k=1.9, rerank=False)

        self.assertEqual(len(out["results"]), 1)
        self.assertEqual(out["results"][0]["snippet"], "ALPHA-SNIPPET")
        self.assertEqual(out["results"][0]["path"], "/vault/Taxes/a.pdf")
        dumped = json.dumps(out)
        self.assertNotIn("BETA-SHOULD-NOT-LEAK", dumped)
        self.assertFalse(out["reranked"])
        self.assertNotIn("note", out)
        self.assertEqual(
            out["confidence"],
            "high (cosine only — enable rerank for a calibrated verdict)",
        )

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertEqual(params["k"], 1)
        self.assertIs(type(params["k"]), int)
        self.assertNotIsInstance(params["k"], bool)
        self.assertNotEqual(params["k"], 2)
        self.assertNotEqual(params["k"], 8)
        self.assertNotEqual(params["k"], 50)
        self.assertNotIn("1.9", sql)
        self.assertNotIn("SET", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("BETA-SHOULD-NOT-LEAK", sql)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])


class ZeroCountTests(unittest.TestCase):
    def test_zero_bytes_stay_zero_and_zero_date_is_null(self):
        # A missing date is falsy and becomes null. A document of zero bytes
        # is a real count and must stay 0, not null and not the string "None".
        row = (
            22, "files", "/vault", "Taxes/a.pdf", "application/pdf", "tax return",
            "Title", 0, 0, 0, 99999, "text", 0, 0, "DOC-ZERO-TEXT",
        )
        conn = ScriptedConn([row])
        with patch.multiple(server, db=lambda: conn):
            out = server.ltm_get_document("22")

        self.assertTrue(out["found"])
        self.assertEqual(out["text"], "DOC-ZERO-TEXT")
        self.assertEqual(out["doc_id"], 22)
        self.assertEqual(out["path"], "/vault/Taxes/a.pdf")
        self.assertEqual(out["char_count"], 99999)
        self.assertIsNone(out["doc_date"])
        self.assertIsNone(out["ingested_at"])
        self.assertEqual(out["bytes"], 0)
        self.assertIs(type(out["bytes"]), int)
        self.assertEqual(out["chunk_count"], 0)
        self.assertIs(type(out["chunk_count"]), int)
        self.assertFalse(out["truncated"])
        dumped = json.dumps(out)
        self.assertNotIn("None", dumped)
        self.assertNotIn('"bytes": null', dumped)
        self.assertNotIn('"chunk_count": null', dumped)

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual(params["v"], 22)
        self.assertIs(type(params["v"]), int)


if __name__ == "__main__":
    unittest.main()
