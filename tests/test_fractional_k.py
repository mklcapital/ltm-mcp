"""A fractional k is truncated, then clamped into 1..MAX_K.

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


def _row(chunk_id, snippet, cosine):
    return (
        chunk_id,
        22,
        "lease",
        "Lease",
        "files",
        "/vault",
        "Taxes/a.pdf",
        "2024-05-06",
        "text",
        cosine,
        snippet,
    )


class FractionalKTests(unittest.TestCase):
    def _search(self, k):
        rows = [
            _row(1, "ALPHA-SNIPPET", 0.9),
            _row(2, "BETA-SNIPPET-SHOULD-NOT-LEAK", 0.8),
        ]
        conn = ScriptedConn(rows)
        with patch.multiple(
            server,
            db=lambda: conn,
            embed_query=lambda _text: "[1.0); DROP TABLE emb_mxbai;--",
            hnsw_ready=lambda _con: False,
            rerank_available=lambda: False,
        ):
            out = server.ltm_search("taxes", k=k, rerank=False)
        return out, conn

    def test_fraction_below_one_returns_the_first_hit(self):
        # int(0.9) is 0. The floor of the clamp is 1, so this must not become
        # LIMIT 0 (an empty answer) and must not round up to the second hit.
        out, conn = self._search(0.9)
        self.assertEqual(len(out["results"]), 1)
        self.assertEqual(out["results"][0]["snippet"], "ALPHA-SNIPPET")
        self.assertEqual(out["results"][0]["chunk_id"], 1)
        self.assertEqual(out["results"][0]["cosine"], 0.9)
        dumped = json.dumps(out)
        self.assertNotIn("BETA-SNIPPET-SHOULD-NOT-LEAK", dumped)
        self.assertNotIn("DROP TABLE", dumped)
        self.assertEqual(
            out["confidence"],
            "high (cosine only — enable rerank for a calibrated verdict)",
        )
        self.assertFalse(out["reranked"])
        self.assertNotIn("note", out)

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertEqual(params["k"], 1)
        self.assertNotIn("LIMIT 0", sql)
        self.assertNotIn("0.9", sql)
        self.assertNotIn("DROP", sql)
        self.assertEqual(params["e"], "[1.0); DROP TABLE emb_mxbai;--")
        self.assertNotIn("[1.0)", sql)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])

    def test_fraction_above_max_k_clamps_to_fifty(self):
        # int(80.9) is 80, which is still above MAX_K. The bound limit is 50,
        # not 80 and not 81.
        out, conn = self._search(80.9)
        self.assertEqual(len(out["results"]), 2)
        self.assertEqual(out["results"][0]["snippet"], "ALPHA-SNIPPET")
        self.assertEqual(out["results"][1]["snippet"], "BETA-SNIPPET-SHOULD-NOT-LEAK")
        self.assertEqual(
            out["confidence"],
            "high (cosine only — enable rerank for a calibrated verdict)",
        )
        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertEqual(params["k"], server.MAX_K)
        self.assertEqual(params["k"], 50)
        self.assertNotIn("80", sql)
        self.assertNotIn("81", sql)
        self.assertNotIn("DROP", sql)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])


if __name__ == "__main__":
    unittest.main()
