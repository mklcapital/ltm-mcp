"""A negative rerank index selects from the end of the candidate list.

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


def _row(chunk_id, snippet, cosine, relpath):
    return (
        chunk_id,
        22,
        "lease",
        "Lease",
        "files",
        "/vault",
        relpath,
        "2024-05-06",
        "text",
        cosine,
        snippet,
    )


class NegativeRerankIndexTests(unittest.TestCase):
    def test_negative_one_is_the_last_candidate(self):
        # Three hits. order [-1] is the last row, not the first and not the
        # middle (which abs(-1) would select). Confidence follows that score,
        # not the earlier rows' high cosine.
        rows = [
            _row(1, "ALPHA-SNIPPET", 0.99, "Taxes/alpha.pdf"),
            _row(2, "MID-SNIPPET-SHOULD-NOT-LEAK", 0.99, "Taxes/mid.pdf"),
            _row(3, "TAIL-SNIPPET", 0.1, "Taxes/tail.pdf"),
        ]
        conn = ScriptedConn(rows)
        seen = {}

        def fake_rerank(query, texts, top_k):
            seen["query"] = query
            seen["texts"] = list(texts)
            seen["top_k"] = top_k
            return [-1], [6.5]

        with patch.multiple(
            server,
            db=lambda: conn,
            embed_query=lambda _text: "[1.0); DROP TABLE emb_mxbai;--",
            hnsw_ready=lambda _con: False,
            rerank_available=lambda: True,
            run_rerank=fake_rerank,
        ):
            out = server.ltm_search("taxes", k=1, rerank=True)

        self.assertEqual(len(out["results"]), 1)
        hit = out["results"][0]
        self.assertEqual(hit["snippet"], "TAIL-SNIPPET")
        self.assertEqual(hit["chunk_id"], 3)
        self.assertEqual(hit["path"], "/vault/Taxes/tail.pdf")
        self.assertEqual(hit["cosine"], 0.1)
        self.assertEqual(hit["rerank_score"], 6.5)
        self.assertTrue(out["reranked"])
        self.assertEqual(out["confidence"], "high")
        self.assertEqual(out["top_score"], {"rerank_score": 6.5})
        self.assertEqual(out["hnsw_index"], "not built yet (seq scan, slower)")
        self.assertNotIn("note", out)
        dumped = json.dumps(out)
        self.assertNotIn("ALPHA-SNIPPET", dumped)
        self.assertNotIn("MID-SNIPPET-SHOULD-NOT-LEAK", dumped)
        self.assertNotIn("DROP TABLE", dumped)
        self.assertNotIn("alpha.pdf", dumped)
        self.assertNotIn("mid.pdf", dumped)

        self.assertEqual(seen["query"], "taxes")
        self.assertEqual(seen["top_k"], 1)
        self.assertEqual(
            seen["texts"],
            ["ALPHA-SNIPPET", "MID-SNIPPET-SHOULD-NOT-LEAK", "TAIL-SNIPPET"],
        )

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertEqual(params["k"], server.RERANK_CANDIDATES)
        self.assertEqual(params["k"], 50)
        self.assertEqual(params["e"], "[1.0); DROP TABLE emb_mxbai;--")
        self.assertNotIn("DROP", sql)
        self.assertNotIn("[1.0)", sql)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])


if __name__ == "__main__":
    unittest.main()
