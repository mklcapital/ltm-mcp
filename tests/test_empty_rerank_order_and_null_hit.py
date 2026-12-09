"""An empty rerank order drops cosine hits, and null hit fields stay null.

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


def _search_row():
    return (
        7,
        22,
        None,
        None,
        None,
        "/vault",
        "Taxes/a.pdf",
        None,
        None,
        0.9,
        None,
    )


class EmptyRerankOrderTests(unittest.TestCase):
    def test_empty_order_does_not_return_cosine_hits(self):
        # order [] is not "keep cosine order". The score still gates
        # confidence, and neither candidate snippet is returned.
        rows = [
            (
                1, 22, "lease", "Alpha", "files", "/vault", "Taxes/alpha.pdf",
                "2024-05-06", "text", 0.99, "ALPHA-SHOULD-NOT-LEAK",
            ),
            (
                2, 23, "lease", "Beta", "files", "/vault", "Taxes/beta.pdf",
                "2024-05-06", "text", 0.2, "BETA-SHOULD-NOT-LEAK",
            ),
        ]
        conn = ScriptedConn(rows)
        seen = {}

        def fake_rerank(query, texts, top_k):
            seen["query"] = query
            seen["texts"] = list(texts)
            seen["top_k"] = top_k
            return [], [6.5]

        with patch.multiple(
            server,
            db=lambda: conn,
            embed_query=lambda _text: "[0.100000]",
            hnsw_ready=lambda _con: False,
            rerank_available=lambda: True,
            run_rerank=fake_rerank,
        ):
            out = server.ltm_search("taxes", k=2, rerank=True)

        self.assertEqual(out["results"], [])
        self.assertTrue(out["reranked"])
        self.assertEqual(out["confidence"], "high")
        self.assertEqual(out["top_score"], {"rerank_score": 6.5})
        self.assertEqual(out["hnsw_index"], "not built yet (seq scan, slower)")
        self.assertNotIn("note", out)
        dumped = json.dumps(out)
        self.assertNotIn("ALPHA-SHOULD-NOT-LEAK", dumped)
        self.assertNotIn("BETA-SHOULD-NOT-LEAK", dumped)
        self.assertNotIn("alpha.pdf", dumped)
        self.assertNotIn("beta.pdf", dumped)
        self.assertNotIn("0.99", dumped)

        self.assertEqual(seen["query"], "taxes")
        self.assertEqual(seen["top_k"], 2)
        self.assertEqual(seen["texts"], ["ALPHA-SHOULD-NOT-LEAK", "BETA-SHOULD-NOT-LEAK"])

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertEqual(params["k"], server.RERANK_CANDIDATES)
        self.assertEqual(params["k"], 50)
        self.assertEqual(params["e"], "[0.100000]")
        self.assertNotIn("[0.100000]", sql)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])


class NullSearchHitTests(unittest.TestCase):
    def test_null_title_and_chunk_do_not_stringify_none(self):
        # title and source are passed through. doc_type falls back to
        # "untyped". A null chunk is an empty snippet, not the string "None".
        conn = ScriptedConn([_search_row()])
        with patch.multiple(
            server,
            db=lambda: conn,
            embed_query=lambda _text: "[0.100000]",
            hnsw_ready=lambda _con: False,
            rerank_available=lambda: False,
        ):
            out = server.ltm_search("taxes", k=1, rerank=False)

        self.assertEqual(len(out["results"]), 1)
        hit = out["results"][0]
        self.assertIsNone(hit["title"])
        self.assertIsNone(hit["source"])
        self.assertIsNone(hit["doc_date"])
        self.assertIsNone(hit["extraction"])
        self.assertEqual(hit["doc_type"], "untyped")
        self.assertEqual(hit["snippet"], "")
        self.assertEqual(hit["path"], "/vault/Taxes/a.pdf")
        self.assertEqual(hit["doc_id"], 22)
        self.assertEqual(hit["chunk_id"], 7)
        self.assertEqual(hit["cosine"], 0.9)
        self.assertNotIn("rerank_score", hit)
        self.assertFalse(out["reranked"])
        self.assertNotIn("note", out)
        self.assertNotIn("None", json.dumps(out))

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertEqual(params["k"], 1)
        self.assertNotEqual(params["k"], server.RERANK_CANDIDATES)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])


if __name__ == "__main__":
    unittest.main()
