"""Omitted rerank still uses the documented default, and path fetches keep the cap.

MCP clients often leave optional arguments unset. Search defaults to rerank=True:
without a reranker that must stay cosine order with k=8 and disclose the gap;
with a reranker it must score the 50-candidate pool and return 8 hits. Fetching
by path must still cap text at 20000 characters.

No Postgres, Ollama, or HTTP server. The rerank worker is faked.
"""

import unittest
from unittest.mock import patch

import server


class ScriptedConn:
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def run(self, sql, **params):
        self.calls.append((sql, params))
        return self.responder(sql, params)


def search_row(n):
    return (
        n,
        20 + n,
        "tax return",
        "Taxes",
        "vault",
        "/vault",
        "Taxes/%d.pdf" % n,
        None,
        "pdftotext",
        0.91 - (n * 0.001),
        "SNIPPET-%d" % n,
    )


def document_row(text):
    return (
        22,
        "vault",
        "/vault",
        "Taxes/a.pdf",
        "application/pdf",
        "tax return",
        "Taxes",
        None,
        12,
        1,
        99999,
        "pdftotext",
        False,
        None,
        text,
    )


class DefaultRerankAndPathLimitTests(unittest.TestCase):
    def test_omitted_rerank_without_worker_keeps_cosine_default_k(self):
        rows = [search_row(n) for n in range(1, 11)]

        def responder(sql, params):
            if "indisvalid" in sql:
                return []
            if "FROM emb_mxbai" in sql:
                return rows
            raise AssertionError("unexpected SQL: %s" % sql)

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn), patch.object(
            server, "embed_query", lambda query: "[0.200000]"
        ), patch.object(server, "rerank_available", lambda: False):
            out = server.ltm_search("QUERY-SHOULD-NOT-BE-IN-SQL")

        snippets = [hit["snippet"] for hit in out["results"]]
        self.assertEqual(snippets, ["SNIPPET-%d" % n for n in range(1, 9)])
        self.assertNotIn("SNIPPET-9", snippets)
        self.assertNotIn("SNIPPET-10", snippets)
        self.assertFalse(out["reranked"])
        self.assertIn("rerank requested but reranker unavailable", out["note"])
        search = [call for call in conn.calls if "FROM emb_mxbai" in call[0]]
        self.assertEqual(len(search), 1)
        sql, params = search[0]
        self.assertEqual(params["k"], 8)
        self.assertIsInstance(params["k"], int)
        self.assertNotIsInstance(params["k"], bool)
        self.assertNotIn("QUERY-SHOULD-NOT-BE-IN-SQL", sql)
        self.assertNotIn("ILIKE", sql)

    def test_omitted_rerank_with_worker_fetches_candidate_pool(self):
        rows = [search_row(n) for n in range(1, 11)]
        seen = {}

        def responder(sql, params):
            if "indisvalid" in sql:
                return []
            if "FROM emb_mxbai" in sql:
                return rows
            raise AssertionError("unexpected SQL: %s" % sql)

        def fake_rerank(query, texts, top_k):
            seen["query"] = query
            seen["texts"] = list(texts)
            seen["top_k"] = top_k
            return list(range(len(texts))), [9.0] * len(texts)

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn), patch.object(
            server, "embed_query", lambda query: "[0.200000]"
        ), patch.object(server, "rerank_available", lambda: True), patch.object(
            server, "run_rerank", fake_rerank
        ):
            out = server.ltm_search("QUERY-SHOULD-NOT-BE-IN-SQL")

        snippets = [hit["snippet"] for hit in out["results"]]
        self.assertEqual(snippets, ["SNIPPET-%d" % n for n in range(1, 9)])
        self.assertNotIn("SNIPPET-9", snippets)
        self.assertNotIn("SNIPPET-10", snippets)
        self.assertTrue(out["reranked"])
        self.assertEqual(seen["query"], "QUERY-SHOULD-NOT-BE-IN-SQL")
        self.assertEqual(seen["top_k"], 8)
        self.assertEqual(seen["texts"], ["SNIPPET-%d" % n for n in range(1, 11)])
        search = [call for call in conn.calls if "FROM emb_mxbai" in call[0]]
        self.assertEqual(len(search), 1)
        sql, params = search[0]
        self.assertEqual(params["k"], server.RERANK_CANDIDATES)
        self.assertEqual(params["k"], 50)
        self.assertNotEqual(params["k"], 8)
        self.assertNotIn("QUERY-SHOULD-NOT-BE-IN-SQL", sql)

    def test_omitted_max_chars_caps_path_fetch_at_twenty_thousand(self):
        body = ("A" * 20000) + "SUFFIX-MUST-DROP"

        def responder(sql, params):
            if "WHERE relpath = :v OR (root || '/' || relpath) = :v" in sql:
                self.assertEqual(params["v"], "Taxes/a.pdf")
                return [document_row(body)]
            if "ILIKE" in sql:
                raise AssertionError("exact path must not fall through to fragment search")
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document("Taxes/a.pdf")

        self.assertTrue(out["found"])
        self.assertEqual(out["text"], "A" * 20000)
        self.assertTrue(out["truncated"])
        self.assertEqual(out["char_count"], 99999)
        self.assertNotIn("SUFFIX-MUST-DROP", out["text"])
        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE relpath = :v OR (root || '/' || relpath) = :v", sql)
        self.assertEqual(params["v"], "Taxes/a.pdf")
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("20000", sql)


if __name__ == "__main__":
    unittest.main()
