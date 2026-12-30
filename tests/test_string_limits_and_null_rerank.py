"""String limits coerce to integers, and a null rerank flag skips the worker.

MCP clients often send numbers as strings. A string `k` or `max_chars` must
still clamp the result. `rerank=None` is falsey, so the worker must not run
even when it is available.

No Postgres, Ollama, or HTTP server.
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


def search_rows():
    return [
        (7, 22, "tax return", "Taxes", "vault", "/vault", "Taxes/a.pdf", None, "pdftotext", 0.91, "ALPHA-SNIPPET"),
        (8, 23, "tax return", "Taxes", "vault", "/vault", "Taxes/b.pdf", None, "pdftotext", 0.90, "BETA-SNIPPET"),
        (9, 24, "tax return", "Taxes", "vault", "/vault", "Taxes/c.pdf", None, "pdftotext", 0.89, "GAMMA-SHOULD-NOT-LEAK"),
    ]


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


class StringLimitAndNullRerankTests(unittest.TestCase):
    def test_string_k_binds_integer_limit_and_null_rerank_skips_worker(self):
        def responder(sql, params):
            if "indisvalid" in sql:
                return []
            if "FROM emb_mxbai" in sql:
                return search_rows()
            raise AssertionError("unexpected SQL: %s" % sql)

        conn = ScriptedConn(responder)
        rerank_calls = []

        def boom(*args, **kwargs):
            rerank_calls.append((args, kwargs))
            raise AssertionError("rerank worker must not run")

        with patch.object(server, "db", lambda: conn), patch.object(
            server, "embed_query", lambda query: "[0.200000]"
        ), patch.object(server, "rerank_available", lambda: True), patch.object(
            server, "run_rerank", boom
        ):
            out = server.ltm_search("QUERY-SHOULD-NOT-BE-IN-SQL", k="2", rerank=None)

        self.assertEqual(rerank_calls, [])
        self.assertFalse(out["reranked"])
        self.assertEqual(
            [hit["snippet"] for hit in out["results"]],
            ["ALPHA-SNIPPET", "BETA-SNIPPET"],
        )
        self.assertNotIn("GAMMA-SHOULD-NOT-LEAK", str(out))
        search = [call for call in conn.calls if "FROM emb_mxbai" in call[0]]
        self.assertEqual(len(search), 1)
        sql, params = search[0]
        self.assertEqual(params["k"], 2)
        self.assertIsInstance(params["k"], int)
        self.assertNotIsInstance(params["k"], bool)
        self.assertNotIn("QUERY-SHOULD-NOT-BE-IN-SQL", sql)
        self.assertNotIn("ILIKE", sql)

    def test_string_max_chars_truncates_document_text(self):
        body = ("A" * 201) + "SUFFIX-MUST-DROP"

        def responder(sql, params):
            if "WHERE id = :v" in sql:
                self.assertEqual(params["v"], 22)
                self.assertIsInstance(params["v"], int)
                self.assertNotIsInstance(params["v"], bool)
                return [document_row(body)]
            if "ILIKE" in sql:
                raise AssertionError("integer id must not fall through to fragment search")
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document(22, max_chars="201")

        self.assertTrue(out["found"])
        self.assertEqual(out["text"], "A" * 201)
        self.assertTrue(out["truncated"])
        self.assertEqual(out["char_count"], 99999)
        self.assertNotIn("SUFFIX-MUST-DROP", out["text"])
        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertEqual(params["v"], 22)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("201", sql)


if __name__ == "__main__":
    unittest.main()
