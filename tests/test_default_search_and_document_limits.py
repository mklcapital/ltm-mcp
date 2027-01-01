"""Omitted limits still use the documented defaults.

MCP clients often leave optional arguments unset. Search must ask for 8 hits,
not 1 or 50. Document fetch must cap text at 20000 characters, not the 200
floor or the 500000 ceiling.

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


class DefaultLimitTests(unittest.TestCase):
    def test_omitted_k_binds_default_eight(self):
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
            out = server.ltm_search("QUERY-SHOULD-NOT-BE-IN-SQL", rerank=False)

        snippets = [hit["snippet"] for hit in out["results"]]
        self.assertEqual(snippets, ["SNIPPET-%d" % n for n in range(1, 9)])
        self.assertNotIn("SNIPPET-9", snippets)
        self.assertNotIn("SNIPPET-10", snippets)
        search = [call for call in conn.calls if "FROM emb_mxbai" in call[0]]
        self.assertEqual(len(search), 1)
        sql, params = search[0]
        self.assertEqual(params["k"], 8)
        self.assertIsInstance(params["k"], int)
        self.assertNotIsInstance(params["k"], bool)
        self.assertNotIn("QUERY-SHOULD-NOT-BE-IN-SQL", sql)
        self.assertNotIn("ILIKE", sql)

    def test_omitted_max_chars_caps_at_twenty_thousand(self):
        body = ("A" * 20000) + "SUFFIX-MUST-DROP"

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
            out = server.ltm_get_document(22)

        self.assertTrue(out["found"])
        self.assertEqual(out["text"], "A" * 20000)
        self.assertTrue(out["truncated"])
        self.assertEqual(out["char_count"], 99999)
        self.assertNotIn("SUFFIX-MUST-DROP", out["text"])
        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertEqual(params["v"], 22)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("20000", sql)


if __name__ == "__main__":
    unittest.main()
