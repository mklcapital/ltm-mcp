"""Null document dates stay JSON null, a float max_chars truncates, and a
whitespace query is still embedded.

No Postgres, Ollama, or HTTP server.
"""

import json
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


def document_row(doc_id, text, doc_date, ingested):
    return (
        doc_id,
        "vault",
        "/vault",
        "Taxes/a.pdf",
        "application/pdf",
        "tax return",
        "Taxes",
        doc_date,
        12,
        1,
        99999,
        "pdftotext",
        False,
        ingested,
        text,
    )


class NullDateLimitAndQueryTests(unittest.TestCase):
    def test_document_null_dates_stay_json_null(self):
        def responder(sql, params):
            if "WHERE id = :v" in sql:
                self.assertEqual(params["v"], 22)
                self.assertIsInstance(params["v"], int)
                self.assertNotIsInstance(params["v"], bool)
                return [document_row(22, "DOC-NULL-DATE-TEXT", None, None)]
            if "ILIKE" in sql:
                raise AssertionError("integer id must not fall through to fragment search")
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document(22)

        self.assertTrue(out["found"])
        self.assertIsNone(out["doc_date"])
        self.assertIsNone(out["ingested_at"])
        self.assertEqual(out["text"], "DOC-NULL-DATE-TEXT")
        self.assertEqual(out["path"], "/vault/Taxes/a.pdf")
        dumped = json.dumps(out)
        self.assertNotIn("None", dumped)
        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertEqual(params["v"], 22)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("22", sql)

    def test_float_max_chars_truncates_to_floor_then_minimum(self):
        body = ("A" * 200) + "SUFFIX-MUST-DROP"

        def responder(sql, params):
            if "WHERE id = :v" in sql:
                return [document_row(22, body, None, None)]
            if "ILIKE" in sql:
                raise AssertionError("integer id must not fall through to fragment search")
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document(22, max_chars=1.9)

        self.assertTrue(out["found"])
        self.assertEqual(out["text"], "A" * 200)
        self.assertTrue(out["truncated"])
        self.assertEqual(out["char_count"], 99999)
        self.assertNotIn("SUFFIX-MUST-DROP", out["text"])
        self.assertEqual(len(conn.calls), 1)
        self.assertIn("WHERE id = :v", conn.calls[0][0])
        self.assertNotIn("ILIKE", conn.calls[0][0])

    def test_whitespace_query_is_embedded_and_absent_from_sql(self):
        def responder(sql, params):
            if "indisvalid" in sql:
                return []
            if "FROM emb_mxbai" in sql:
                return [
                    (
                        7,
                        22,
                        "tax return",
                        "Taxes",
                        "vault",
                        "/vault",
                        "Taxes/a.pdf",
                        None,
                        "pdftotext",
                        0.91,
                        "SPACE-QUERY-SNIPPET",
                    )
                ]
            raise AssertionError("unexpected SQL: %s" % sql)

        conn = ScriptedConn(responder)
        seen = []

        def embed(query):
            seen.append(query)
            return "[0.200000]"

        with patch.object(server, "db", lambda: conn), patch.object(
            server, "embed_query", embed
        ), patch.object(server, "rerank_available", lambda: False):
            out = server.ltm_search("   ", k=1, rerank=False)

        self.assertEqual(seen, ["   "])
        self.assertEqual(out["query"], "   ")
        self.assertEqual(len(out["results"]), 1)
        self.assertEqual(out["results"][0]["snippet"], "SPACE-QUERY-SNIPPET")
        search = [call for call in conn.calls if "FROM emb_mxbai" in call[0]]
        self.assertEqual(len(search), 1)
        sql, params = search[0]
        self.assertEqual(params["k"], 1)
        self.assertIsInstance(params["k"], int)
        self.assertNotIsInstance(params["k"], bool)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("   ", sql)


if __name__ == "__main__":
    unittest.main()
