"""Null document text and the stats reranker flag.

A document row can have a NULL text column. The fetch must return an empty
string, not the word None, and must not invent a body. Stats must say whether
the reranker is actually available.

No Postgres or Ollama.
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


def null_text_row():
    return (
        22, "disk", "/vault", "Taxes/a.pdf", "application/pdf", "lease",
        "Lease", None, 100, 2, None, "pdftotext", 0, None, None,
    )


class NullDocumentTextTests(unittest.TestCase):
    def test_null_text_is_empty_and_does_not_stringify_none(self):
        def responder(sql, params):
            if "WHERE id = :v" in sql and params.get("v") == 22:
                return [null_text_row()]
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document(22)

        self.assertTrue(out["found"])
        self.assertEqual(out["doc_id"], 22)
        self.assertEqual(out["text"], "")
        self.assertFalse(out["truncated"])
        self.assertIsNone(out["char_count"])
        self.assertEqual(out["path"], "/vault/Taxes/a.pdf")
        dumped = json.dumps(out)
        self.assertNotIn("None", dumped)
        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertEqual(params["v"], 22)
        self.assertIsInstance(params["v"], int)
        self.assertNotIsInstance(params["v"], bool)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("22", sql)


class StatsConn:
    def run(self, sql, **params):
        if "GROUP BY" in sql:
            return []
        if "count(*) FROM documents" in sql:
            return [(0,)]
        if "count(*) FROM doc_chunks" in sql:
            return [(0,)]
        if "count(*) FROM emb_mxbai" in sql:
            return [(0,)]
        if "pg_size_pretty" in sql:
            return [("0 bytes", "0 bytes", "0 bytes", "0 bytes")]
        if "indisvalid" in sql:
            return []
        raise AssertionError(sql)


class RerankerStatsTests(unittest.TestCase):
    def stats(self, available):
        with patch.object(server, "db", lambda: StatsConn()), \
             patch.object(server, "rerank_available", lambda: available), \
             patch("urllib.request.urlopen", side_effect=TimeoutError("probe down")):
            return server.ltm_stats()

    def test_unavailable_reranker_is_reported_exactly(self):
        out = self.stats(False)
        self.assertEqual(
            out["reranker"],
            "unavailable (set LTM_RERANK_PYTHON / LTM_RERANK_SCRIPT)",
        )
        self.assertTrue(out["read_only"])
        self.assertEqual(out["embedding_coverage"], "n/a")
        self.assertNotIn("probe down", json.dumps(out))

    def test_available_reranker_is_reported_exactly(self):
        out = self.stats(True)
        self.assertEqual(out["reranker"], "available")
        self.assertNotIn("unavailable", out["reranker"])
        self.assertTrue(out["read_only"])


if __name__ == "__main__":
    unittest.main()
