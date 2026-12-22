"""Search ranks by cosine distance, and stats name the embed model.

A flipped ORDER BY would return the worst matches first. The query text must
stay out of the SQL. Stats must report the configured embed model so an
operator can see which vectors the corpus is using.

No Postgres or Ollama.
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


def search_row():
    return (
        11, 22, "lease", "Lease", "disk", "/vault", "Taxes/a.pdf",
        None, "pdftotext", 0.91, "ORDER-SNIPPET",
    )


class SearchOrderTests(unittest.TestCase):
    def test_search_orders_by_cosine_distance_and_hides_the_query(self):
        query = "QUERY-SHOULD-NOT-BE-IN-SQL"

        def responder(sql, params):
            if "indisvalid" in sql:
                return []
            if "FROM emb_mxbai" in sql:
                return [search_row()]
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn), \
             patch.object(server, "embed_query", lambda text: "[0.1]"), \
             patch.object(server, "rerank_available", lambda: False):
            out = server.ltm_search(query, k=1, rerank=False)

        self.assertEqual(len(out["results"]), 1)
        self.assertEqual(out["results"][0]["snippet"], "ORDER-SNIPPET")
        self.assertEqual(out["query"], query)
        search_calls = [c for c in conn.calls if "FROM emb_mxbai" in c[0]]
        self.assertEqual(len(search_calls), 1)
        sql, params = search_calls[0]
        self.assertIn("ORDER BY e.embedding <=> CAST(:e AS vector)", sql)
        self.assertNotIn("ORDER BY e.embedding <=> CAST(:e AS vector) DESC", sql)
        self.assertIn("LIMIT :k", sql)
        self.assertEqual(params["k"], 1)
        self.assertIsInstance(params["k"], int)
        self.assertNotIsInstance(params["k"], bool)
        self.assertEqual(params["e"], "[0.1]")
        self.assertNotIn(query, sql)
        self.assertNotIn("ORDER-SNIPPET", sql)
        self.assertNotIn(" OR ", sql)


class EmbedModelStatsTests(unittest.TestCase):
    def test_stats_report_the_configured_embed_model(self):
        def responder(sql, params):
            if "indisvalid" in sql:
                return []
            if sql.startswith("SELECT count(*) FROM documents"):
                return [(3,)]
            if sql.startswith("SELECT count(*) FROM doc_chunks"):
                return [(4,)]
            if sql.startswith("SELECT count(*) FROM emb_mxbai"):
                return [(4,)]
            if "COALESCE(NULLIF(doc_type" in sql:
                return [("lease", 3)]
            if "pg_size_pretty" in sql:
                return [("1 MB", "2 MB", "3 MB", "4 MB")]
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn), \
             patch.object(server, "rerank_available", lambda: False), \
             patch("urllib.request.urlopen", side_effect=TimeoutError("probe down")):
            out = server.ltm_stats()

        self.assertEqual(out["embed_model"], server.EMBED_MODEL)
        self.assertEqual(out["embed_model"], "mxbai-embed-large")
        self.assertTrue(out["read_only"])
        self.assertEqual(out["documents"], 3)
        self.assertNotIn("probe down", str(out))


if __name__ == "__main__":
    unittest.main()
