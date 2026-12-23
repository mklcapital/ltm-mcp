"""Search must embed the caller's query and fail closed when embedding fails.

A swallowed embed error could search with an empty or stale vector and return
unrelated documents as if they matched. The query text must reach the embedder
unchanged, and a failed embed must not run the vector search.

No Postgres or Ollama.
"""

import unittest
from unittest.mock import patch
from urllib.error import URLError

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
        None, "pdftotext", 0.91, "EMBED-SNIPPET",
    )


class EmbedFailureTests(unittest.TestCase):
    def test_embed_failure_does_not_search_or_return_hits(self):
        def responder(sql, params):
            if "indisvalid" in sql:
                return []
            if "FROM emb_mxbai" in sql:
                return [search_row()]
            return []

        conn = ScriptedConn(responder)

        def boom(text):
            raise URLError("embed down")

        with patch.object(server, "db", lambda: conn), \
             patch.object(server, "embed_query", boom), \
             patch.object(server, "rerank_available", lambda: False):
            with self.assertRaises(URLError):
                server.ltm_search("QUERY-SHOULD-NOT-SEARCH", k=1, rerank=False)

        search_calls = [c for c in conn.calls if "FROM emb_mxbai" in c[0]]
        self.assertEqual(search_calls, [])
        joined = " ".join(sql for sql, _params in conn.calls)
        self.assertNotIn("QUERY-SHOULD-NOT-SEARCH", joined)
        self.assertNotIn("EMBED-SNIPPET", joined)


class QueryBindingTests(unittest.TestCase):
    def test_search_embeds_the_exact_query_and_keeps_it_out_of_sql(self):
        query = "QUERY-EXACT-SHOULD-EMBED"
        seen = []

        def embed(text):
            seen.append(text)
            return "[0.2]"

        def responder(sql, params):
            if "indisvalid" in sql:
                return []
            if "FROM emb_mxbai" in sql:
                return [search_row()]
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn), \
             patch.object(server, "embed_query", embed), \
             patch.object(server, "rerank_available", lambda: False):
            out = server.ltm_search(query, k=1, rerank=False)

        self.assertEqual(seen, [query])
        self.assertEqual(out["query"], query)
        self.assertEqual(out["results"][0]["snippet"], "EMBED-SNIPPET")
        search_calls = [c for c in conn.calls if "FROM emb_mxbai" in c[0]]
        self.assertEqual(len(search_calls), 1)
        sql, params = search_calls[0]
        self.assertEqual(params["e"], "[0.2]")
        self.assertEqual(params["k"], 1)
        self.assertIsInstance(params["k"], int)
        self.assertNotIsInstance(params["k"], bool)
        self.assertNotIn(query, sql)
        self.assertNotIn("EMBED-SNIPPET", sql)
        self.assertNotIn(" OR ", sql)
