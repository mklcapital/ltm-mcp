"""Search snippets collapse whitespace, and a padded k still limits the page.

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


def _search(conn, **kwargs):
    with patch.multiple(
        server,
        db=lambda: conn,
        embed_query=lambda _text: "[0.100000]",
        hnsw_ready=lambda _con: False,
        rerank_available=lambda: False,
    ):
        return server.ltm_search("taxes", rerank=False, **kwargs)


class SnippetCollapseTests(unittest.TestCase):
    def test_whitespace_collapses_and_the_tail_is_dropped(self):
        # Newlines must not survive into the snippet, and the cap is the
        # snippet limit rather than the whole chunk. The tail stays in the
        # database row and must not be returned to the caller.
        chunk = "  LEAD\n\n" + ("B" * 400) + "\tTAIL-SECRET"
        row = (
            7, 22, "lease", "Alpha", "files", "/vault", "Taxes/a.pdf",
            "2024-05-06", "text", 0.9, chunk,
        )
        conn = ScriptedConn([row])
        out = _search(conn, k=1)

        self.assertEqual(len(out["results"]), 1)
        hit = out["results"][0]
        expected = "LEAD " + ("B" * (server.SNIPPET_CHARS - len("LEAD ")))
        self.assertEqual(server.SNIPPET_CHARS, 350)
        self.assertEqual(hit["snippet"], expected)
        self.assertEqual(len(hit["snippet"]), 350)
        self.assertNotIn("\n", hit["snippet"])
        self.assertNotIn("\t", hit["snippet"])
        self.assertNotIn("TAIL-SECRET", hit["snippet"])
        self.assertEqual(hit["path"], "/vault/Taxes/a.pdf")
        self.assertEqual(hit["cosine"], 0.9)
        self.assertFalse(out["reranked"])
        self.assertNotIn("note", out)
        self.assertEqual(
            out["confidence"],
            "high (cosine only — enable rerank for a calibrated verdict)",
        )
        dumped = json.dumps(out)
        self.assertNotIn("TAIL-SECRET", dumped)
        self.assertNotIn("None", dumped)
        self.assertNotIn("\n", hit["snippet"])

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertIn("left(c.text, " + str(server.RERANK_TEXT_CHARS) + ")", sql)
        self.assertNotIn("TAIL-SECRET", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual(params["k"], 1)
        self.assertEqual(params["e"], "[0.100000]")
        self.assertNotIn("[0.100000]", sql)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])


class SpacedKTests(unittest.TestCase):
    def test_padded_k_returns_the_prefix_not_the_default_page(self):
        # int() accepts surrounding spaces. Rejecting them and falling back
        # to the default of 8 would return the third hit.
        rows = [
            (1, 21, "lease", "Alpha", "files", "/vault", "Taxes/a.pdf",
             "2024-05-06", "text", 0.91, "ALPHA-SNIPPET"),
            (2, 22, "lease", "Beta", "files", "/vault", "Taxes/b.pdf",
             "2024-05-07", "text", 0.5, "BETA-SNIPPET"),
            (3, 23, "lease", "Gamma", "files", "/vault", "Taxes/c.pdf",
             "2024-05-08", "text", 0.1, "GAMMA-SHOULD-NOT-LEAK"),
        ]
        conn = ScriptedConn(rows)
        out = _search(conn, k="  2  ")

        got = [hit["snippet"] for hit in out["results"]]
        self.assertEqual(got, ["ALPHA-SNIPPET", "BETA-SNIPPET"])
        self.assertEqual(len(out["results"]), 2)
        self.assertNotIn("GAMMA-SHOULD-NOT-LEAK", json.dumps(out))
        self.assertEqual(out["results"][0]["path"], "/vault/Taxes/a.pdf")
        self.assertEqual(out["results"][1]["path"], "/vault/Taxes/b.pdf")
        self.assertFalse(out["reranked"])
        self.assertNotIn("note", out)
        self.assertEqual(
            out["confidence"],
            "high (cosine only — enable rerank for a calibrated verdict)",
        )

        selects = [(sql, params) for sql, params in conn.calls if sql.startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertIn("LIMIT :k", sql)
        self.assertNotIn("LIMIT 8", sql)
        self.assertNotIn("LIMIT 3", sql)
        self.assertNotIn(" OR ", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual(params["k"], 2)
        self.assertIs(type(params["k"]), int)
        self.assertNotEqual(params["k"], 8)
        self.assertNotEqual(params["k"], 50)
        self.assertEqual(params["e"], "[0.100000]")
        self.assertNotIn("[0.100000]", sql)
        self.assertNotIn("GAMMA-SHOULD-NOT-LEAK", sql)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])


if __name__ == "__main__":
    unittest.main()
