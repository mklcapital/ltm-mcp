"""Empty document dates stay null, and a bad rerank order degrades.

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
            key = params.get("v")
            if isinstance(self.rows, dict):
                return [self.rows[key]]
            return self.rows
        return []


def _doc(doc_id, doc_date, ingested, text):
    return (
        doc_id,
        "files",
        "/vault",
        "Taxes/a.pdf",
        "application/pdf",
        "tax return",
        "Return",
        doc_date,
        4096,
        3,
        99999,
        "pdftotext",
        0,
        ingested,
        text,
    )


class EmptyDateTests(unittest.TestCase):
    def test_empty_string_dates_are_null_and_a_space_is_kept(self):
        # "" is falsy, so it must not be stored as the empty string or the
        # word None. A single space is present and must survive.
        conn = ScriptedConn({
            22: _doc(22, "", "", "DOC-22-TEXT"),
            23: _doc(23, " ", " ", "DOC-23-TEXT"),
        })

        with patch.multiple(server, db=lambda: conn):
            blank = server.ltm_get_document("22")
            spaced = server.ltm_get_document("23")

        self.assertTrue(blank["found"])
        self.assertEqual(blank["doc_id"], 22)
        self.assertIsNone(blank["doc_date"])
        self.assertIsNone(blank["ingested_at"])
        self.assertEqual(blank["text"], "DOC-22-TEXT")
        self.assertEqual(blank["char_count"], 99999)
        self.assertEqual(blank["path"], "/vault/Taxes/a.pdf")
        self.assertNotIn("ambiguous", blank)
        dumped = json.dumps(blank)
        self.assertNotIn("None", dumped)
        self.assertNotEqual(blank["doc_date"], "")
        self.assertNotIn("DOC-23-TEXT", dumped)

        self.assertTrue(spaced["found"])
        self.assertEqual(spaced["doc_id"], 23)
        self.assertEqual(spaced["doc_date"], " ")
        self.assertEqual(spaced["ingested_at"], " ")
        self.assertEqual(spaced["text"], "DOC-23-TEXT")
        self.assertNotIn("DOC-22-TEXT", json.dumps(spaced))

        id_queries = [c for c in conn.calls if "WHERE id = :v" in c[0]]
        self.assertEqual(len(id_queries), 2)
        self.assertEqual(id_queries[0][1]["v"], 22)
        self.assertEqual(id_queries[1][1]["v"], 23)
        self.assertIsInstance(id_queries[0][1]["v"], int)
        self.assertIsInstance(id_queries[1][1]["v"], int)
        for sql, _params in conn.calls:
            self.assertNotIn("ILIKE", sql)
            self.assertNotIn("DOC-22-TEXT", sql)
            self.assertNotIn("DOC-23-TEXT", sql)


class RerankTypeErrorTests(unittest.TestCase):
    def test_string_order_falls_back_without_the_message(self):
        # order "0" is not a list of indexes. The search must keep cosine
        # order and must not put the TypeError text in the tool result.
        rows = [
            (
                1, 22, "lease", "Alpha", "files", "/vault", "Taxes/alpha.pdf",
                "2024-05-06", "text", 0.99, "ALPHA-SNIPPET",
            ),
            (
                2, 23, "lease", "Beta", "files", "/vault", "Taxes/beta.pdf",
                "2024-05-06", "text", 0.2, "BETA-SNIPPET",
            ),
        ]
        conn = ScriptedConn(rows)
        seen = {}

        def fake_rerank(query, texts, top_k):
            seen["query"] = query
            seen["texts"] = list(texts)
            seen["top_k"] = top_k
            return "0", [9.0]

        with patch.multiple(
            server,
            db=lambda: conn,
            embed_query=lambda _text: "[1.0); DROP TABLE emb_mxbai;--",
            hnsw_ready=lambda _con: False,
            rerank_available=lambda: True,
            run_rerank=fake_rerank,
        ):
            out = server.ltm_search("taxes", k=2, rerank=True)

        self.assertFalse(out["reranked"])
        self.assertEqual(
            out["note"],
            "rerank failed (TypeError) — cosine order only",
        )
        self.assertEqual(
            out["confidence"],
            "high (cosine only — enable rerank for a calibrated verdict)",
        )
        self.assertEqual(out["hnsw_index"], "not built yet (seq scan, slower)")
        self.assertEqual(
            [hit["snippet"] for hit in out["results"]],
            ["ALPHA-SNIPPET", "BETA-SNIPPET"],
        )
        self.assertEqual([hit["cosine"] for hit in out["results"]], [0.99, 0.2])
        for hit in out["results"]:
            self.assertNotIn("rerank_score", hit)
        dumped = json.dumps(out)
        self.assertNotIn("list indices", dumped)
        self.assertNotIn("9.0", dumped)
        self.assertNotIn("DROP TABLE", dumped)
        self.assertNotIn("[1.0)", dumped)

        self.assertEqual(seen["query"], "taxes")
        self.assertEqual(seen["top_k"], 2)
        self.assertEqual(seen["texts"], ["ALPHA-SNIPPET", "BETA-SNIPPET"])

        selects = [c for c in conn.calls if c[0].startswith("SELECT")]
        self.assertEqual(len(selects), 1)
        sql, params = selects[0]
        self.assertEqual(params["k"], server.RERANK_CANDIDATES)
        self.assertEqual(params["k"], 50)
        self.assertEqual(params["e"], "[1.0); DROP TABLE emb_mxbai;--")
        self.assertNotIn("DROP", sql)
        self.assertEqual([s for s, _p in conn.calls if s.startswith("SET")], [])


if __name__ == "__main__":
    unittest.main()
