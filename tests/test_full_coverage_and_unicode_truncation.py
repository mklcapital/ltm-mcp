"""Full embedding coverage stays a percentage, and truncation keeps whole characters.

No Postgres, Ollama, or rerank model. The HTTP server is never started.
"""

import json
import unittest
from unittest.mock import patch

import server


class ScriptedConn:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def run(self, sql, **params):
        self.calls.append((sql, params))
        for prefix, rows in self.script:
            if sql.startswith(prefix):
                return rows
        raise AssertionError(sql)


def stats(counts):
    conn = ScriptedConn([
        ("SELECT count(*) FROM documents", [(counts[0],)]),
        ("SELECT count(*) FROM doc_chunks", [(counts[1],)]),
        ("SELECT count(*) FROM emb_mxbai", [(counts[2],)]),
        ("SELECT COALESCE", []),
        ("SELECT pg_size_pretty", [("1 MB", "2 MB", "3 MB", "9 MB")]),
    ])

    def urlopen(_url, timeout=0):
        raise TimeoutError("SECRET-PROBE-MESSAGE")

    with patch.multiple(
        server,
        db=lambda: conn,
        hnsw_ready=lambda _con: False,
    ), patch.object(server.urllib.request, "urlopen", urlopen):
        out = server.ltm_stats()
    return out, conn


class FullCoverageTests(unittest.TestCase):
    def test_exact_coverage_is_two_decimals_and_a_sixth_rounds_half_up(self):
        # 4/4 must not collapse to "100%" or "n/a". 1/6 is 16.666... and must
        # stay 16.67, not 16.66 or 17.
        out, full = stats((4, 4, 4))
        self.assertEqual(out["documents"], 4)
        self.assertEqual(out["chunks"], 4)
        self.assertEqual(out["mxbai_embeddings"], 4)
        self.assertEqual(out["embedding_coverage"], "100.00%")
        self.assertNotIn(out["embedding_coverage"], ("n/a", "100%", "100.0%"))

        out, sixth = stats((1, 6, 1))
        self.assertEqual(out["chunks"], 6)
        self.assertEqual(out["mxbai_embeddings"], 1)
        self.assertEqual(out["embedding_coverage"], "16.67%")
        self.assertNotIn(out["embedding_coverage"], ("16.66%", "16.7%", "17%", "n/a"))
        rendered = json.dumps(out)
        self.assertNotIn("SECRET-PROBE-MESSAGE", rendered)
        self.assertEqual(out["ollama"], "unreachable (TimeoutError)")

        for conn in (full, sixth):
            count_sqls = [sql for sql, _params in conn.calls if sql.startswith("SELECT count")]
            self.assertEqual(count_sqls, [
                "SELECT count(*) FROM documents",
                "SELECT count(*) FROM doc_chunks",
                "SELECT count(*) FROM emb_mxbai",
            ])
            for sql in count_sqls:
                self.assertNotIn("/", sql)
                self.assertNotIn("16.67", sql)
                self.assertNotIn("100.00", sql)


def _doc(text):
    return (
        22,
        "files",
        "/vault",
        "Taxes/a.pdf",
        "application/pdf",
        "lease",
        "Lease",
        "2024-05-06",
        4096,
        3,
        99999,
        "text",
        0,
        "2024-05-07 01:02:03",
        text,
    )


class UnicodeTruncationTests(unittest.TestCase):
    def test_max_chars_drops_a_suffix_after_a_whole_emoji(self):
        # The cap is in characters. Slicing UTF-8 bytes would split U+1F511
        # and could keep the suffix that follows it.
        text = ("A" * 199) + "🔑" + "SUFFIX-MUST-DROP"
        conn = ScriptedConn([("SELECT", [_doc(text)])])
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document("22", max_chars=200)

        self.assertTrue(out["found"])
        self.assertEqual(out["text"], ("A" * 199) + "🔑")
        self.assertEqual(len(out["text"]), 200)
        self.assertEqual(out["text"][-1], "🔑")
        self.assertTrue(out["truncated"])
        self.assertEqual(out["char_count"], 99999)
        self.assertEqual(out["path"], "/vault/Taxes/a.pdf")
        dumped = json.dumps(out, ensure_ascii=False)
        self.assertNotIn("SUFFIX-MUST-DROP", dumped)
        self.assertIn("🔑", dumped)

        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual(params["v"], 22)
        self.assertIsInstance(params["v"], int)
        self.assertNotIn("SUFFIX", sql)
        self.assertNotIn("🔑", sql)


if __name__ == "__main__":
    unittest.main()
