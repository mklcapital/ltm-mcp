"""An exact path that contains `%` is not widened, and ocr follows Python truth.

No Postgres, Ollama, or rerank model. The HTTP server is never started.
"""

import json
import unittest
from unittest.mock import patch

import server


def _doc(text, ocr):
    return (
        22,
        "files",
        "/vault",
        "Taxes/100%.pdf",
        "application/pdf",
        "lease",
        "Lease",
        "2024-05-06",
        4096,
        3,
        99999,
        "text",
        ocr,
        "2024-05-07 01:02:03",
        text,
    )


class RecordingConn:
    def __init__(self, row):
        self.row = row
        self.calls = []

    def run(self, sql, **params):
        self.calls.append((sql, params))
        if "ILIKE" in sql:
            return []
        return [self.row]


class ExactPercentPathTests(unittest.TestCase):
    def test_percent_in_an_exact_path_does_not_run_the_fragment_query(self):
        # `%` is an ILIKE wildcard. A hit on the exact path must return that
        # document and must not issue the fragment query that would wrap it.
        key = "Taxes/100%.pdf"
        conn = RecordingConn(_doc("PERCENT-DOC-TEXT", 0))
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document(key)

        self.assertTrue(out["found"])
        self.assertFalse(out["truncated"])
        self.assertEqual(out["text"], "PERCENT-DOC-TEXT")
        self.assertEqual(out["path"], "/vault/Taxes/100%.pdf")
        self.assertEqual(out["doc_id"], 22)
        self.assertNotIn("ambiguous", out)
        dumped = json.dumps(out)
        self.assertIn("PERCENT-DOC-TEXT", dumped)
        self.assertNotIn("%" + key + "%", dumped)

        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE relpath = :v OR (root || '/' || relpath) = :v", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual(params["v"], key)
        self.assertNotEqual(params["v"], "%" + key + "%")
        self.assertNotIn("PERCENT-DOC-TEXT", sql)
        self.assertNotIn("%", sql)


class OcrFlagTests(unittest.TestCase):
    def fetch(self, ocr, text):
        conn = RecordingConn(_doc(text, ocr))
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document("22")
        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual(params["v"], 22)
        self.assertIsInstance(params["v"], int)
        return out

    def test_ocr_zero_is_false_and_two_is_true(self):
        # Postgres may return 0/1 or a larger smallint. `bool` keeps 0 false
        # and any other non-zero value true; an `== 1` check would drop 2.
        zero = self.fetch(0, "DOC-OCR-ZERO")
        self.assertTrue(zero["found"])
        self.assertIs(zero["ocr"], False)
        self.assertEqual(zero["text"], "DOC-OCR-ZERO")
        self.assertNotIn("None", json.dumps(zero))

        two = self.fetch(2, "DOC-OCR-TWO")
        self.assertTrue(two["found"])
        self.assertIs(two["ocr"], True)
        self.assertEqual(two["text"], "DOC-OCR-TWO")
        self.assertNotEqual(two["ocr"], False)


if __name__ == "__main__":
    unittest.main()
