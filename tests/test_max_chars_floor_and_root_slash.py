"""A max_chars just under the floor still returns 200, and a root of `/` is not normalized.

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


def _doc(root, relpath, text):
    return (
        22,
        "files",
        root,
        relpath,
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


class MaxCharsFloorTests(unittest.TestCase):
    def test_float_just_below_the_floor_still_returns_two_hundred(self):
        # int(199.9) is 199, under the 200 floor. The cap must not stay at
        # 199, and it must not round up to 200.9 and keep the suffix.
        text = ("A" * 200) + "SUFFIX-MUST-DROP"
        conn = ScriptedConn([_doc("/vault", "Taxes/a.pdf", text)])
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document("22", max_chars=199.9)

        self.assertTrue(out["found"])
        self.assertEqual(out["doc_id"], 22)
        self.assertEqual(out["text"], "A" * 200)
        self.assertEqual(len(out["text"]), 200)
        self.assertTrue(out["truncated"])
        self.assertEqual(out["char_count"], 99999)
        self.assertEqual(out["path"], "/vault/Taxes/a.pdf")
        dumped = json.dumps(out)
        self.assertNotIn("SUFFIX-MUST-DROP", dumped)
        self.assertNotIn("199.9", dumped)

        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual(params["v"], 22)
        self.assertIsInstance(params["v"], int)
        self.assertNotIn("SUFFIX", sql)
        self.assertNotIn("199", sql)


class RootSlashTests(unittest.TestCase):
    def test_root_slash_is_not_collapsed(self):
        # root `/` plus relpath joins with another slash. Collapsing `//`
        # would point at a different document than the one that was stored.
        conn = ScriptedConn([_doc("/", "a.pdf", "DOC-SLASH-TEXT")])
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document("22")

        self.assertTrue(out["found"])
        self.assertEqual(out["path"], "//a.pdf")
        self.assertNotEqual(out["path"], "/a.pdf")
        self.assertEqual(out["text"], "DOC-SLASH-TEXT")
        self.assertFalse(out["truncated"])
        self.assertNotIn("ambiguous", out)
        dumped = json.dumps(out)
        self.assertNotIn("None", dumped)

        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("relpath =", sql)
        self.assertEqual(params["v"], 22)
        self.assertIsInstance(params["v"], int)
        self.assertNotIn("//", sql)
        self.assertNotIn("a.pdf", sql)


if __name__ == "__main__":
    unittest.main()
