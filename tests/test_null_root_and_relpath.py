"""Null root and relpath must not stringify as None in search or document paths.

A missing path component is an empty string, so both missing becomes `/`.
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


def document_row(doc_id, text, root, relpath):
    return (
        doc_id,
        None,
        root,
        relpath,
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


class NullPathTests(unittest.TestCase):
    def test_search_hit_with_null_root_and_relpath_is_slash(self):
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
                        None,
                        None,
                        None,
                        "pdftotext",
                        0.91,
                        "NULL-PATH-SNIPPET",
                    )
                ]
            raise AssertionError("unexpected SQL: %s" % sql)

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn), patch.object(
            server, "embed_query", lambda q: "[0.200000]"
        ), patch.object(server, "rerank_available", lambda: False):
            out = server.ltm_search("QUERY-NULL-PATH", k=1, rerank=False)

        self.assertEqual(len(out["results"]), 1)
        hit = out["results"][0]
        self.assertEqual(hit["path"], "/")
        self.assertEqual(hit["snippet"], "NULL-PATH-SNIPPET")
        self.assertEqual(hit["doc_id"], 22)
        dumped = json.dumps(out)
        self.assertNotIn("None", dumped)
        self.assertNotIn("None/None", dumped)
        search = [call for call in conn.calls if "FROM emb_mxbai" in call[0]]
        self.assertEqual(len(search), 1)
        sql, params = search[0]
        self.assertEqual(params["k"], 1)
        self.assertIsInstance(params["k"], int)
        self.assertNotIsInstance(params["k"], bool)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("QUERY-NULL-PATH", sql)

    def test_document_with_null_root_and_relpath_is_slash(self):
        def responder(sql, params):
            if "WHERE id = :v" in sql:
                self.assertEqual(params["v"], 22)
                self.assertIsInstance(params["v"], int)
                self.assertNotIsInstance(params["v"], bool)
                return [document_row(22, "DOC-NULL-PATH-TEXT", None, None)]
            if "ILIKE" in sql:
                raise AssertionError("integer id must not fall through to fragment search")
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document(22)

        self.assertTrue(out["found"])
        self.assertEqual(out["path"], "/")
        self.assertEqual(out["text"], "DOC-NULL-PATH-TEXT")
        dumped = json.dumps(out)
        self.assertNotIn("None", dumped)
        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertEqual(params["v"], 22)
        self.assertNotIn("ILIKE", sql)
        self.assertNotIn("22", sql)

    def test_document_with_null_relpath_keeps_root(self):
        def responder(sql, params):
            if "WHERE id = :v" in sql:
                return [document_row(22, "DOC-NULL-RELPATH-TEXT", "/vault", None)]
            if "ILIKE" in sql:
                raise AssertionError("integer id must not fall through to fragment search")
            return []

        conn = ScriptedConn(responder)
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document(22)

        self.assertTrue(out["found"])
        self.assertEqual(out["path"], "/vault/")
        self.assertEqual(out["text"], "DOC-NULL-RELPATH-TEXT")
        dumped = json.dumps(out)
        self.assertNotIn("None", dumped)
        self.assertEqual(len(conn.calls), 1)
        self.assertIn("WHERE id = :v", conn.calls[0][0])
        self.assertNotIn("ILIKE", conn.calls[0][0])


if __name__ == "__main__":
    unittest.main()
