"""A public host with userinfo stays one allowlist entry, and null counts stay null.

No Postgres, Ollama, or rerank model. The HTTP server is never bound.
"""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import server


def _doc():
    return (
        22,
        "files",
        "/vault",
        "Taxes/a.pdf",
        "application/pdf",
        "lease",
        "Lease",
        "2024-05-06",
        None,
        None,
        99999,
        "text",
        0,
        "2024-05-07 01:02:03",
        "DOC-NULL-COUNTS",
    )


class RecordingConn:
    def __init__(self):
        self.calls = []

    def run(self, sql, **params):
        self.calls.append((sql, params))
        return [_doc()]


class UserinfoHostTests(unittest.TestCase):
    def test_userinfo_is_one_host_and_one_https_origin(self):
        # run_http prefixes the raw LTM_PUBLIC_HOST. It does not parse userinfo
        # out into a second host or a password-free origin.
        token_dir = tempfile.TemporaryDirectory()
        self.addCleanup(token_dir.cleanup)
        token_path = os.path.join(token_dir.name, "token")
        self.addCleanup(setattr, server, "TOKEN_FILE", server.TOKEN_FILE)
        server.TOKEN_FILE = token_path

        previous = os.environ.get("LTM_PUBLIC_HOST")
        os.environ["LTM_PUBLIC_HOST"] = "user:pass@ltm.example.com"

        def restore_host():
            if previous is None:
                os.environ.pop("LTM_PUBLIC_HOST", None)
            else:
                os.environ["LTM_PUBLIC_HOST"] = previous

        self.addCleanup(restore_host)

        captured = {}

        def fake_run(_app, **kwargs):
            captured["kwargs"] = kwargs

        with patch("uvicorn.run", fake_run):
            server.run_http()

        host = "user:pass@ltm.example.com"
        port = server.HTTP_PORT
        sec = server.mcp.settings.transport_security
        self.assertEqual(
            list(sec.allowed_hosts),
            [
                "127.0.0.1",
                f"127.0.0.1:{port}",
                "localhost",
                f"localhost:{port}",
                host,
            ],
        )
        self.assertEqual(list(sec.allowed_origins), ["https://" + host])
        self.assertNotIn("ltm.example.com", sec.allowed_hosts)
        self.assertNotIn("https://ltm.example.com", sec.allowed_origins)
        self.assertNotIn("user", sec.allowed_hosts)
        self.assertEqual(captured["kwargs"]["host"], "127.0.0.1")
        self.assertEqual(captured["kwargs"]["port"], port)
        self.assertIs(captured["kwargs"]["access_log"], False)
        with open(token_path, encoding="utf-8") as fh:
            token = fh.read().strip()
        self.assertTrue(token)
        self.assertNotIn(token, json.dumps(captured["kwargs"]))


class NullCountTests(unittest.TestCase):
    def test_null_bytes_and_chunk_count_stay_null(self):
        # Dates are stringified. bytes and chunk_count are not, so SQL NULL
        # must stay JSON null rather than the string "None".
        conn = RecordingConn()
        with patch.object(server, "db", lambda: conn):
            out = server.ltm_get_document("22")

        self.assertTrue(out["found"])
        self.assertIsNone(out["bytes"])
        self.assertIsNone(out["chunk_count"])
        self.assertEqual(out["char_count"], 99999)
        self.assertEqual(out["text"], "DOC-NULL-COUNTS")
        self.assertEqual(out["path"], "/vault/Taxes/a.pdf")
        self.assertIs(out["ocr"], False)
        self.assertNotIn("None", json.dumps(out))

        self.assertEqual(len(conn.calls), 1)
        sql, params = conn.calls[0]
        self.assertIn("WHERE id = :v", sql)
        self.assertNotIn("ILIKE", sql)
        self.assertEqual(params["v"], 22)
        self.assertIsInstance(params["v"], int)
        self.assertNotIn("DOC-NULL-COUNTS", sql)


if __name__ == "__main__":
    unittest.main()
