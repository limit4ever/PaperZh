"""Offline regressions. No remote account or credits required."""

import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib import request, error
from types import SimpleNamespace

import pymupdf as fitz

import app
import layout
import service


def noop(*args):
    pass


def fake_pdf():
    d = fitz.open()
    p = d.new_page()
    p.insert_text((32, 53), "1. Introduction", fontsize=14, fontname="hebo")
    p.insert_text(
        (32, 87), "We developed a new image restoration network.", fontsize=10
    )
    p.insert_text((313, 87), "The second column contains the results.", fontsize=10)
    p.insert_text((32, 124), "f(x) = a + b", fontsize=10)
    p.insert_text((275, 124), "(1)", fontsize=10)
    p.insert_text((32, 160), "Accuracy", fontsize=10)
    p.insert_text((190, 160), "97.30%", fontsize=10)
    p.insert_text((32, 198), "References", fontname="hebo", fontsize=12)
    p.insert_text((32, 220), "Zhang W. et al. Example publication 2023.", fontsize=10)
    d.new_page().insert_text((32, 50), "Li A. et al. Other work 2024.", fontsize=10)
    return d.tobytes()


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = patch.object(service, "ROOT", Path(self.tmp.name))
        p.start()
        self.addCleanup(p.stop)

    def test_layout(self):
        d = fitz.open(stream=fake_pdf(), filetype="pdf")
        parts, notes = layout.extract(d)
        self.assertFalse(parts[1])
        tr = {part.text: "网络性能" for g in parts for part in g}
        self.assertIn("We developed a new image restoration network.", tr)
        self.assertIn("The second column contains the results.", tr)
        self.assertNotIn("97.30%", tr)
        self.assertFalse(any("f(x)" in k or "publication" in k for k in tr))
        data, skipped, count = layout.render(d, parts, tr, notes, noop, noop)
        out = fitz.open(stream=data, filetype="pdf")
        self.assertEqual(len(out), 2)
        text = out[0].get_text()
        self.assertIn("网络性能", text)
        self.assertNotIn("developed", text)
        self.assertIn("f(x) = a + b", text)
        self.assertIn("97.30%", text)
        self.assertIn("publication", text)
        self.assertEqual(out[1].get_text(), d[1].get_text())

    def test_range(self):
        self.assertEqual(app.page_filter("1-2， 4", 5), {0, 1, 3})
        self.assertEqual(app.page_filter("", 2), {0, 1})
        for value in ["-1", "1-8", "2-1", "0", "cat", "1,,2"]:
            with self.assertRaises(layout.Problem):
                app.page_filter(value, 5)

    def test_no_text(self):
        doc = fitz.open()
        doc.new_page()
        with self.assertRaisesRegex(layout.Problem, "OCR"):
            app.Desk().inspect(doc.tobytes())
        with self.assertRaises(layout.Problem):
            app.Desk().inspect(b"%PDF-x")

    def test_key_and_remote(self):
        sample = {
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"0":"中文"}'}}
            ],
            "usage": {"total_tokens": 31},
        }
        with patch.object(request, "build_opener") as b:
            op = b.return_value
            op.open.return_value = io.BytesIO(json.dumps(sample).encode())
            stats = []
            result = service.call_api(
                "private",
                service.MODELS[0],
                "",
                {"0": "Chinese"},
                noop,
                noop,
                stats.append,
            )
            self.assertEqual(result, {"0": "中文"})
            self.assertEqual(stats, [31])
            req = op.open.call_args.args[0]
            self.assertEqual(req.full_url, "https://api.deepseek.com/chat/completions")
            self.assertNotIn(b"private", req.data)
            self.assertEqual(
                json.loads(req.data)["response_format"], {"type": "json_object"}
            )
            op.open.side_effect = error.HTTPError(req.full_url, 401, "denied", {}, None)
            with self.assertRaisesRegex(layout.Problem, "401"):
                service.call_api(
                    "private", service.MODELS[0], "", {"0": "abc"}, noop, noop, noop
                )

    def test_retry(self):
        calls = []

        def partial(k, m, g, items, *rest):
            calls.append(items)
            return {"0": "中文译文"}

        groups = [[SimpleNamespace(text="Hello"), SimpleNamespace(text="World")]]
        out = service.translate(
            groups,
            "hash",
            "model",
            "",
            "private",
            False,
            noop,
            noop,
            noop,
            noop,
            partial,
        )
        self.assertEqual(len(out), 2)
        self.assertEqual(calls[1], {"0": "World"})
        with self.assertRaises(layout.Problem):
            service.translate(
                groups,
                "hash",
                "model",
                "",
                "private",
                False,
                noop,
                noop,
                noop,
                noop,
                lambda *a: {},
            )
        with self.assertRaises(app.Cancelled):
            service.translate(
                groups,
                "hash",
                "model",
                "",
                "private",
                False,
                lambda: (_ for _ in ()).throw(app.Cancelled()),
                noop,
                noop,
                noop,
                partial,
            )

    @unittest.skipUnless(os.name == "nt", "Windows DPAPI")
    def test_resume(self):
        key = "sk-offline-test"
        self.assertEqual(service.resolve_key(key, True), key)
        self.assertNotIn(key.encode(), service.key_path().read_bytes())
        self.assertEqual(service.resolve_key("", False), key)
        groups = [[SimpleNamespace(text="One long sentence about a new model.")]]
        calls = []

        def translate(k, m, g, ids, *args):
            calls.append(ids)
            return {"0": "关于新模型的一个长句子。"}

        for model in ["a", "a", "b"]:
            service.translate(
                groups, "doc", model, "", key, True, noop, noop, noop, noop, translate
            )
        self.assertEqual(len(calls), 2)
        for f in service.ROOT.glob("cache/*.bin"):
            self.assertNotIn(b"One long", f.read_bytes())
        app.Desk().action("clear", {})
        self.assertFalse(list(service.ROOT.glob("cache/*.bin")))

    def test_http(self):
        srv = app.make_server()
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        base = f"http://127.0.0.1:{srv.server_port}/"
        cli = request.build_opener(request.ProxyHandler({}))
        with self.assertRaises(error.HTTPError) as exc:
            cli.open(base + "api/status")
        self.assertEqual(exc.exception.code, 403)
        r = request.Request(
            base + "api/status",
            headers={"X-PaperZh": app.TOKEN, "Origin": "https://example.com"},
        )
        with self.assertRaises(error.HTTPError) as exc:
            cli.open(r)
        self.assertEqual(exc.exception.code, 403)
        payload = app.comparison(
            [[SimpleNamespace(text="<script>")]], {"<script>": "<script>"}, [], []
        )
        self.assertNotIn(b"<script>", payload)
        self.assertTrue(app.numbers_differ("PSNR 32.15", "PSNR 33.15"))


if __name__ == "__main__":
    unittest.main()
