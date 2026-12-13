"""Loopback-only web app. No user file names are used as filesystem paths."""

import hashlib
import html
import json
import os
import re
import secrets
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pymupdf as fitz
import layout
import service
from layout import Problem

HERE = Path(__file__).resolve().parent
MAX_BYTES = 100 * 1024 * 1024
BUSY = ("reading", "translating", "rendering")
TOKEN = secrets.token_urlsafe(32)


class Cancelled(Exception):
    pass


def page_filter(expr, n):
    if not expr.strip():
        return set(range(n))
    selected = set()
    for word in expr.replace("，", ",").replace("–", "-").split(","):
        m = re.fullmatch(r"\s*(\d+)(?:\s*-\s*(\d+))?\s*", word)
        if not m:
            raise Problem("页码格式有误，请用 1-5,8 这样的格式。")
        a, b = int(m[1]), int(m[2] or m[1])
        if not 1 <= a <= b <= n:
            raise Problem(f"请选择 1 至 {n} 页内的有效范围。")
        selected.update(range(a - 1, b))
    return selected


def numbers_differ(source, target):
    def values(s):
        return sorted(
            re.findall(
                r"(?<![\d.])\d+(?:\.\d+)?", re.sub(r"(?<=\d)[,，](?=\d{3}\b)", "", s)
            )
        )

    return values(source) != values(target)


def comparison(groups, tr, skips, notes):
    esc = html.escape
    miss = {id(p): reason for p, reason in skips}
    items = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width"><meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
    <title>纸译 · 中英对照</title><style>body{font:16px/1.85 Georgia,"Microsoft YaHei",serif;color:#20332c;margin:4% auto;max-width:1160px;padding:0 5%}
    article{display:grid;grid-template-columns:1fr 1fr;gap:30px;border-top:1px solid #ddd;overflow-wrap:anywhere}
    h2{color:#147460}small{color:#a65226}@media(max-width:700px){article{display:block}}@media print{article{break-inside:avoid}}</style><h1>纸译 · 原文与中文译文</h1>"""
    ]
    items.extend("<div>" + esc(n) + "</div>" for n in notes)
    for i, g in enumerate(groups, 1):
        if not g:
            continue
        items.append(f"<h2>第 {i} 页</h2>")
        for p in g:
            flag = (
                f"<small>PDF 保留原文（{miss[id(p)]}）</small><br>"
                if id(p) in miss
                else ""
            )
            if numbers_differ(p.text, tr[p.text]):
                flag += "<small>数字与原文存在差异，请核对</small><br>"
            items.append(
                "<article><p>"
                + esc(p.text)
                + "</p><p>"
                + flag
                + esc(tr[p.text])
                + "</p></article>"
            )
    return ("".join(items) + "</html>").encode()


class Desk:
    def __init__(self):
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.reset()

    def reset(self):
        self.info = {"phase": "idle", "percent": 0, "message": ""}
        self.raw = None
        self.groups = []
        self.output = {}
        self.notes = []
        self.digest = ""
        self.preview = None

    def require_idle(self):
        if self.info["phase"] in BUSY:
            raise Problem("已有任务在运行。")

    def update(self, **kw):
        with self.lock:
            self.info.update(kw)

    def stop(self):
        if self.cancel.is_set():
            raise Cancelled()

    def wait(self, seconds):
        if self.cancel.wait(seconds):
            raise Cancelled()

    def status(self):
        with self.lock:
            return dict(
                self.info,
                saved=service.key_path().is_file(),
                env=bool(os.environ.get("DEEPSEEK_API_KEY")),
                vault=os.name == "nt",
                ready=bool(self.groups),
            )

    def launch(self, phase, func, *args):
        self.cancel.clear()
        self.update(
            phase=phase,
            percent=1,
            message="正在读取论文" if phase == "reading" else "正在准备翻译",
            tokens=0,
        )

        def run():
            try:
                func(*args)
            except Cancelled:
                self.update(phase="cancelled", message="任务已取消。")
            except Problem as exc:
                self.update(phase="error", message=str(exc))
            except (OSError, MemoryError):
                self.update(
                    phase="error",
                    message="本地存储或内存不足，请检查权限、磁盘空间，或尝试较小文件。",
                )
            except Exception as exc:
                self.update(
                    phase="error",
                    message=f"处理失败（{type(exc).__name__}）。请尝试其他文件或重新导出 PDF。",
                )

        threading.Thread(target=run, daemon=True).start()

    def upload(self, raw):
        self.require_idle()
        if b"%PDF-" not in raw[:1024]:
            raise Problem("请选择有效的 PDF 文件。")
        self.reset()
        self.launch("reading", self.inspect, raw)

    def inspect(self, raw):
        try:
            doc = fitz.open(stream=raw, filetype="pdf")
        except Exception:
            raise Problem("文件已损坏或无法解析，请重新导出为 PDF。") from None
        with doc:
            if doc.needs_pass:
                raise Problem("PDF 有密码，请先在本地解除密码保护。")
            if not 1 <= len(doc) <= 300:
                raise Problem("请使用 1–300 页的 PDF，较长文档可拆分后上传。")
            if any(
                p.rect.is_empty or p.rect.width > 6000 or p.rect.height > 6000
                for p in doc
            ):
                raise Problem("页面尺寸异常，无法安全预览。")
            if any(
                p.first_annot
                and any(a.type[0] == fitz.PDF_ANNOT_REDACT for a in p.annots())
                for p in doc
            ):
                raise Problem(
                    "该文件含未应用的密文标记。请先在 PDF 编辑器中处理这些标记，避免误删或发送敏感内容。"
                )
            groups, notes = layout.extract(doc, self.stop)
            if not any(groups):
                raise Problem(
                    "未识别到可翻译的文字。请使用带文本层的外文 PDF，扫描件需先做 OCR。"
                )
            self.stop()
            page = doc[0]
            zoom = min(520 / page.rect.width, 725 / page.rect.height)
            preview = page.get_pixmap(
                matrix=fitz.Matrix(zoom, zoom), alpha=False, annots=False
            ).tobytes("png")
            title = (
                doc.metadata.get("title")
                or groups[next(i for i, x in enumerate(groups) if x)][0].text
            )[:160]
        with self.lock:
            self.raw = raw
            self.groups = groups
            self.preview = preview
            self.notes = notes
            self.digest = hashlib.sha256(raw).hexdigest()
            self.update(
                phase="ready",
                percent=0,
                message="论文解析完成",
                title=title,
                document=self.digest,
                pages=len(groups),
                counts=[sum(len(p.text) for p in g) for g in groups],
                segments=sum(len(g) for g in groups),
                warnings=notes,
            )

    def start(self, params):
        self.require_idle()
        if not self.groups or params.get("document") != self.digest:
            raise Problem("当前文件已改变，请重新选择。")
        model = params.get("model")
        if model not in service.MODELS:
            raise Problem("请从列表选择模型。")
        pages = page_filter(params.get("pages", ""), len(self.groups))
        groups = [g if i in pages else [] for i, g in enumerate(self.groups)]
        if not any(groups):
            raise Problem("该范围没有可翻译的片段。")
        terms = params.get("terms", "").strip()
        if len(terms) > 2000:
            raise Problem("术语表最多 2000 字符。")
        key = service.resolve_key(params.get("key", ""), params.get("remember") is True)
        self.output = {}
        self.update(warnings=self.notes, total=0, cached=0, done=0)
        self.launch(
            "translating",
            self.run_translation,
            groups,
            model,
            terms,
            key,
            params.get("cache") is True,
        )

    def run_translation(self, groups, model, terms, key, cache):
        notices = self.notes.copy()

        def progress(n, total, cached, depth):
            self.update(
                percent=3 + int(83 * n / total),
                message=("正在重试缺失片段" if depth else "正在翻译论文"),
                done=n,
                total=total,
                cached=cached,
            )

        def usage(n):
            self.update(tokens=self.info["tokens"] + n)

        tr = service.translate(
            groups,
            self.digest,
            model,
            terms,
            key,
            cache,
            self.stop,
            self.wait,
            progress,
            usage,
        )
        self.stop()
        self.update(phase="rendering", percent=87, message="正在排版并检查 PDF")
        with fitz.open(stream=self.raw, filetype="pdf") as doc:
            pdf, skipped, count = layout.render(
                doc,
                groups,
                tr,
                notices,
                self.stop,
                lambda i: self.update(percent=87 + int(12 * i / len(groups))),
            )
        self.stop()
        changed = sum(numbers_differ(p.text, tr[p.text]) for g in groups for p in g)
        if changed:
            notices.append(
                f"{changed} 个片段的数字形式或内容有变化，已在双语对照稿中标出，请核对。"
            )
        report = comparison(groups, tr, skipped, notices)
        with self.lock:
            self.output = {"pdf": pdf, "compare": report}
            self.update(
                phase="done",
                percent=100,
                message="翻译完成",
                placed=count,
                skipped=len(skipped),
                warnings=notices,
            )

    def action(self, op, args):
        with self.lock:
            if op == "start":
                self.start(args)
            elif op == "cancel":
                self.cancel.set()
            elif op == "forget":
                self.require_idle()
                service.key_path().unlink(missing_ok=True)
            elif op == "clear":
                self.require_idle()
                for f in (service.ROOT / "cache").glob("*.bin"):
                    if re.fullmatch("[a-f0-9]{64}\\.bin", f.name):
                        f.unlink(missing_ok=True)
            elif op == "reset":
                self.require_idle()
                self.reset()
            elif op == "quit":
                self.require_idle()
            else:
                raise Problem("未知操作。")
            return self.status()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def send(self, body, kind="application/json; charset=utf-8", status=200):
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; img-src 'self' blob: data:; connect-src 'self'; style-src 'unsafe-inline'; script-src 'nonce-"
            + TOKEN
            + "'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def handle_call(self, post):
        host = f"127.0.0.1:{self.server.server_port}"
        if (
            self.headers.get("Host") != host
            or self.headers.get("Origin", "http://" + host) != "http://" + host
        ):
            return self.send({}, status=403)
        if self.path == "/" and not post:
            self.server.activity = time.monotonic()
            return self.send(
                (HERE / "index.html")
                .read_bytes()
                .replace(b"__TOKEN__", TOKEN.encode()),
                "text/html; charset=utf-8",
            )
        if not secrets.compare_digest(
            self.headers.get("X-PaperZh", "").encode(), TOKEN.encode()
        ):
            return self.send({}, status=403)
        self.server.activity = time.monotonic()
        desk = self.server.desk
        try:
            op = self.path.removeprefix("/api/")
            if not post:
                if op == "status":
                    return self.send(desk.status())
                with desk.lock:
                    file = desk.preview if op == "preview" else desk.output.get(op)
                if file:
                    return self.send(
                        file,
                        {
                            "preview": "image/png",
                            "pdf": "application/pdf",
                            "compare": "application/octet-stream",
                        }[op],
                    )
                return self.send({}, status=404)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= (MAX_BYTES if op == "upload" else 20000):
                raise Problem("文件为空或超出大小限制。")
            body = self.rfile.read(length)
            if len(body) != length:
                raise Problem("上传不完整。")
            if op == "upload":
                with desk.lock:
                    desk.upload(body)
                    result = desk.status()
            else:
                args = json.loads(body)
                if not isinstance(args, dict):
                    raise Problem("参数格式错误。")
                result = desk.action(op, args)
            self.send(result)
            if op == "quit":
                threading.Thread(target=self.server.shutdown, daemon=True).start()
        except Problem as e:
            self.send({"error": str(e)}, status=400)
        except (ValueError, TypeError, AttributeError):
            self.send({"error": "参数不合法。"}, status=400)
        except OSError:
            self.send({"error": "读写本地设置失败，请检查用户目录权限。"}, status=500)

    def do_GET(self):
        self.handle_call(False)

    def do_POST(self):
        self.handle_call(True)


def make_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.activity = time.monotonic()
    server.desk = Desk()
    return server


def main():
    if "--self-test" in sys.argv:
        # No network request, user key, user document or external files.
        import ssl

        with make_server() as test:
            assert test.server_address[0] == "127.0.0.1"
            assert b"__TOKEN__" in (HERE / "index.html").read_bytes()
            ssl.create_default_context()
            if os.name == "nt":
                assert service.protect(service.protect(b"test"), True) == b"test"
            doc = fitz.open()
            doc.new_page().insert_text(
                (50, 100), "A new framework for image restoration."
            )
            test.desk.inspect(doc.tobytes())
            with fitz.open(stream=test.desk.raw, filetype="pdf") as sample:
                tr = {p.text: "图像复原的新框架。" for g in test.desk.groups for p in g}
                data, _, count = layout.render(
                    sample, test.desk.groups, tr, [], lambda: None, lambda i: None
                )
                assert (
                    count
                    and "图像复原"
                    in fitz.open(stream=data, filetype="pdf")[0].get_text()
                )
        return
    with make_server() as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        if sys.stdout:
            print(url, flush=True)
        if "--no-browser" not in sys.argv:
            if not webbrowser.open(url) and os.name == "nt":
                import ctypes

                ctypes.windll.user32.MessageBoxW(
                    None, "请用浏览器打开 " + url, "纸译", 64
                )

        def idle():
            while True:
                time.sleep(15)
                if (
                    server.desk.status()["phase"] not in BUSY
                    and time.monotonic() - server.activity > 1800
                ):
                    server.shutdown()
                    return

        threading.Thread(target=idle, daemon=True).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
