"""Local text-layer PDF layout. All MuPDF work runs on a single worker."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from statistics import median
from functools import lru_cache

import pymupdf as fitz

fitz.TOOLS.set_small_glyph_heights(True)
fitz.TOOLS.mupdf_display_errors(False)
fitz.TOOLS.mupdf_display_warnings(False)

REF = re.compile(
    r"^(?:\d+\.?\s*)?(?:references|bibliography|literature cited|works cited|参考文献)\s*[:.]?$",
    re.I,
)
BACK = re.compile(
    r"^(?:[A-Z]\.?\s+)?(?:appendix|appendices|supplementary (?:material|information)|acknowledg[e]?ments)\b",
    re.I,
)
HEAD = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z]|abstract\b|introduction\b|keywords\b|conclusions?\b|related work\b|references\b|acknowledg[e]?ments\b|appendix\b)",
    re.I,
)
CAP = re.compile(r"^(?:fig(?:ure)?\.?|table|algorithm)\s*[A-Z]?\d+", re.I)
URL = re.compile(r"(?:https?://|www\.|[\w.-]+@[\w.-]+|doi:\s*10\.)", re.I)
MATH = re.compile(r"[∑∏∫∂√⊗∈∇≈≡≤≥=⊙∥\U0001d400-\U0001d7ff]")
LATIN = re.compile(r"[A-Za-zÀ-ž]{2,}")
CJK = re.compile(r"[\u3400-\u9fff]")
PRIVATE = re.compile(r"[\ue000-\uf8ff\uFFFD]")
REPEAT = re.compile(r"\d+")


class Problem(Exception):
    """Safe, user-facing error only."""


@dataclass
class Row:
    text: str
    x: float
    right: float
    base: float
    size: float
    bold: bool
    block: int
    spans: list

    @property
    def width(self):
        return self.right - self.x


@dataclass
class Part:
    page: int
    rows: list
    text: str
    heading: bool

    @property
    def size(self):
        return median(r.size for r in self.rows)

    @property
    def box(self):
        return fitz.Rect(
            min(r.x for r in self.rows),
            self.rows[0].base - 0.86 * self.size,
            max(r.right for r in self.rows),
            self.rows[-1].base + 0.21 * self.size,
        )


def clean(t):
    t = t.replace("\ue238", "ℒ").replace("\ue23e", "ℛ").replace("̂𝑌", "Ŷ")
    t = unicodedata.normalize("NFKC", t).replace("\xad", "-")
    return " ".join(t.split())


def read_rows(page):
    """Use dominant text baseline, not the bounding box of superscripts or spaces."""
    rows = []
    for block in page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]:
        for ln in block.get("lines", []):
            if ln["dir"][0] < 0.998:
                continue
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            weight = Counter()
            for s in spans:
                weight[round(s["size"], 2), round(s["origin"][1], 1)] += len(
                    s["text"].strip()
                )
            (size, y), _ = weight.most_common(1)[0]
            if size < 2.5 or size > 90:
                continue
            row = Row(
                "".join(s["text"] for s in ln["spans"]).strip(),
                min(s["bbox"][0] for s in spans),
                max(s["bbox"][2] for s in spans),
                y,
                size,
                sum(len(s["text"]) for s in spans if s["flags"] & 16)
                > 0.45 * sum(len(s["text"]) for s in spans),
                block["number"],
                spans,
            )
            if rows:
                a = rows[-1]
                # Join fragments of inline equations and changes of font, never cross a column gutter.
                gap = row.x - a.right
                if (
                    -min(35, 4.4 * max(a.size, size))
                    <= gap
                    <= min(7.5, max(a.size, size) * 1.02)
                    and row.x >= a.x - 0.8
                    and abs(y - a.base) < 0.46 * max(size, a.size)
                    and (
                        row.block == a.block
                        or gap < 3.5
                        or len(MATH.findall(row.text + a.text))
                    )
                ):
                    if len(a.text) < len(row.text):
                        a.base, a.size, a.bold = y, size, row.bold
                    a.text += (" " if gap > 1.6 else "") + row.text
                    a.right = max(a.right, row.right)
                    a.spans.extend(spans)
                    continue
            rows.append(row)
    # Some formulas use a tall parenthesis placed above its text baseline.
    fixed = []
    for row in rows:
        if (
            len(row.text.strip()) == 1
            and row.text.strip() in "()[]"
            and fixed
            and abs(row.x - fixed[-1].right) < 3
            and 0 < fixed[-1].base - row.base < row.size * 1.2
        ):
            fixed[-1].text += row.text
            fixed[-1].spans += row.spans
            fixed[-1].right = row.right
        elif (
            fixed
            and abs(row.base - fixed[-1].base) < 2
            and abs(row.x - fixed[-1].right) < 4
        ):
            fixed[-1].text += row.text
            fixed[-1].spans += row.spans
            fixed[-1].right = max(fixed[-1].right, row.right)
        else:
            fixed.append(row)
    for row in fixed:
        row.spans = [
            (s["bbox"], s["origin"][1])
            for s in row.spans
            if abs(s["origin"][1] - row.base) > 0.6 or s["size"] < row.size * 0.87
        ]
    return fixed


def stitch(rows):
    text = ""
    for r in rows:
        s = r.text
        if re.search(r"[a-z]{2,}[-\xad]$", text) and re.match("[a-z]", s):
            # Retain common compound prefixes in technical terms.
            if not re.search(
                r"\b(?:multi|cross|pre|self|non|high|low|single|end|well|fine|state|ill|co)-$",
                text,
                re.I,
            ):
                text = text[:-1]
        elif text and not text.endswith("-"):
            text += " "
        text += s
    text = clean(text)
    if re.fullmatch(r"(?:[A-Z] ){3,}[A-Z]", text):
        text = text.replace(" ", "")
    return text


def heading(r):
    t = clean(r.text)
    return (
        len(t) < 110
        and not CAP.match(t)
        and (
            HEAD.match(t)
            or r.bold
            or REF.fullmatch(t)
            or bool(re.fullmatch(r"(?:[A-Z] ){3,}[A-Z]", t))
        )
    )


def compatible(a, r, group):
    if (
        a.text.endswith(("-", "\xad"))
        and abs(r.x - a.x) < 27
        and 0.8 < (r.base - a.base) / a.size < 1.6
    ):
        return True
    if (
        not 0.72 < (r.base - a.base) / a.size < 1.93
        or abs(r.size - a.size) > 0.17 * a.size
    ):
        return False
    if abs(r.x - a.x) > max(2.6 * a.size, 18) and not (
        r.block == a.block and abs(r.right - a.right) < a.size * 2
    ):
        return False
    if heading(a) and (
        a.block != r.block
        or a.bold
        and not r.bold
        and len(a.text) < 50
        or HEAD.match(clean(a.text))
        and len(a.text) < 50
    ):
        return False
    if (
        (r.block != a.block and r.width < r.size * 13 and a.width > r.width * 1.3)
        or r.text.startswith("•")
        or (CAP.match(r.text) and a.block != r.block)
        or (heading(r) and (a.block != r.block or not heading(a)))
    ):
        return False
    if a.block != r.block and (
        re.search(r"[.!?:]$", a.text) or a.width < r.width * 0.69
    ):
        return False
    if (
        not a.text.endswith("-")
        and a.width > r.width * 1.5
        and r.width < r.size * 12
        and a.block != r.block
        and r.text[0].isupper()
    ):
        return False
    if a.width < r.size * 12 and r.width < r.size * 12 and not a.text.endswith("-"):
        return False
    if r.x > min(x.x for x in group) + a.size * 0.8 and re.search(r"[.!?]$", a.text):
        return False
    return len(group) < 46


def is_equation(r):
    t = r.text
    words = LATIN.findall(t)
    if re.match(
        r"^(?:arccos|convopt|convsar|dilated|enc|dec|softmax|reshape|concat|blocks|conv|split|upsample|downsample)\W*$",
        t,
        re.I,
    ):
        return True
    if (
        re.search(r"[=∑∫∏√]", t)
        and not re.search(
            r"\b(?:where|let|the|is|with|and|as|of|for|are|in|we|which|by|a|that|to|our|an|or|this|each|used)\b",
            t,
        )
        and len(words) < 12
        and len(re.findall(r"\b[a-z]{4,}\b", t)) < 3
    ):
        return True
    if len(words) >= 6:
        return False
    if re.search(r"\(\d+[a-z]?\)\s*$", t) and ("=" in t or len(words) < 3):
        return True
    if re.search(r"[=∑∫∏√]", t) and len(words) < 4:
        return True
    if len(MATH.findall(t)) >= 3 and len(words) <= 2:
        return True
    return bool(
        re.match(
            r"^(?:Softmax|Conv|Concat|Split|DilatedAttn|Blocks|Upsample|Downsample|Reshape|log|sin|cos)\b",
            t,
        )
        and len(words) <= 2
    )


def repeated_key(t):
    return REPEAT.sub("#", clean(t).lower())


def extract(doc, stop=lambda: None):
    """Segment blocks in PDF reading order, retaining full display math, numbers and reference lists."""
    allrows = []
    freq = Counter()
    for p in doc:
        stop()
        if p.rotation:  # text coordinates remain unrotated
            height = p.cropbox.height
        else:
            height = p.rect.height
        rows = read_rows(p)
        allrows.append(rows)
        freq.update(
            {
                repeated_key(r.text)
                for r in rows
                if r.base < height * 0.10 or r.base > height * 0.91
            }
        )
    references = False
    result = []
    warnings = []
    for page, rows in enumerate(allrows):
        stop()
        p = doc[page]
        h = p.cropbox.height
        w = p.cropbox.width
        numbers = [r for r in rows if re.fullmatch(r"\(\d+[a-z]?\)", r.text)]
        cells = Counter(round(r.base) for r in rows)
        groups = []
        current = []
        for r in rows:
            t = clean(r.text)
            hidden = (
                any(
                    -1.22 * n.size < r.base - n.base < 0.9 * n.size
                    and 0 <= n.x - r.x < w * 0.54
                    for n in numbers
                )
                and len(LATIN.findall(t)) < 7
            )
            margin = r.base < h * 0.095 or r.base > h * 0.92
            if margin and freq[repeated_key(t)] >= max(2, len(doc) * 0.25):
                hidden = True
            if (
                not hidden
                and REF.fullmatch(t)
                and (r.bold or page >= len(doc) * 0.35 or len(doc) <= 2)
            ):
                references = True
            elif (
                references
                and BACK.match(t)
                and len(t) < 100
                and (r.bold or r.size >= 9)
            ):
                references = False
            elif references:
                hidden = True
            if (
                r.base < h * 0.022
                or r.base > h * 0.98
                or r.x < 0
                or r.right > w + 1
                or is_equation(r)
                or (URL.search(t) and len(t.split()) < 7)
                or "@" in t
                or (page == 0 and "Journal of " in t and r.base < h * 0.18)
                or re.search(
                    "Contents lists available|journal homepage|arXiv:", t, re.I
                )
                or (
                    page == 0
                    and len(t) < 100
                    and re.match(r"^[A-Z][a-z]+(?: [A-Z][a-z]+)+ [a-z]$", t)
                )
            ):
                hidden = True
            if (
                re.fullmatch(r"[A-Z][a-zA-Z0-9]+[a-zA-Z0-9-]*", t)
                and re.search(r"[a-z][A-Z0-9]|[A-Z]{2,}[a-z]", t)
                and not r.bold
            ):
                hidden = True
            if page == 0 and re.fullmatch(
                r"[,∗* ]*[A-Z][a-z]+(?: [A-Z][a-z]+)+ [a-z]", t
            ):
                hidden = True
            if re.fullmatch(r"(?:[A-Z0-9]{2,}|[A-Za-z]+[0-9]+)[A-Z0-9-]*", t) and any(
                c.isdigit() for c in t
            ):
                hidden = True
            if references and not REF.fullmatch(t):
                hidden = True
            if hidden or (
                current
                and (
                    cells[round(r.base)] >= 3
                    and r.width < w * 0.28
                    or not compatible(current[-1], r, current)
                )
            ):
                if current:
                    groups.append(current)
                current = []
            if not hidden:
                current.append(r)
        if current:
            groups.append(current)
        parts = []
        for g in groups:
            text = stitch(g)
            words = LATIN.findall(text)
            if not words or len(CJK.findall(text)) > max(5, len(text) * 0.3):
                continue
            if not any(len(s) >= 3 for s in words) and len(words) < 3:
                continue
            if len(words) < 3 and (
                re.search(r"^\W*[0-9.]+%?\s*$", text)
                or re.fullmatch(r"[A-Z0-9_.+ /−↑↓%-]+", text)
                and len(text) < 8
            ):
                continue
            if len(g) == 1 and not CAP.match(text):
                if (
                    len(words) < 3
                    and (is_equation(g[0]) or re.search(r"\d{2,}|[’′]\d", text))
                    and not heading(g[0])
                ):
                    continue
                if (
                    len(words) < 4
                    and not heading(g[0])
                    and re.search(
                        r"GAN|RNN|CNN|LSTM|former|Net|[a-z][A-Z]|[A-Z]{2,}-", text
                    )
                    and not heading(g[0])
                ):
                    continue
                if (
                    re.fullmatch(r"[A-Z][A-Za-z0-9.-]*[A-Z0-9][a-zA-Z0-9-]*", text)
                    and not text.isupper()
                ):
                    continue
                if len(words) < 3 and len(text) < 4:
                    continue
                if re.fullmatch(r"[A-Za-z0-9.]+(?:-\w+)*", text) and re.search(
                    "[a-z][A-Z0-9]|[A-Z]{2,}[a-z]", text
                ):
                    continue
            if (
                len(text) > 12500
                or PRIVATE.search(text)
                and len(PRIVATE.findall(text)) > max(3, len(text) * 0.03)
            ):
                warnings.append(f"第 {page + 1} 页有难以解码的文字，保留原文。")
                continue
            part = Part(
                page, g, text, bool(heading(g[0]) or (g[0].size > 12 and page == 0))
            )
            if part.box.is_empty or part.box.width < 6:
                continue
            # Reject overlapping regions (e.g. intertwined table columns).
            if any(
                (part.box & prev.box).get_area()
                > 0.22 * min(part.box.get_area(), prev.box.get_area())
                for prev in parts
            ):
                warnings.append(f"第 {page + 1} 页有重叠文字区，部分内容保留原文。")
                continue
            parts.append(part)
        if not parts and not references:
            warnings.append(f"第 {page + 1} 页未识别出可翻译的文字，保留原页。")
        result.append(parts)
    return result, list(dict.fromkeys(warnings))


def wrap(text, width, advance):
    line = ""
    used = 0
    out = []
    for word in re.findall(r"[A-Za-z0-9]+(?:[-.][A-Za-z0-9]+)*|.", text):
        total = sum(advance(ch) for ch in word)
        for unit in [word] if total <= width else list(word):
            span = sum(advance(ch) for ch in unit)
            if used + span > width + 0.001 and line:
                carry = ""
                if (
                    unit[0] in "。！？、，）》；：”.,)"
                    or line.endswith(("（", "《", "“", "("))
                ) and len(line) > 1:
                    carry = line[-1]
                    line = line[:-1]
                if line.strip():
                    out.append(line.rstrip())
                line = carry
                used = sum(advance(c) for c in line)
            if unit == " " and not line:
                continue
            line += unit
            used += span
    if line.strip():
        out.append(line.rstrip())
    return out


def prepare(part, translation, advance):
    box = part.box
    maxsize = min(part.size * 1.12, box.height * 0.95)
    cap = box.width - 0.35
    if cap < 1:
        return None
    for j in range(31):
        size = maxsize * (1 - j * 0.021)
        if size < max(3.7, part.size * 0.47):
            break
        ls = wrap(translation, cap / size, advance)
        if (
            not ls
            or max(sum(advance(ch) for ch in line) for line in ls) * size > box.width
        ):
            continue
        if size * (1 + (len(ls) - 1) * 1.20) > box.height:
            continue
        step = min(1.58 * size, (box.height - size) / max(1, len(ls) - 1))
        return ls, size, step
    return None


def render(doc, groups, translated, notice, stop, tick):
    """Preflight before removal; never remove source text for a failed fit."""
    font = fitz.Font("china-s")

    @lru_cache(maxsize=16000)
    def advance(ch):
        return font.glyph_advance(ord(ch))

    skipped = []
    count = 0
    for i, parts in enumerate(groups):
        stop()
        if not parts:
            continue
        page = doc[i]
        plans = []
        for part in parts:
            target = translated.get(part.text, "").strip()
            if not target or target == part.text:
                continue
            # Keep identifiers in the report if the embedded font does not cover them.
            target = " ".join(target.split())
            if any(not font.has_glyph(ord(c)) for c in target):
                target = (
                    unicodedata.normalize("NFKC", target)
                    .replace("ℒ", "L")
                    .replace("ℛ", "R")
                    .replace("−", "-")
                )
            if any(not font.has_glyph(ord(c)) for c in target):
                skipped.append((part, "特殊字符"))
                continue
            plan = prepare(part, target, advance)
            if plan is None:
                skipped.append((part, "空间不足"))
                continue
            plans.append((part, plan))
        for part, _ in plans:
            for row in part.rows:
                # A narrow horizontal stripe removes touching glyphs without repainting graphics.
                y = row.base - 0.34 * row.size
                page.add_redact_annot(
                    (row.x + 0.08, y - 0.16, row.right - 0.08, y + 0.16),
                    fill=False,
                    cross_out=False,
                )
                for (a, b, c, d), baseline in row.spans:
                    if (
                        b + 0.8 <= y <= d - 0.8 and abs(baseline - row.base) < 0.8
                    ) or c - a < 0.3:
                        continue
                    sy = (b + d) / 2
                    page.add_redact_annot(
                        (a + 0.04, sy - 0.1, c - 0.04, sy + 0.1),
                        fill=False,
                        cross_out=False,
                    )
        if plans:
            if not page.apply_redactions(images=0, graphics=0, text=0):
                raise Problem(f"第 {i + 1} 页无法移除原文字层，请尝试重新导出 PDF。")
            existing = {x[4] for x in page.get_fonts()}
            alias = "PZT"
            while alias in existing:
                alias += "Z"
            page.insert_font(fontname=alias, fontbuffer=font.buffer)
            shape = page.new_shape()
            for part, (lines, size, step) in plans:
                box = part.box
                for j, line in enumerate(lines):
                    shape.insert_text(
                        (box.x0, box.y0 + 0.83 * size + step * j),
                        line,
                        fontname=alias,
                        fontsize=size,
                        render_mode=2 if part.heading else 0,
                        border_width=0.025,
                        color=(0.06, 0.07, 0.09),
                        fill=(0.06, 0.07, 0.09),
                    )
                count += 1
            shape.commit()
        tick(i + 1)
    if not count:
        raise Problem("没有可写入的中文译文。请检查源文件、所选页码和接口返回。")
    if skipped:
        notice.append(f"{len(skipped)} 个片段因空间或字形限制保留原文，译文见对照稿。")
    stop()
    data = doc.tobytes(garbage=3, deflate=True)
    with fitz.open(stream=data, filetype="pdf") as check:
        if len(check) != len(groups):
            raise Problem("输出页数不符，已停止导出。")
        for p in check:
            if groups[p.number]:
                p.get_text("text")
    return data, skipped, count
