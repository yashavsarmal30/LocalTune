# SPDX-License-Identifier: Apache-2.0
"""Build LocalTune's editorial, white-background static documentation website.

Design follows a clean technical-report & living-documentation aesthetic:
white canvas, Georgia serif headings, crisp sans body, royal-blue accents,
reading-progress hairline, sticky left TOC, hairline metadata strip, interactive
SVG benchmark charts with segmented controls, numbered math equations, timeline,
offline search, and Previous/Next + table pagination across every page.

Zero external packages, zero CDNs, zero Google Fonts, zero analytics.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class NavPage:
    slug: str
    title: str
    nav_label: str
    top_group: str
    description: str


PRIMARY_PAGES: list[NavPage] = [
    NavPage("index.html", "LocalTune — Offline Local & Edge Fine-Tuning Runtime", "Overview", "overview", "Technical report summary, metrics, quickstart, and interactive benchmarks"),
    NavPage("problem-statement.html", "Problem Statement (PS)", "Problem Statement", "overview", "Why LocalTune exists, failure modes solved, and design boundaries"),
    NavPage("how-it-works.html", "Architecture & Algorithms", "Architecture", "arch", "Layered runtime, autograd fix, equations, atomic journal, and SVG diagrams"),
    NavPage("platforms.html", "Platforms Supported", "Platforms", "platforms", "Windows, macOS, Linux, and Android arm64 status, telemetry, and build guides"),
    NavPage("models-and-training.html", "Models, CLI, Rust & Android", "Models & CLI", "models", "GPT-2, Gemma 3, Qwen, Llama-3, C++ CLI, Rust edge binary, and Android UI"),
    NavPage("benchmarks.html", "Empirical Benchmarks", "Benchmarks", "benchmarks", "Interactive charts and verified LocalTune host benchmark suites"),
    NavPage("roadmap.html", "Updates & Future Roadmap", "Roadmap", "roadmap", "Evolution timeline, phases 00-14, exclusions, blockers, and planned updates"),
    NavPage("docs.html", "Complete Documentation Library", "Docs", "docs", "All repository Markdown docs rendered offline with search and pagination"),
]

TOP_NAV_ITEMS: list[tuple[str, str, str]] = [
    ("how-it-works.html", "Architecture", "arch"),
    ("platforms.html", "Platforms", "platforms"),
    ("benchmarks.html", "Benchmarks", "benchmarks"),
    ("docs.html", "Docs", "docs"),
    ("roadmap.html", "Roadmap", "roadmap"),
]

FAVICON_DATA_URI = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E"
    "%3Crect width='24' height='24' rx='5' fill='%23ffffff' stroke='%23e5e7eb'/%3E"
    "%3Crect x='4' y='13.8' width='12' height='3.4' rx='1' fill='%23111827'/%3E"
    "%3Crect x='8' y='7.2' width='12' height='3.4' rx='1' fill='%231d4ed8'/%3E%3C/svg%3E"
)

NAV_MARK_SVG = (
    '<svg class="nav-mark" width="20" height="20" viewBox="0 0 24 24" aria-hidden="true">'
    '<rect x="2" y="13.8" width="14" height="3.6" rx="1.1" fill="#111827"/>'
    '<rect x="8" y="6.8" width="14" height="3.6" rx="1.1" fill="#1d4ed8"/>'
    "</svg>"
)


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def slugify(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", "", text)
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)
    cleaned = cleaned.lower()
    cleaned = re.sub(r"[^a-z0-9]+", "-", cleaned).strip("-")
    return cleaned or "section"


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        return [], []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def doc_slug_for(rel_posix: str) -> str:
    base = rel_posix[:-3] if rel_posix.lower().endswith(".md") else rel_posix
    if base.startswith("docs/"):
        base = base[len("docs/") :]
    return "docs/" + base.replace("/", "-") + ".html"


def doc_category(rel_posix: str) -> str:
    if rel_posix.startswith("docs/evidence/"):
        return "Phase Evidence"
    if rel_posix.startswith("docs/decisions/"):
        return "Architecture Decisions"
    if rel_posix in {
        "docs/PROBLEM_STATEMENT.md",
        "docs/GETTING_STARTED.md",
        "docs/ARCHITECTURE.md",
        "docs/ARCHITECTURE_DIAGRAMS.md",
        "docs/PLATFORM_GUIDE.md",
        "docs/ROADMAP.md",
        "docs/INDEX.md",
    }:
        return "Core Guides"
    if rel_posix in {
        "docs/MODEL_SUPPORT.md",
        "docs/MODEL_ASSETS.md",
        "docs/MEMORY_OPTIMIZATIONS.md",
        "docs/ENERGY_SCHEDULER.md",
        "docs/quantization/README.md",
        "docs/HISTORICAL_VALIDATION.md",
    }:
        return "Models & Performance"
    if rel_posix in {
        "docs/PUBLIC_API.md",
        "docs/C_API.md",
        "docs/ANDROID_SDK.md",
        "docs/ANDROID_APP.md",
        "rust/README.md",
        "benchmarks/README.md",
        "examples/README.md",
    }:
        return "APIs, Rust & Android"
    if rel_posix in {
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "THIRD_PARTY_NOTICES.md",
        "docs/handoff.md",
    }:
        return "Governance & Releases"
    return "Audits & Technical Notes"


def extract_title(md_text: str, fallback: str) -> str:
    for line in md_text.splitlines():
        m = re.match(r"^#\s+(.+?)\s*$", line)
        if m:
            return re.sub(r"`([^`]*)`", r"\1", m.group(1)).strip()
    return fallback


def extract_excerpt(md_text: str) -> str:
    lines = []
    in_code = False
    for raw in md_text.splitlines():
        s = raw.strip()
        if s.startswith("<!--") and s.endswith("-->"):
            continue
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not s or s.startswith("#") or s.startswith("|") or s.startswith(">"):
            continue
        clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
        clean = re.sub(r"[`*_]", "", clean)
        lines.append(clean)
        if len(" ".join(lines)) >= 150:
            break
    text = " ".join(lines)
    return (text[:155].rsplit(" ", 1)[0] + "...") if len(text) > 158 else text


def resolve_md_link(href: str, source_rel: str, all_doc_map: dict[str, str], prefix: str) -> str:
    if href.startswith(("http://", "https://", "mailto:", "#")):
        return href
    anchor = ""
    target = href
    if "#" in target:
        target, anchor = target.split("#", 1)
        anchor = "#" + anchor
    if not target:
        return anchor or "#"
    src_parent = Path(source_rel).parent
    resolved = (src_parent / target).as_posix()
    parts: list[str] = []
    for seg in resolved.split("/"):
        if seg in ("", "."):
            continue
        if seg == ".." and parts:
            parts.pop()
        elif seg != "..":
            parts.append(seg)
    norm = "/".join(parts)
    if norm in all_doc_map:
        return prefix + all_doc_map[norm] + anchor
    if norm == "site/index.html":
        return prefix + "index.html" + anchor
    if norm == "docs/model-matrix.csv":
        return prefix + "models-and-training.html#model-matrix"
    return ""


def render_inline(text: str, source_rel: str, all_doc_map: dict[str, str], prefix: str) -> str:
    code_tokens: list[str] = []

    def stash_code(m: re.Match[str]) -> str:
        code_tokens.append(f"<code>{esc(m.group(1))}</code>")
        return f"\x00CODE{len(code_tokens) - 1}\x00"

    text = re.sub(r"`([^`]+)`", stash_code, text)
    text = esc(text)

    def repl_link(m: re.Match[str]) -> str:
        label = m.group(1)
        raw_href = html.unescape(m.group(2))
        resolved = resolve_md_link(raw_href, source_rel, all_doc_map, prefix)
        if not resolved:
            return f"<code>{label}</code>"
        ext = ' target="_blank" rel="noopener"' if resolved.startswith(("http://", "https://")) else ""
        return f'<a href="{esc(resolved)}"{ext}>{label}</a>'

    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", repl_link, text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", text)

    for idx, token in enumerate(code_tokens):
        text = text.replace(f"\x00CODE{idx}\x00", token)
    return text


def render_markdown(
    md_text: str, source_rel: str, all_doc_map: dict[str, str], prefix: str
) -> tuple[str, list[tuple[int, str, str]]]:
    md_text = re.sub(r"<!--[\s\S]*?-->", "", md_text)
    lines = md_text.splitlines()
    out: list[str] = []
    toc: list[tuple[int, str, str]] = []
    used_ids: dict[str, int] = {}

    def unique_id(title_text: str) -> str:
        base = slugify(title_text)
        count = used_ids.get(base, 0)
        used_ids[base] = count + 1
        return base if count == 0 else f"{base}-{count}"

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            code_body = esc("\n".join(code_lines))
            if lang == "mermaid":
                out.append(
                    '<div class="code-wrap">'
                    '<div class="code-bar"><span>mermaid source · see <a href="'
                    + prefix
                    + 'how-it-works.html#diagrams">rendered SVG figures</a></span>'
                    '<button type="button" class="copy-btn">Copy</button></div>'
                    f"<pre><code>{code_body}</code></pre></div>"
                )
            else:
                label = esc(lang or "text")
                out.append(
                    '<div class="code-wrap">'
                    f'<div class="code-bar"><span>{label}</span>'
                    '<button type="button" class="copy-btn">Copy</button></div>'
                    f'<pre><code>{code_body}</code></pre></div>'
                )
            continue

        if re.match(r"^([-*_])\1{2,}\s*$", stripped):
            out.append("<hr>")
            i += 1
            continue

        hm = re.match(r"^(#{1,4})\s+(.+?)\s*$", line)
        if hm:
            level = len(hm.group(1))
            raw_title = hm.group(2)
            hid = unique_id(raw_title)
            if level in (2, 3):
                toc.append((level, hid, re.sub(r"`([^`]*)`", r"\1", raw_title)))
            inner = render_inline(raw_title, source_rel, all_doc_map, prefix)
            out.append(f'<h{level} id="{hid}">{inner}</h{level}>')
            i += 1
            continue

        if stripped.startswith(">"):
            bq_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            bq_inner = render_inline(" ".join(x.strip() for x in bq_lines), source_rel, all_doc_map, prefix)
            out.append(f'<div class="callout info"><p style="margin:0">{bq_inner}</p></div>')
            continue

        if "|" in line and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*$", lines[i + 1]):
            headers = [c.strip() for c in line.strip().strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            thead = "".join(f"<th>{render_inline(h, source_rel, all_doc_map, prefix)}</th>" for h in headers)
            tbody_rows = []
            for r in rows:
                cells = r + [""] * (len(headers) - len(r))
                tds = "".join(f"<td>{render_inline(c, source_rel, all_doc_map, prefix)}</td>" for c in cells[: len(headers)])
                tbody_rows.append(f"<tr>{tds}</tr>")
            out.append(
                '<div class="table-wrap"><table><thead><tr>'
                + thead
                + "</tr></thead><tbody>"
                + "".join(tbody_rows)
                + "</tbody></table></div>"
            )
            continue

        if re.match(r"^\s*[-*+]\s+", line):
            items: list[str] = []
            while i < n and re.match(r"^\s*[-*+]\s+", lines[i]):
                item_text = re.sub(r"^\s*[-*+]\s+", "", lines[i]).strip()
                i += 1
                while i < n and lines[i].startswith("  ") and not re.match(r"^\s*[-*+]\s+", lines[i]) and lines[i].strip():
                    item_text += " " + lines[i].strip()
                    i += 1
                items.append(f"<li>{render_inline(item_text, source_rel, all_doc_map, prefix)}</li>")
            out.append("<ul>" + "".join(items) + "</ul>")
            continue

        if re.match(r"^\s*\d+\.\s+", line):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_text = re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip()
                i += 1
                while i < n and lines[i].startswith("  ") and not re.match(r"^\s*\d+\.\s+", lines[i]) and lines[i].strip():
                    item_text += " " + lines[i].strip()
                    i += 1
                items.append(f"<li>{render_inline(item_text, source_rel, all_doc_map, prefix)}</li>")
            out.append("<ol>" + "".join(items) + "</ol>")
            continue

        para_lines: list[str] = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("#", "```", ">"))
                or re.match(r"^[-*+]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or re.match(r"^([-*_])\1{2,}\s*$", nxt)
                or ("|" in lines[i] and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*$", lines[i + 1]))
            ):
                break
            para_lines.append(nxt)
            i += 1
        out.append(f"<p>{render_inline(' '.join(para_lines), source_rel, all_doc_map, prefix)}</p>")

    return "\n".join(out), toc


def build_styles() -> str:
    return """/* SPDX-License-Identifier: Apache-2.0 */
/* LocalTune editorial technical-report & living documentation theme. */

:root {
  --bg: #ffffff;
  --paper: #f9fafb;
  --paper-2: #f3f4f6;
  --ink: #111827;
  --ink-body: #1f2937;
  --muted: #4b5563;
  --subtle: #6b7280;
  --border: #e5e7eb;
  --border-strong: #d1d5db;
  --accent: #1d4ed8;
  --accent-soft: #eff6ff;
  --accent-border: #bfdbfe;
  --ok: #15803d;
  --ok-soft: #f0fdf4;
  --ok-border: #bbf7d0;
  --warn: #b45309;
  --warn-soft: #fffbeb;
  --warn-border: #fde68a;
  --block: #b91c1c;
  --block-soft: #fef2f2;
  --block-border: #fecaca;
  --serif: Georgia, "Iowan Old Style", "Palatino Linotype", "Book Antiqua", serif;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}

* { box-sizing: border-box; }
html { scroll-behavior: smooth; background: var(--bg); }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink-body);
  font-family: var(--sans);
  font-size: 16px;
  line-height: 1.72;
  -webkit-font-smoothing: antialiased;
}

/* Reading progress hairline */
#progress {
  position: fixed;
  top: 0;
  left: 0;
  height: 2px;
  width: 0%;
  background: var(--accent);
  z-index: 100;
  transition: width 80ms linear;
}

/* Minimal sticky white topbar */
header.site-nav {
  position: sticky;
  top: 0;
  z-index: 40;
  background: rgba(255, 255, 255, 0.96);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--border);
}
.nav-inner {
  max-width: 1180px;
  margin: 0 auto;
  padding: 0.72rem 1.5rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1.25rem;
}
.nav-brand {
  display: inline-flex;
  align-items: center;
  gap: 0.55rem;
  text-decoration: none;
  color: var(--ink);
  font-family: var(--serif);
  font-size: 1.15rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  white-space: nowrap;
}
.nav-brand:hover { text-decoration: none; color: var(--ink); }
.nav-mark { display: block; flex: 0 0 auto; }
.nav-ver {
  font-family: var(--mono);
  font-size: 0.7rem;
  font-weight: 500;
  color: var(--subtle);
  letter-spacing: 0;
  margin-left: -0.05rem;
}
.nav-right {
  display: flex;
  align-items: center;
  gap: 1.15rem;
  min-width: 0;
}
.nav-links {
  display: flex;
  align-items: center;
  gap: 1.25rem;
  font-size: 0.85rem;
  overflow-x: auto;
  scrollbar-width: none;
}
.nav-links::-webkit-scrollbar { display: none; }
.nav-links a {
  color: var(--subtle);
  text-decoration: none;
  white-space: nowrap;
  padding: 0.16rem 0;
  border-bottom: 1.5px solid transparent;
  transition: color 120ms ease, border-color 120ms ease;
}
.nav-links a:hover { color: var(--ink); text-decoration: none; }
.nav-links a.active { color: var(--ink); border-bottom-color: var(--accent); font-weight: 500; }
.nav-sep { width: 1px; height: 14px; background: var(--border-strong); flex: 0 0 auto; }
.search-wrap { position: relative; flex: 0 0 auto; }
.search-box {
  width: 185px;
  height: 31px;
  padding: 0 0.65rem;
  font-size: 0.8rem;
  font-family: var(--sans);
  border: 1px solid var(--border-strong);
  border-radius: 6px;
  background: var(--paper);
  color: var(--ink);
  outline: none;
}
.search-box:focus { background: #fff; border-color: var(--accent); width: 225px; }
.search-results {
  position: absolute;
  top: 37px;
  right: 0;
  width: min(420px, 88vw);
  max-height: 390px;
  overflow-y: auto;
  background: #fff;
  border: 1px solid var(--border-strong);
  border-radius: 6px;
  box-shadow: 0 12px 30px rgba(17, 24, 39, 0.09);
  display: none;
  z-index: 60;
}
.search-results.open { display: block; }
.search-hit { display: block; padding: 0.62rem 0.85rem; border-bottom: 1px solid var(--border); color: var(--ink); text-decoration: none; }
.search-hit:last-child { border-bottom: none; }
.search-hit:hover { background: var(--paper); text-decoration: none; }
.search-hit-title { font-weight: 600; font-size: 0.84rem; color: var(--ink); }
.search-hit-meta { font-size: 0.7rem; color: var(--accent); font-family: var(--mono); margin-top: 0.08rem; }
.search-hit-excerpt { font-size: 0.77rem; color: var(--muted); margin-top: 0.14rem; line-height: 1.4; }

/* Editorial Hero */
.hero {
  border-bottom: 1px solid var(--border);
  background: var(--bg);
  padding: 3.6rem 1.5rem 2.7rem;
}
.hero.compact { padding: 2.2rem 1.5rem 1.85rem; }
.hero-inner { max-width: 820px; margin: 0 auto; }
.breadcrumb {
  font-family: var(--mono);
  font-size: 0.74rem;
  color: var(--subtle);
  margin-bottom: 0.6rem;
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  align-items: center;
}
.breadcrumb a { color: var(--muted); text-decoration: none; }
.breadcrumb a:hover { color: var(--accent); text-decoration: underline; }
.kicker {
  font-family: var(--mono);
  font-size: 0.76rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--accent);
  margin-bottom: 0.65rem;
}
h1.article-title {
  font-family: var(--serif);
  font-size: clamp(2.05rem, 4.2vw, 3.05rem);
  font-weight: 700;
  line-height: 1.16;
  letter-spacing: -0.02em;
  color: var(--ink);
  margin: 0 0 0.9rem;
}
.hero.compact h1.article-title { font-size: clamp(1.75rem, 3.2vw, 2.35rem); }
p.subtitle {
  font-size: 1.12rem;
  line-height: 1.62;
  color: var(--muted);
  margin: 0 0 1.45rem;
}
.meta-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(128px, 1fr));
  gap: 0.9rem 1.05rem;
  padding: 1rem 0;
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
  font-size: 0.83rem;
}
.meta-label {
  font-size: 0.69rem;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--subtle);
  margin-bottom: 0.15rem;
  font-weight: 600;
}
.meta-val { color: var(--ink); font-weight: 500; }
.meta-val a { color: var(--accent); text-decoration: none; }
.meta-val a:hover { text-decoration: underline; }
.hero-actions { display: flex; flex-wrap: wrap; gap: 0.65rem; margin-top: 1.35rem; }
.btn {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  font-size: 0.88rem;
  font-weight: 500;
  padding: 0.5rem 0.95rem;
  border-radius: 6px;
  border: 1px solid var(--border-strong);
  background: #fff;
  color: var(--ink);
  text-decoration: none;
  cursor: pointer;
  transition: background 120ms ease, border-color 120ms ease;
}
.btn:hover { background: var(--paper); border-color: #9ca3af; text-decoration: none; color: var(--ink); }
.btn.primary { background: var(--ink); color: #fff; border-color: var(--ink); }
.btn.primary:hover { background: #1f2937; color: #fff; }

/* Two-column editorial shell: sticky left TOC + 820px article */
.layout {
  max-width: 1240px;
  margin: 0 auto;
  padding: 2.6rem 1.5rem 4.2rem;
  display: grid;
  grid-template-columns: 230px minmax(0, 820px);
  gap: 3.1rem;
  justify-content: center;
  align-items: start;
}
aside.toc {
  position: sticky;
  top: 4.5rem;
  font-size: 0.82rem;
  line-height: 1.44;
  border-right: 1px solid var(--border);
  padding-right: 1.2rem;
  max-height: calc(100vh - 5.5rem);
  overflow-y: auto;
}
.toc-title {
  font-size: 0.71rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--subtle);
  font-weight: 700;
  margin-bottom: 0.6rem;
}
.toc ol {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 0.28rem;
}
.toc a {
  display: block;
  padding: 0.2rem 0.45rem;
  border-left: 2px solid transparent;
  color: var(--muted);
  text-decoration: none;
  transition: color 120ms ease, border-color 120ms ease;
}
.toc a:hover { color: var(--ink); text-decoration: none; }
.toc a.active { color: var(--accent); border-left-color: var(--accent); font-weight: 600; }
.toc-sub { padding-left: 0.85rem; font-size: 0.77rem; }
.toc-pages {
  margin-top: 1.15rem;
  padding-top: 0.85rem;
  border-top: 1px solid var(--border);
}
.toc-meta {
  margin-top: 1.15rem;
  padding-top: 0.85rem;
  border-top: 1px solid var(--border);
  font-size: 0.74rem;
  line-height: 1.55;
  color: var(--subtle);
  display: grid;
  gap: 0.2rem;
}
.toc-meta a { color: var(--muted); text-decoration: none; border-left: none; padding: 0; }
.toc-meta a:hover { color: var(--accent); text-decoration: underline; }

/* Article typography */
article { min-width: 0; }
article section { margin-bottom: 3rem; scroll-margin-top: 4.5rem; }
article h1 {
  font-family: var(--serif);
  font-size: 1.9rem;
  line-height: 1.2;
  color: var(--ink);
  margin: 0 0 0.85rem;
  letter-spacing: -0.015em;
}
article h2 {
  font-family: var(--serif);
  font-size: 1.7rem;
  font-weight: 700;
  line-height: 1.25;
  color: var(--ink);
  margin: 2.3rem 0 0.9rem;
  padding-bottom: 0.42rem;
  border-bottom: 1px solid var(--border);
  letter-spacing: -0.015em;
  scroll-margin-top: 4.5rem;
}
article h2:first-child { margin-top: 0; }
article h3 {
  font-family: var(--serif);
  font-size: 1.22rem;
  font-weight: 700;
  color: var(--ink);
  margin: 1.7rem 0 0.55rem;
  scroll-margin-top: 4.5rem;
}
article h4 { font-size: 0.95rem; font-weight: 700; color: var(--ink); margin: 1.2rem 0 0.35rem; }
p { margin: 0 0 1.02rem; }
ul, ol { margin: 0 0 1.12rem; padding-left: 1.4rem; }
li { margin-bottom: 0.36rem; }
hr { border: none; border-top: 1px solid var(--border); margin: 2.2rem 0; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
code {
  font-family: var(--mono);
  font-size: 0.86em;
  background: var(--paper-2);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 0.08rem 0.32rem;
  color: #0f172a;
}
sup.cite a {
  font-family: var(--sans);
  font-size: 0.72em;
  font-weight: 600;
  color: var(--accent);
  padding: 0 1px;
}

/* Callouts */
.callout {
  border: 1px solid var(--border);
  border-left: 3px solid var(--ink);
  background: var(--paper);
  padding: 0.95rem 1.15rem;
  border-radius: 4px;
  margin: 1.35rem 0;
  font-size: 0.93rem;
}
.callout.info { border-left-color: var(--accent); background: var(--accent-soft); border-color: #dbeafe; }
.callout.warn { border-left-color: var(--warn); background: var(--warn-soft); border-color: var(--warn-border); }
.callout.ok { border-left-color: var(--ok); background: var(--ok-soft); border-color: var(--ok-border); }
.callout strong.c-title {
  display: block;
  font-size: 0.76rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  margin-bottom: 0.3rem;
  color: var(--ink);
}

/* Equations */
.eq-box {
  background: var(--paper);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.95rem 1.2rem;
  margin: 1.15rem 0;
  font-family: var(--serif);
  font-size: 1.02rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
  overflow-x: auto;
}
.eq-num { font-family: var(--mono); font-size: 0.78rem; color: var(--subtle); white-space: nowrap; }

/* Code blocks */
.code-wrap {
  position: relative;
  margin: 1.15rem 0;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--paper);
  overflow: hidden;
}
.code-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.38rem 0.85rem;
  background: var(--paper-2);
  border-bottom: 1px solid var(--border);
  font-family: var(--mono);
  font-size: 0.74rem;
  color: var(--muted);
}
.copy-btn {
  font-family: var(--sans);
  font-size: 0.73rem;
  font-weight: 500;
  border: 1px solid var(--border-strong);
  background: #fff;
  color: var(--ink);
  border-radius: 4px;
  padding: 0.15rem 0.55rem;
  cursor: pointer;
}
.copy-btn:hover { background: var(--paper); }
pre {
  margin: 0;
  padding: 0.92rem 1.05rem;
  overflow-x: auto;
  font-family: var(--mono);
  font-size: 0.81rem;
  line-height: 1.56;
  color: #0f172a;
  background: transparent;
}
pre code { background: none; border: none; padding: 0; font-size: inherit; }

/* Figures & inline SVGs */
figure {
  margin: 1.7rem 0;
  padding: 1.15rem 1.1rem 0.95rem;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: #ffffff;
}
figure svg { width: 100%; height: auto; display: block; }
figcaption {
  margin-top: 0.8rem;
  padding-top: 0.65rem;
  border-top: 1px solid var(--border);
  font-size: 0.84rem;
  line-height: 1.55;
  color: var(--muted);
}
figcaption strong { color: var(--ink); }

/* Tables */
.table-wrap { overflow-x: auto; margin: 1.2rem 0; border: 1px solid var(--border); border-radius: 6px; }
table { width: 100%; border-collapse: collapse; font-size: 0.86rem; background: #fff; }
th, td { text-align: left; padding: 0.6rem 0.75rem; border-bottom: 1px solid var(--border); vertical-align: top; }
th {
  background: var(--paper);
  color: var(--ink);
  font-weight: 600;
  font-size: 0.76rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  white-space: nowrap;
}
tbody tr:last-child td { border-bottom: 0; }
tbody tr:hover { background: #fafafa; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.mono { font-family: var(--mono); font-size: 0.79rem; }

/* Badges */
.badge {
  display: inline-block;
  font-family: var(--mono);
  font-size: 0.7rem;
  font-weight: 600;
  padding: 0.12rem 0.45rem;
  border-radius: 999px;
  border: 1px solid var(--border-strong);
  background: var(--paper);
  color: var(--ink);
  white-space: nowrap;
}
.badge.ok { background: var(--ok-soft); border-color: var(--ok-border); color: var(--ok); }
.badge.warn { background: var(--warn-soft); border-color: var(--warn-border); color: var(--warn); }
.badge.blue { background: var(--accent-soft); border-color: var(--accent-border); color: var(--accent); }
.badge.block { background: var(--block-soft); border-color: var(--block-border); color: var(--block); }

/* Segmented controls & filters */
.controls {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 0.6rem;
  margin: 0.85rem 0;
}
.seg-group { display: flex; flex-wrap: wrap; gap: 0.35rem; }
.seg-btn {
  font-size: 0.79rem;
  font-weight: 500;
  padding: 0.32rem 0.72rem;
  border-radius: 5px;
  border: 1px solid var(--border-strong);
  background: #fff;
  color: var(--muted);
  cursor: pointer;
}
.seg-btn:hover { background: var(--paper); color: var(--ink); }
.seg-btn.active { background: var(--ink); color: #fff; border-color: var(--ink); }
.tab-panel { display: none; }
.tab-panel.active { display: block; }
.filter-input {
  height: 33px;
  padding: 0 0.7rem;
  border: 1px solid var(--border-strong);
  border-radius: 5px;
  font-size: 0.83rem;
  font-family: var(--sans);
  min-width: 210px;
  background: #fff;
  color: var(--ink);
}
.filter-input:focus { outline: none; border-color: var(--accent); }

/* Cards & Stat Strip */
.grid-2 {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 0.95rem;
  margin: 1.2rem 0;
}
.card {
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 1rem 1.1rem;
  background: #fff;
  display: block;
  color: var(--ink-body);
}
a.card:hover { border-color: var(--accent); background: var(--paper); text-decoration: none; }
.card h4 { margin: 0 0 0.3rem; font-family: var(--serif); font-size: 1.03rem; color: var(--ink); }
.card p { font-size: 0.88rem; color: var(--muted); margin: 0; line-height: 1.52; }
.card .mono-path {
  display: inline-block;
  margin-top: 0.5rem;
  font-family: var(--mono);
  font-size: 0.72rem;
  color: var(--accent);
}

.stats {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(132px, 1fr));
  gap: 0.72rem;
  margin: 1.35rem 0;
}
.stat {
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.85rem 0.95rem;
  background: var(--paper);
}
.stat-num { font-family: var(--serif); font-size: 1.62rem; font-weight: 700; color: var(--ink); line-height: 1.15; }
.stat-lbl { font-size: 0.75rem; color: var(--subtle); margin-top: 0.25rem; line-height: 1.35; }

/* Progress Bar */
.progress-track {
  height: 9px;
  background: var(--paper-2);
  border: 1px solid var(--border);
  border-radius: 999px;
  overflow: hidden;
  display: flex;
  margin: 0.9rem 0 0.75rem;
}
.legend-row { display: flex; flex-wrap: wrap; gap: 1rem; font-size: 0.78rem; color: var(--muted); margin-bottom: 1.2rem; }
.legend-swatch { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 0.35rem; vertical-align: middle; }

/* Timeline */
.timeline { border-left: 2px solid var(--border); padding-left: 1.35rem; margin: 1.3rem 0; }
.tl-item { position: relative; margin-bottom: 1.25rem; }
.tl-item::before {
  content: "";
  position: absolute;
  left: -1.72rem;
  top: 0.42rem;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #fff;
  border: 2px solid var(--ink);
}
.tl-item.blue::before { border-color: var(--accent); background: var(--accent); }
.tl-item.ok::before { border-color: var(--ok); background: var(--ok); }
.tl-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.5rem; }
.tl-title { font-family: var(--serif); font-weight: 700; color: var(--ink); font-size: 1.04rem; }
.tl-date { font-family: var(--mono); font-size: 0.74rem; color: var(--subtle); }
.tl-item p { margin: 0.22rem 0 0; font-size: 0.9rem; color: var(--muted); }

/* Table Pagination */
.table-pager {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.65rem;
  margin: 0.75rem 0 1.8rem;
  font-size: 0.8rem;
  color: var(--subtle);
}
.pager-btns { display: inline-flex; flex-wrap: wrap; gap: 0.3rem; align-items: center; }
.pager-btn {
  min-width: 30px;
  height: 29px;
  padding: 0 0.6rem;
  border: 1px solid var(--border-strong);
  border-radius: 5px;
  background: #fff;
  color: var(--ink);
  font-size: 0.76rem;
  font-weight: 500;
  cursor: pointer;
}
.pager-btn:hover:not(:disabled) { background: var(--paper); border-color: #9ca3af; }
.pager-btn.active { background: var(--ink); border-color: var(--ink); color: #fff; }
.pager-btn:disabled { opacity: 0.42; cursor: not-allowed; }

/* Bottom Page Pagination */
.page-pagination {
  margin-top: 3rem;
  padding-top: 1.6rem;
  border-top: 1px solid var(--border);
}
.page-nav-cards { display: grid; grid-template-columns: 1fr 1fr; gap: 0.9rem; margin-bottom: 1rem; }
.page-nav-card {
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.85rem 1rem;
  background: #fff;
  display: flex;
  flex-direction: column;
  gap: 0.12rem;
  text-decoration: none;
  color: var(--ink);
}
.page-nav-card:hover { background: var(--paper); border-color: #9ca3af; text-decoration: none; }
.page-nav-card.next { text-align: right; }
.page-nav-dir { font-family: var(--mono); font-size: 0.69rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--subtle); }
.page-nav-title { font-family: var(--serif); font-size: 1rem; font-weight: 700; color: var(--accent); }
.page-dots { display: flex; flex-wrap: wrap; justify-content: center; gap: 0.35rem; }
.page-dot {
  min-width: 28px;
  height: 28px;
  padding: 0 0.5rem;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border: 1px solid var(--border);
  border-radius: 5px;
  font-family: var(--mono);
  font-size: 0.74rem;
  color: var(--muted);
  text-decoration: none;
  background: #fff;
}
.page-dot:hover { background: var(--paper); color: var(--ink); text-decoration: none; }
.page-dot.active { background: var(--ink); border-color: var(--ink); color: #fff; font-weight: 600; }

/* References */
ol.refs { padding-left: 1.55rem; font-size: 0.88rem; line-height: 1.6; }
ol.refs li { margin-bottom: 0.6rem; color: var(--muted); }
ol.refs strong { color: var(--ink); }

/* Footer */
footer {
  border-top: 1px solid var(--border);
  padding: 2.1rem 1.5rem;
  background: var(--paper);
  font-size: 0.83rem;
  color: var(--subtle);
}
.foot-inner {
  max-width: 1120px;
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.9rem;
}

@media (max-width: 980px) {
  .layout { grid-template-columns: 1fr; gap: 1.5rem; padding-top: 1.7rem; }
  aside.toc { position: static; border-right: 0; border-bottom: 1px solid var(--border); padding: 0 0 1.2rem; max-height: none; }
  .toc ol { grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); }
  .search-box { width: 135px; }
  .search-box:focus { width: 165px; }
}
@media (max-width: 640px) {
  .page-nav-cards { grid-template-columns: 1fr; }
  .nav-sep, .search-wrap { display: none; }
}
"""


def build_script() -> str:
    return """/* SPDX-License-Identifier: Apache-2.0 */
/* Pure vanilla JS: reading progress, scroll-spy, copy, tabs, interactive SVG benchmarks, pagination, offline search. */
(function () {
  "use strict";
  var prefix = document.body.getAttribute("data-root-prefix") || "";

  // Reading progress hairline
  var prog = document.getElementById("progress");
  if (prog) {
    window.addEventListener("scroll", function () {
      var h = document.documentElement;
      var max = Math.max(1, h.scrollHeight - h.clientHeight);
      prog.style.width = ((h.scrollTop / max) * 100).toFixed(2) + "%";
    }, { passive: true });
  }

  // Scroll-spy for sticky left TOC
  var tocLinks = Array.prototype.slice.call(document.querySelectorAll(".toc ol a[href^='#']"));
  var sections = tocLinks.map(function (a) { return document.querySelector(a.getAttribute("href")); }).filter(Boolean);
  if (sections.length && "IntersectionObserver" in window) {
    var spy = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (en.isIntersecting) {
          var id = "#" + en.target.id;
          tocLinks.forEach(function (a) { a.classList.toggle("active", a.getAttribute("href") === id); });
        }
      });
    }, { rootMargin: "-18% 0px -72% 0px" });
    sections.forEach(function (s) { spy.observe(s); });
  }

  // Copy buttons
  document.querySelectorAll(".copy-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var wrap = btn.closest(".code-wrap");
      var code = wrap ? wrap.querySelector("pre code") : null;
      if (!code || !navigator.clipboard) return;
      navigator.clipboard.writeText(code.textContent || "").then(function () {
        var orig = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(function () { btn.textContent = orig; }, 1400);
      }).catch(function () {});
    });
  });

  // Segmented tabs
  document.querySelectorAll("[data-tabs]").forEach(function (group) {
    var name = group.getAttribute("data-tabs");
    var tabs = group.querySelectorAll(".seg-btn");
    var panels = document.querySelectorAll('[data-tab-group="' + name + '"]');
    tabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        var target = tab.getAttribute("data-tab-target");
        tabs.forEach(function (t) { t.classList.toggle("active", t === tab); });
        panels.forEach(function (p) {
          p.classList.toggle("active", target === "all" || p.getAttribute("data-tab-panel") === target);
        });
      });
    });
  });

  // Interactive SVG Benchmark Explorer
  var svgEl = document.getElementById("benchSvg");
  var capEl = document.getElementById("benchCap");
  if (svgEl && capEl) {
    var BENCH_DATA = {
      localtune: {
        caption: "<strong>Figure B1 — LocalTune Verified Windows Host Suites (executed here, synthetic).</strong> MinGW GCC 16 Debug &amp; Release CTest report 56/56 (54 executed + 2 explicit skips: <code>QwenHFParity</code>, <code>TokenizerHFGolden</code>), out-of-tree consumers 2/2, Rust <code>localtune-edge</code> 5/5 (zero external crates), Python tooling 19/19, and <code>bench_compare.py</code> 12/12.",
        metrics: {
          primary: {
            label: "Pass Rate (%)",
            unit: "%",
            maxY: 100,
            items: [
              { name: "CTest (54/56)", note: "2 explicit skips", val: 96.4, col: "#1d4ed8" },
              { name: "Consumers", note: "C11 + C++17", val: 100.0, col: "#111827" },
              { name: "Rust Edge", note: "std-only", val: 100.0, col: "#15803d" },
              { name: "Python Tools", note: "tests/tooling", val: 100.0, col: "#4b5563" },
              { name: "bench_compare", note: "--self-test", val: 100.0, col: "#64748b" }
            ]
          },
          secondary: {
            label: "Executed Tests",
            unit: "",
            maxY: 60,
            items: [
              { name: "CTest", note: "10.31s Rel", val: 54, col: "#1d4ed8" },
              { name: "Consumers", note: "0.18s total", val: 2, col: "#111827" },
              { name: "Rust Edge", note: "4.61s build", val: 5, col: "#15803d" },
              { name: "Python Tools", note: "1.44s", val: 19, col: "#4b5563" },
              { name: "bench_compare", note: "0.09s", val: 12, col: "#64748b" }
            ]
          }
        }
      },
      q8: {
        caption: "<strong>Figure B2 — Prior Reference Benchmark: GPT-2 small (124M) Q8_0 (NOT re-run in this workspace).</strong> Ryzen 9 8945HX, single-threaded, WikiText-2, LoRA r=4, seq=128. <code>wte</code> stays FP32, so the whole checkpoint shrinks 2.21&times; while 48 linear layer weights shrink 3.76&times;.",
        metrics: {
          primary: {
            label: "Size (MiB)",
            unit: " MiB",
            maxY: 600,
            items: [
              { name: "Whole · FP32", note: "safetensors", val: 522.7, col: "#94a3b8" },
              { name: "Whole · Q8_0", note: "2.21x smaller", val: 236.8, col: "#1d4ed8" },
              { name: "48 Lin · FP32", note: "84.9M params", val: 324.0, col: "#64748b" },
              { name: "48 Lin · Q8_0", note: "3.76x smaller", val: 86.06, col: "#111827" }
            ]
          },
          secondary: {
            label: "PPL (lower better)",
            unit: "",
            maxY: 60,
            items: [
              { name: "Base · FP32", note: "16,384 tok", val: 48.73, col: "#94a3b8" },
              { name: "Base · Q8_0", note: "-0.14%", val: 48.66, col: "#1d4ed8" },
              { name: "200-step FP32", note: "25,600 tok", val: 44.24, col: "#64748b" },
              { name: "200-step Q8_0", note: "+0.16%", val: 44.31, col: "#111827" }
            ]
          }
        }
      },
      soak: {
        caption: "<strong>Figure B3 — Prior Reference Benchmark: Apple M2 (16 GiB) 300-Step Combined Soak (NOT re-run in this workspace).</strong> Streamed attention + activation checkpointing + FP32 offload, <code>seq=32</code>, <code>rank=4</code>, 4 threads.",
        metrics: {
          primary: {
            label: "Peak RSS (MiB)",
            unit: " MiB",
            maxY: 6400,
            items: [
              { name: "Qwen2.5-0.5B", note: "300+30 upd", val: 2250.1, col: "#64748b" },
              { name: "Qwen3-0.6B", note: "300+30 upd", val: 2715.1, col: "#475569" },
              { name: "Qwen3.5-0.8B", note: "300+30 upd", val: 2787.3, col: "#1d4ed8" },
              { name: "Gemma3 270M", note: "indexed rdr", val: 3229.2, col: "#3b82f6" },
              { name: "Gemma3 1B-PT", note: "indexed rdr", val: 5780.6, col: "#111827" }
            ]
          },
          secondary: {
            label: "Median Step (s)",
            unit: "s",
            maxY: 8.5,
            items: [
              { name: "Qwen2.5-0.5B", note: "1.007 ratio", val: 1.391, col: "#64748b" },
              { name: "Qwen3-0.6B", note: "0.995 ratio", val: 2.165, col: "#475569" },
              { name: "Qwen3.5-0.8B", note: "1.147 ratio", val: 3.808, col: "#1d4ed8" },
              { name: "Gemma3 270M", note: "1.005 ratio", val: 4.396, col: "#3b82f6" },
              { name: "Gemma3 1B-PT", note: "1.135 ratio", val: 7.559, col: "#111827" }
            ]
          }
        }
      }
    };

    var curDs = "localtune";
    var curM = "primary";

    function svgNode(tag, attrs, txt) {
      var n = document.createElementNS("http://www.w3.org/2000/svg", tag);
      Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, String(attrs[k])); });
      if (txt !== undefined) n.textContent = String(txt);
      return n;
    }

    function updateMetricLabels() {
      var ds = BENCH_DATA[curDs];
      var mBtns = document.querySelectorAll("#metricTabs .seg-btn");
      if (mBtns[0]) mBtns[0].textContent = ds.metrics.primary.label;
      if (mBtns[1]) mBtns[1].textContent = ds.metrics.secondary.label;
    }

    function renderChart() {
      updateMetricLabels();
      var ds = BENCH_DATA[curDs];
      var m = ds.metrics[curM];
      while (svgEl.firstChild) svgEl.removeChild(svgEl.firstChild);

      var padL = 62, padR = 24, padT = 26, padB = 56;
      var w = 760 - padL - padR, h = 250 - padT - padB;
      var maxY = m.maxY;

      for (var i = 0; i <= 4; i++) {
        var val = (maxY * i) / 4;
        var y = padT + h - (val / maxY) * h;
        svgEl.appendChild(svgNode("line", { x1: padL, x2: padL + w, y1: y, y2: y, stroke: i === 0 ? "#9ca3af" : "#e5e7eb", "stroke-width": i === 0 ? 1.1 : 1 }));
        var tickTxt = maxY >= 100 ? Math.round(val) + (m.unit === "%" ? "%" : "") : val.toFixed(1) + m.unit;
        svgEl.appendChild(svgNode("text", { x: padL - 8, y: y + 4, fill: "#6b7280", "font-size": 10.5, "text-anchor": "end", "font-family": "ui-monospace, monospace" }, tickTxt));
      }

      var slotW = w / m.items.length;
      var bw = Math.min(78, slotW * 0.52);
      m.items.forEach(function (it, idx) {
        var barH = Math.max(it.val > 0 ? 3 : 2, (it.val / maxY) * h);
        var x = padL + idx * slotW + (slotW - bw) / 2;
        var y = padT + h - barH;
        var rect = svgNode("rect", { x: x, y: y, width: bw, height: barH, rx: 3, fill: it.col });
        var formatted = (it.val % 1 === 0 ? String(it.val) : it.val.toFixed(maxY >= 100 ? 1 : 2)) + m.unit;
        rect.appendChild(svgNode("title", {}, it.name + ": " + formatted));
        svgEl.appendChild(rect);
        svgEl.appendChild(svgNode("text", { x: x + bw / 2, y: y - 7, fill: "#111827", "font-size": 11.2, "font-weight": 700, "text-anchor": "middle", "font-family": "ui-monospace, monospace" }, formatted));
        svgEl.appendChild(svgNode("text", { x: x + bw / 2, y: padT + h + 18, fill: "#111827", "font-size": 11, "font-weight": 600, "text-anchor": "middle" }, it.name));
        svgEl.appendChild(svgNode("text", { x: x + bw / 2, y: padT + h + 34, fill: "#6b7280", "font-size": 9.5, "text-anchor": "middle", "font-family": "ui-monospace, monospace" }, it.note));
      });
      capEl.innerHTML = ds.caption;
    }

    document.querySelectorAll("#dsTabs .seg-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        document.querySelectorAll("#dsTabs .seg-btn").forEach(function (x) { x.classList.remove("active"); });
        b.classList.add("active");
        curDs = b.getAttribute("data-ds");
        curM = "primary";
        document.querySelectorAll("#metricTabs .seg-btn").forEach(function (x, i) { x.classList.toggle("active", i === 0); });
        renderChart();
      });
    });
    document.querySelectorAll("#metricTabs .seg-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        document.querySelectorAll("#metricTabs .seg-btn").forEach(function (x) { x.classList.remove("active"); });
        b.classList.add("active");
        curM = b.getAttribute("data-m");
        renderChart();
      });
    });
    renderChart();
  }

  // Paginated & filterable tables
  document.querySelectorAll("[data-paginate-table]").forEach(function (table) {
    var id = table.getAttribute("data-paginate-table");
    var pageSize = parseInt(table.getAttribute("data-page-size") || "12", 10);
    var tbody = table.querySelector("tbody");
    var allRows = tbody ? Array.prototype.slice.call(tbody.querySelectorAll("tr")) : [];
    var searchEl = document.querySelector('[data-filter-input="' + id + '"]');
    var statusEl = document.querySelector('[data-filter-select="' + id + '"]');
    var pagerEl = document.querySelector('[data-pager-for="' + id + '"]');
    var currentPage = 1;

    function getFiltered() {
      var q = searchEl ? searchEl.value.trim().toLowerCase() : "";
      var cat = statusEl ? statusEl.value.trim().toLowerCase() : "";
      return allRows.filter(function (tr) {
        var text = (tr.textContent || "").toLowerCase();
        var rowCat = (tr.getAttribute("data-cat") || "").toLowerCase();
        return (!q || text.indexOf(q) !== -1) && (!cat || cat === "all" || rowCat === cat);
      });
    }

    function render() {
      var filtered = getFiltered();
      var total = filtered.length;
      var totalPages = Math.max(1, Math.ceil(total / pageSize));
      if (currentPage > totalPages) currentPage = totalPages;
      var start = (currentPage - 1) * pageSize;
      var end = Math.min(start + pageSize, total);

      allRows.forEach(function (tr) { tr.style.display = "none"; });
      for (var i = start; i < end; i++) filtered[i].style.display = "";
      if (!pagerEl) return;
      pagerEl.innerHTML = "";
      var info = document.createElement("span");
      info.textContent = total === 0 ? "No matching rows" : "Showing " + (start + 1) + "-" + end + " of " + total + " (page " + currentPage + " / " + totalPages + ")";
      pagerEl.appendChild(info);

      var btns = document.createElement("div");
      btns.className = "pager-btns";
      function addBtn(label, page, disabled, active) {
        var b = document.createElement("button");
        b.type = "button";
        b.className = "pager-btn" + (active ? " active" : "");
        b.textContent = label;
        b.disabled = !!disabled;
        b.addEventListener("click", function () { currentPage = page; render(); });
        btns.appendChild(b);
      }
      addBtn("Prev", Math.max(1, currentPage - 1), currentPage <= 1, false);
      var ws = Math.max(1, currentPage - 2);
      var we = Math.min(totalPages, currentPage + 2);
      if (ws > 1) {
        addBtn("1", 1, false, currentPage === 1);
        if (ws > 2) { var g1 = document.createElement("span"); g1.textContent = "..."; btns.appendChild(g1); }
      }
      for (var p = ws; p <= we; p++) addBtn(String(p), p, false, p === currentPage);
      if (we < totalPages) {
        if (we < totalPages - 1) { var g2 = document.createElement("span"); g2.textContent = "..."; btns.appendChild(g2); }
        addBtn(String(totalPages), totalPages, false, currentPage === totalPages);
      }
      addBtn("Next", Math.min(totalPages, currentPage + 1), currentPage >= totalPages, false);
      pagerEl.appendChild(btns);
    }

    if (searchEl) searchEl.addEventListener("input", function () { currentPage = 1; render(); });
    if (statusEl) statusEl.addEventListener("change", function () { currentPage = 1; render(); });
    render();
  });

  // Offline search index
  var searchBox = document.getElementById("global-search");
  var resultsBox = document.getElementById("search-results");
  var indexData = null;
  function loadIndex(cb) {
    if (indexData) { cb(indexData); return; }
    if (window.LOCALTUNE_SEARCH_INDEX) { indexData = window.LOCALTUNE_SEARCH_INDEX; cb(indexData); return; }
    fetch(prefix + "search-index.json").then(function (r) { return r.json(); }).then(function (d) { indexData = d; cb(d); }).catch(function () {});
  }
  function renderResults(query) {
    if (!resultsBox) return;
    var q = query.trim().toLowerCase();
    if (!q) { resultsBox.classList.remove("open"); resultsBox.innerHTML = ""; return; }
    loadIndex(function (items) {
      var hits = items.filter(function (it) {
        return it.title.toLowerCase().indexOf(q) !== -1 || it.excerpt.toLowerCase().indexOf(q) !== -1 || it.category.toLowerCase().indexOf(q) !== -1;
      }).slice(0, 10);
      resultsBox.innerHTML = hits.length === 0
        ? '<div class="search-hit"><div class="search-hit-excerpt">No matches for "' + q.replace(/[<>&"]/g, "") + '"</div></div>'
        : hits.map(function (h) {
            return '<a class="search-hit" href="' + prefix + h.url + '"><div class="search-hit-title">' + h.title + '</div><div class="search-hit-meta">' + h.category + '</div><div class="search-hit-excerpt">' + h.excerpt + '</div></a>';
          }).join("");
      resultsBox.classList.add("open");
    });
  }
  if (searchBox && resultsBox) {
    searchBox.addEventListener("input", function () { renderResults(searchBox.value); });
    searchBox.addEventListener("focus", function () { if (searchBox.value.trim()) renderResults(searchBox.value); });
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "/" && document.activeElement !== searchBox && !/INPUT|TEXTAREA|SELECT/.test((document.activeElement || {}).tagName || "")) {
        ev.preventDefault();
        searchBox.focus();
      } else if (ev.key === "Escape") {
        resultsBox.classList.remove("open");
        searchBox.blur();
      }
    });
    document.addEventListener("click", function (ev) {
      if (!resultsBox.contains(ev.target) && ev.target !== searchBox) resultsBox.classList.remove("open");
    });
  }
})();
"""


def interactive_bench_figure() -> str:
    return """<div class="controls">
  <div class="seg-group" id="dsTabs" role="tablist" aria-label="Benchmark dataset">
    <button type="button" class="seg-btn active" data-ds="localtune">LocalTune Host (Verified)</button>
    <button type="button" class="seg-btn" data-ds="q8">Q8_0 GPT-2 124M (Ref)</button>
    <button type="button" class="seg-btn" data-ds="soak">Apple M2 300-Step (Ref)</button>
  </div>
  <div class="seg-group" id="metricTabs" role="tablist" aria-label="Benchmark metric">
    <button type="button" class="seg-btn active" data-m="primary">Pass Rate (%)</button>
    <button type="button" class="seg-btn" data-m="secondary">Executed Tests</button>
  </div>
</div>
<figure>
  <svg id="benchSvg" viewBox="0 0 760 250" role="img" aria-label="Interactive LocalTune benchmark chart"></svg>
  <figcaption id="benchCap"></figcaption>
</figure>"""


def figure_architecture() -> str:
    return """<figure id="diagrams">
  <svg viewBox="0 0 760 322" role="img" aria-label="LocalTune layered architecture diagram">
    <rect x="0" y="0" width="760" height="322" fill="#ffffff"/>
    <text x="16" y="24" font-family="Georgia, serif" font-size="14" font-weight="700" fill="#111827">LocalTune Unified Stack — One Native Core, Four Local Frontends</text>

    <rect x="16" y="42" width="172" height="68" rx="6" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.3"/>
    <text x="102" y="67" text-anchor="middle" font-family="Georgia, serif" font-size="13" font-weight="700" fill="#1d4ed8">C++17 CLI</text>
    <text x="102" y="85" text-anchor="middle" font-family="ui-monospace, monospace" font-size="10" fill="#1f2937">localtune · 13 verbs</text>
    <text x="102" y="99" text-anchor="middle" font-family="ui-monospace, monospace" font-size="9.5" fill="#6b7280">train · resume · rollback</text>

    <rect x="202" y="42" width="176" height="68" rx="6" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.3"/>
    <text x="290" y="67" text-anchor="middle" font-family="Georgia, serif" font-size="13" font-weight="700" fill="#1d4ed8">Rust Edge Binary</text>
    <text x="290" y="85" text-anchor="middle" font-family="ui-monospace, monospace" font-size="10" fill="#1f2937">localtune-edge (std)</text>
    <text x="290" y="99" text-anchor="middle" font-family="ui-monospace, monospace" font-size="9.5" fill="#6b7280">probe · verify-journal</text>

    <rect x="392" y="42" width="172" height="68" rx="6" fill="#f9fafb" stroke="#9ca3af" stroke-width="1.1"/>
    <text x="478" y="67" text-anchor="middle" font-family="Georgia, serif" font-size="13" font-weight="700" fill="#111827">Benchmarks</text>
    <text x="478" y="85" text-anchor="middle" font-family="ui-monospace, monospace" font-size="10" fill="#1f2937">localtune_bench</text>
    <text x="478" y="99" text-anchor="middle" font-family="ui-monospace, monospace" font-size="9.5" fill="#6b7280">memory_matrix · compare</text>

    <rect x="578" y="42" width="166" height="68" rx="6" fill="#f9fafb" stroke="#9ca3af" stroke-width="1.1"/>
    <text x="661" y="67" text-anchor="middle" font-family="Georgia, serif" font-size="13" font-weight="700" fill="#111827">Android (:sdk/:app)</text>
    <text x="661" y="85" text-anchor="middle" font-family="ui-monospace, monospace" font-size="10" fill="#1f2937">localtune_jni · 16 KB</text>
    <text x="661" y="99" text-anchor="middle" font-family="ui-monospace, monospace" font-size="9.5" fill="#6b7280">Compose UI · zero net</text>

    <path d="M102 110 V132 M290 110 V132 M478 110 V132 M661 110 V132" stroke="#9ca3af" stroke-width="1.3" stroke-dasharray="4 3"/>

    <rect x="16" y="132" width="728" height="42" rx="6" fill="#111827"/>
    <text x="380" y="157" text-anchor="middle" font-family="ui-monospace, monospace" font-size="11.5" font-weight="600" fill="#ffffff">Pure C11 ABI (lt_* / lt_job_*) · 53 exported symbols · 0 legacy symbols · C++17 RAII (localtune.hpp)</text>

    <rect x="16" y="190" width="728" height="54" rx="6" fill="#f9fafb" stroke="#e5e7eb" stroke-width="1.2"/>
    <text x="30" y="210" font-family="ui-monospace, monospace" font-size="10" font-weight="700" fill="#1d4ed8">DURABLE RUNTIME · native/runtime/</text>
    <text x="30" y="230" font-family="ui-monospace, monospace" font-size="10.5" fill="#111827">model_inspector (0-load) · jsonl_data (SAX v1) · budget_planner (u64) · checkpoint_journal (SHA-256) · ThermalController</text>

    <rect x="16" y="256" width="728" height="54" rx="6" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1.2"/>
    <text x="30" y="276" font-family="ui-monospace, monospace" font-size="10" font-weight="700" fill="#1d4ed8">UNIFIED C++17 ENGINE · native/finetune_ops/</text>
    <text x="30" y="296" font-family="ui-monospace, monospace" font-size="10.5" fill="#111827">Autograd (requires_grad gate) · LoRA · SFT / DPO / KTO · GPT-2 / Gemma 3 / Qwen2-3.5 / Llama-3 · Q8_0 · Win/Mac/Linux</text>
  </svg>
  <figcaption><strong>Figure 1 — Layered Architecture.</strong> Every local frontend targets the same single <code>LocalTune::core</code> library behind the pure C11 <code>lt_*</code> ABI. On matching-ABI toolchains, Rust optionally delegates directly through <code>--features native-ffi</code> with RAII <code>Drop</code>.</figcaption>
</figure>"""


def figure_lifecycle() -> str:
    return """<figure>
  <svg viewBox="0 0 760 176" role="img" aria-label="Zero-load admission and atomic checkpoint lifecycle">
    <rect x="0" y="0" width="760" height="176" fill="#ffffff"/>
    <text x="16" y="24" font-family="Georgia, serif" font-size="14" font-weight="700" fill="#111827">Zero-Load Preflight &amp; Crash-Safe Atomic Checkpoint Lifecycle</text>
    <g font-family="system-ui, sans-serif" font-size="11" text-anchor="middle">
      <rect x="16" y="46" width="118" height="62" rx="6" fill="#f9fafb" stroke="#d1d5db"/>
      <text x="75" y="71" font-weight="700" fill="#111827">1. Inspect</text>
      <text x="75" y="88" font-size="9.8" fill="#4b5563">Headers only</text>
      <text x="75" y="101" font-size="9.2" fill="#6b7280">0 tensor load</text>

      <path d="M134 77 H156" stroke="#1d4ed8" stroke-width="1.8"/>
      <polygon points="156,73 163,77 156,81" fill="#1d4ed8"/>

      <rect x="164" y="46" width="122" height="62" rx="6" fill="#eff6ff" stroke="#1d4ed8"/>
      <text x="225" y="71" font-weight="700" fill="#1d4ed8">2. Budget Plan</text>
      <text x="225" y="88" font-size="9.8" fill="#1f2937">Stage RAM &amp; disk</text>
      <text x="225" y="101" font-size="9.2" fill="#b45309">Refuse → exit 4</text>

      <path d="M286 77 H308" stroke="#1d4ed8" stroke-width="1.8"/>
      <polygon points="308,73 315,77 308,81" fill="#1d4ed8"/>

      <rect x="316" y="46" width="122" height="62" rx="6" fill="#f9fafb" stroke="#d1d5db"/>
      <text x="377" y="71" font-weight="700" fill="#111827">3. Train Step</text>
      <text x="377" y="88" font-size="9.8" fill="#4b5563">SFT / DPO / KTO</text>
      <text x="377" y="101" font-size="9.2" fill="#6b7280">Finite loss gate</text>

      <path d="M438 77 H460" stroke="#1d4ed8" stroke-width="1.8"/>
      <polygon points="460,73 467,77 460,81" fill="#1d4ed8"/>

      <rect x="468" y="46" width="132" height="62" rx="6" fill="#f9fafb" stroke="#d1d5db"/>
      <text x="534" y="71" font-weight="700" fill="#111827">4. Stage &amp; Hash</text>
      <text x="534" y="88" font-size="9.8" fill="#4b5563">.staging/state.bin</text>
      <text x="534" y="101" font-size="9.2" fill="#6b7280">Adam + RNG + SHA-256</text>

      <path d="M600 77 H622" stroke="#1d4ed8" stroke-width="1.8"/>
      <polygon points="622,73 629,77 622,81" fill="#1d4ed8"/>

      <rect x="630" y="46" width="114" height="62" rx="6" fill="#f0fdf4" stroke="#15803d"/>
      <text x="687" y="71" font-weight="700" fill="#15803d">5. Atomic Swap</text>
      <text x="687" y="88" font-size="9.8" fill="#166534">CURRENT ptr</text>
      <text x="687" y="101" font-size="9.2" fill="#166534">MoveFileExW / fsync</text>
    </g>
    <rect x="16" y="124" width="728" height="34" rx="5" fill="#f9fafb" stroke="#e5e7eb"/>
    <text x="380" y="145" text-anchor="middle" font-family="ui-monospace, monospace" font-size="10.2" fill="#374151">Cross-tool verification: Rust localtune-edge verify-journal validates C++-written paused checkpoints via SHA-256</text>
  </svg>
  <figcaption><strong>Figure 2 — Execution &amp; Durability Contract.</strong> Infeasible jobs abort cleanly before allocating tensor memory. Committed generations persist adapter tensors, Adam <code>m</code>/<code>v</code>/<code>step</code>, and sampler cursor for bit-identical pause+resume parity.</figcaption>
</figure>"""


def render_shell(
    *,
    title: str,
    hero_html: str,
    body_html: str,
    active_url: str,
    active_group: str,
    prefix: str,
    toc: list[tuple[int, str, str]],
    prev_link: tuple[str, str] | None,
    next_link: tuple[str, str] | None,
    dot_links: list[tuple[str, str, bool]],
    docs_count: int,
    search_index_inline: str,
) -> str:
    top_links_html = []
    for url, label, grp in TOP_NAV_ITEMS:
        cls = "active" if active_group == grp else ""
        top_links_html.append(f'<a class="{cls}" href="{prefix}{url}">{esc(label)}</a>')

    toc_items = []
    for lvl, hid, lbl in toc[:24]:
        cls = ' class="toc-sub"' if lvl == 3 else ""
        toc_items.append(f'<li{cls}><a href="#{esc(hid)}">{esc(lbl)}</a></li>')

    page_nav_list = []
    for idx, p in enumerate(PRIMARY_PAGES, 1):
        cls = "active" if active_url == p.slug else ""
        page_nav_list.append(f'<li><a class="{cls}" href="{prefix}{p.slug}">{idx}. {esc(p.nav_label)}</a></li>')

    prev_card = (
        f'<a class="page-nav-card prev" href="{prefix}{prev_link[1]}"><span class="page-nav-dir">&larr; Previous</span><span class="page-nav-title">{esc(prev_link[0])}</span></a>'
        if prev_link
        else "<div></div>"
    )
    next_card = (
        f'<a class="page-nav-card next" href="{prefix}{next_link[1]}"><span class="page-nav-dir">Next &rarr;</span><span class="page-nav-title">{esc(next_link[0])}</span></a>'
        if next_link
        else "<div></div>"
    )
    dots_html = "".join(
        f'<a class="page-dot{" active" if is_act else ""}" href="{prefix}{url}" title="{esc(lbl)}">{esc(lbl)}</a>'
        for lbl, url, is_act in dot_links
    )

    toc_block = (
        f'<div class="toc-title">On this page</div><ol>{"".join(toc_items)}</ol>'
        if toc_items
        else ""
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{esc(title)} · LocalTune</title>
  <meta name="description" content="Offline-first local and edge-device fine-tuning runtime (SFT LoRA, DPO, KTO) for Windows, macOS, Linux, and Android arm64." />
  <link rel="icon" type="image/svg+xml" href="{FAVICON_DATA_URI}" />
  <link rel="stylesheet" href="{prefix}assets/site.css" />
</head>
<body data-root-prefix="{prefix}">
  <div id="progress" aria-hidden="true"></div>

  <header class="site-nav">
    <div class="nav-inner">
      <a class="nav-brand" href="{prefix}index.html" aria-label="LocalTune home">
        {NAV_MARK_SVG}
        <span>LocalTune</span>
        <span class="nav-ver">0.1.0</span>
      </a>
      <div class="nav-right">
        <nav class="nav-links" aria-label="Primary navigation">
          {"".join(top_links_html)}
          <span class="nav-sep" aria-hidden="true"></span>
          <a href="{prefix}problem-statement.html" class="{'active' if active_url == 'problem-statement.html' else ''}">PS</a>
        </nav>
        <div class="search-wrap">
          <input type="search" id="global-search" class="search-box" placeholder="Search docs (/)" aria-label="Search LocalTune documentation" />
          <div id="search-results" class="search-results" role="region" aria-label="Search results"></div>
        </div>
      </div>
    </div>
  </header>

  {hero_html}

  <div class="layout">
    <aside class="toc" aria-label="Contents and pages">
      {toc_block}
      <div class="toc-pages">
        <div class="toc-title">Pages (1&ndash;{len(PRIMARY_PAGES)})</div>
        <ol>{"".join(page_nav_list)}</ol>
      </div>
      <div class="toc-meta">
        <div><strong style="color:#111827;">Release:</strong> v0.1.0 (Apache-2.0)</div>
        <div><strong style="color:#111827;">Profile:</strong> CPU + Win / Mac / Linux</div>
        <div><strong style="color:#111827;">Docs:</strong> {docs_count} rendered offline</div>
        <div><a href="{prefix}roadmap.html">Roadmap &amp; blockers &rarr;</a></div>
      </div>
    </aside>

    <article>
      {body_html}

      <nav class="page-pagination" aria-label="Page pagination">
        <div class="page-nav-cards">{prev_card}{next_card}</div>
        <div class="page-dots">{dots_html}</div>
      </nav>
    </article>
  </div>

  <footer>
    <div class="foot-inner">
      <div><strong>LocalTune v0.1.0</strong> — Offline-first local &amp; edge fine-tuning runtime (Apache-2.0).</div>
      <div>
        <a href="{prefix}problem-statement.html">Problem Statement</a> ·
        <a href="{prefix}how-it-works.html">Architecture</a> ·
        <a href="{prefix}benchmarks.html">Benchmarks</a> ·
        <a href="{prefix}docs.html">All {docs_count} Docs</a> ·
        <a href="{prefix}roadmap.html">Roadmap</a>
      </div>
    </div>
  </footer>

  <script>window.LOCALTUNE_SEARCH_INDEX = {search_index_inline};</script>
  <script src="{prefix}assets/site.js"></script>
</body>
</html>
"""


def build_compact_hero(prefix: str, kicker: str, title: str, subtitle: str, crumb: list[tuple[str, str]]) -> str:
    parts = [f'<a href="{prefix}index.html">LocalTune</a>']
    for lbl, url in crumb:
        if url:
            parts.append(f'<span>/</span><a href="{prefix}{url}">{esc(lbl)}</a>')
        else:
            parts.append(f"<span>/</span><span>{esc(lbl)}</span>")
    return (
        '<div class="hero compact"><div class="hero-inner">'
        f'<div class="breadcrumb">{"".join(parts)}</div>'
        f'<div class="kicker">{esc(kicker)}</div>'
        f'<h1 class="article-title">{esc(title)}</h1>'
        f'<p class="subtitle" style="margin-bottom:0">{esc(subtitle)}</p>'
        "</div></div>"
    )


def sanitize_md_for_site(rel_posix: str, md_text: str) -> str:
    """Normalize Markdown text for rendered static site pages."""
    return md_text.replace("\r\n", "\n")


def build_site(repo_root: Path, out_dir: Path) -> dict[str, int]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "assets").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    _, model_rows = read_csv_rows(repo_root / "docs" / "model-matrix.csv")

    ignored_doc_rels = {
        "docs/AGENTS.md",
        "docs/handoff.md",
        "docs/source-audit.md",
        "docs/delta-analysis.md",
        "docs/build-review.md",
        "docs/environment.md",
    }
    doc_paths: list[Path] = []
    for p in sorted((repo_root / "docs").rglob("*.md")):
        rel_p = p.relative_to(repo_root).as_posix()
        if rel_p in ignored_doc_rels or rel_p.startswith(("docs/evidence/", "docs/decisions/")):
            continue
        doc_paths.append(p)
    for rel in [
        "rust/README.md",
        "benchmarks/README.md",
        "examples/README.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
    ]:
        cand = repo_root / rel
        if cand.is_file():
            doc_paths.append(cand)

    all_doc_map: dict[str, str] = {}
    doc_entries: list[dict[str, str]] = []
    for p in doc_paths:
        rel_posix = p.relative_to(repo_root).as_posix()
        url = doc_slug_for(rel_posix)
        all_doc_map[rel_posix] = url
        raw_md = sanitize_md_for_site(rel_posix, p.read_text(encoding="utf-8-sig"))
        doc_entries.append({
            "path": rel_posix,
            "url": url,
            "title": extract_title(raw_md, p.stem),
            "category": doc_category(rel_posix),
            "excerpt": extract_excerpt(raw_md),
            "raw_md": raw_md,
        })

    cat_order = [
        "Core Guides",
        "Models & Performance",
        "APIs, Rust & Android",
        "Governance & Releases",
        "Architecture Decisions",
        "Phase Evidence",
        "Audits & Technical Notes",
    ]
    doc_entries.sort(key=lambda d: (cat_order.index(d["category"]) if d["category"] in cat_order else 99, d["path"]))

    search_items = [
        {"title": p.nav_label + " — " + p.title, "url": p.slug, "category": "Guide", "excerpt": p.description}
        for p in PRIMARY_PAGES
    ] + [
        {"title": d["title"], "url": d["url"], "category": d["category"], "excerpt": d["excerpt"]}
        for d in doc_entries
    ]
    search_json = json.dumps(search_items, ensure_ascii=True, separators=(",", ":"))
    write_text(out_dir / "search-index.json", json.dumps(search_items, indent=2, ensure_ascii=True))
    write_text(out_dir / "assets" / "site.css", build_styles())
    write_text(out_dir / "assets" / "site.js", build_script())
    write_text(out_dir / ".nojekyll", "")

    def write_primary(idx: int, hero: str, body: str, toc: list[tuple[int, str, str]]) -> None:
        p = PRIMARY_PAGES[idx]
        prev_l = (PRIMARY_PAGES[idx - 1].nav_label, PRIMARY_PAGES[idx - 1].slug) if idx > 0 else None
        next_l = (
            (PRIMARY_PAGES[idx + 1].nav_label, PRIMARY_PAGES[idx + 1].slug)
            if idx + 1 < len(PRIMARY_PAGES)
            else ("Doc 1: " + doc_entries[0]["title"][:28], doc_entries[0]["url"])
        )
        dots = [(str(i + 1), pp.slug, i == idx) for i, pp in enumerate(PRIMARY_PAGES)]
        page_html = render_shell(
            title=p.title,
            hero_html=hero,
            body_html=body,
            active_url=p.slug,
            active_group=p.top_group,
            prefix="",
            toc=toc,
            prev_link=prev_l,
            next_link=next_l,
            dot_links=dots,
            docs_count=len(doc_entries),
            search_index_inline=search_json,
        )
        write_text(out_dir / p.slug, page_html)

    # ---- PAGE 1: index.html (Full Editorial Hero matching Shift style) ----
    home_hero = f"""
<div class="hero" id="top">
  <div class="hero-inner">
    <div class="kicker">Technical Report &amp; Living Documentation</div>
    <h1 class="article-title">LocalTune: Offline-First Fine-Tuning &amp; Preference Alignment for Edge Devices</h1>
    <p class="subtitle">
      Unified, license-clean open-source infrastructure for supervised <strong>SFT LoRA</strong>, pairwise
      <strong>DPO</strong>, and binary <strong>KTO</strong> across Windows, macOS, Linux PCs/mini-PCs, and Android arm64 —
      without cloud dependencies, silent OOM crashes, corrupted resumes, or fabricated hardware claims.
    </p>

    <div class="meta-strip">
      <div>
        <div class="meta-label">Release</div>
        <div class="meta-val">v0.1.0 · 2026-12-30</div>
      </div>
      <div>
        <div class="meta-label">Architecture</div>
        <div class="meta-val">Unified SFT + DPO + KTO</div>
      </div>
      <div>
        <div class="meta-label">License</div>
        <div class="meta-val">Apache-2.0</div>
      </div>
      <div>
        <div class="meta-label">Verified Profile</div>
        <div class="meta-val">Windows CPU + Rust (std)</div>
      </div>
      <div>
        <div class="meta-label">Network Calls</div>
        <div class="meta-val">Zero (100% offline)</div>
      </div>
    </div>

    <div class="hero-actions">
      <a class="btn primary" href="problem-statement.html">Read Problem Statement</a>
      <a class="btn" href="how-it-works.html">Architecture &amp; SVGs</a>
      <a class="btn" href="benchmarks.html">Interactive Benchmarks</a>
      <a class="btn" href="docs.html">Browse {len(doc_entries)} Docs</a>
    </div>
  </div>
</div>
"""

    home_body = f"""
<section id="abstract">
  <h2>Abstract &amp; Scope</h2>
  <p>
    Adapting language models on private local data usually forces a poor trade-off: send sensitive corpora to cloud
    GPUs, or run fragile phone-only research scripts that load full checkpoints before checking memory and lose
    optimizer state on interruption. <strong>LocalTune</strong> consolidates native backpropagation and preference
    alignment modules into one unified C++17 runtime, a pure C11 ABI (<code>lt_*</code> / <code>lt_job_*</code>), a
    zero-dependency Rust edge control plane (<code>localtune-edge</code>), offline benchmarks, and a hardened Android
    SDK + Compose companion app — generalized for <strong>any local PC, laptop, mini-PC, Mac, or arm64 edge device</strong>.
  </p>

  <div class="stats">
    <div class="stat"><div class="stat-num">56 / 56</div><div class="stat-lbl">CTest Debug &amp; Release (54 run + 2 skips)</div></div>
    <div class="stat"><div class="stat-num">53</div><div class="stat-lbl">Exported pure C11 <code>lt_*</code> ABI symbols</div></div>
    <div class="stat"><div class="stat-num">5 / 5</div><div class="stat-lbl">Rust <code>localtune-edge</code> tests (0 crates)</div></div>
    <div class="stat"><div class="stat-num">4</div><div class="stat-lbl">Model families (GPT-2, Gemma, Qwen, Llama)</div></div>
  </div>

  <h3>Verification Scope &amp; Platform Status</h3>
  <div class="table-wrap"><table>
    <thead><tr><th>Target</th><th>Status</th><th>Scope Covered</th><th>Evidence Basis</th></tr></thead>
    <tbody>
      <tr><td><strong>LocalTune Windows Host</strong></td><td><span class="badge ok">Verified</span></td><td>C++17 engine, Llama + frozen-base autograd fix, C11 ABI, modular CLI, benchmarks, Rust <code>localtune-edge</code>, Python tooling, cross-tool SHA-256 resume verification.</td><td>56/56 CTest, 2/2 consumers, 5/5 Rust, 19/19 Python, 12/12 <code>bench_compare</code>.</td></tr>
      <tr><td><strong>macOS / Linux / Real Weights</strong></td><td><span class="badge blue">Source Ready</span></td><td><code>mach host_statistics64</code>, optional Accelerate, Linux ASan/UBSan CI lane, <code>macos-14</code>/<code>ubuntu-24.04</code> matrix.</td><td>Untested on Mac hardware; WSL lacks tools; real weights absent.</td></tr>
      <tr><td><strong>Android Gradle &amp; Device QA</strong></td><td><span class="badge warn">Blocked</span></td><td><code>:sdk</code> JNI (34/34 symbols, 16 KB align), 5-destination Compose <code>:app</code>, zero-permission manifest.</td><td>Statically verified; SDK 35, NDK, Gradle wrapper &amp; device absent.</td></tr>
    </tbody>
  </table></div>
</section>

<section id="quick-bench">
  <h2>Empirical Snapshot</h2>
  <p>Inspect LocalTune&rsquo;s verified Windows host suites alongside prior reference benchmarks (not re-run in this workspace).</p>
  {interactive_bench_figure()}
</section>

<section id="quickstart">
  <h2>Offline Quickstart</h2>
  <div class="controls">
    <div class="seg-group" data-tabs="qs">
      <button type="button" class="seg-btn active" data-tab-target="cpp">C++17 Engine &amp; CLI</button>
      <button type="button" class="seg-btn" data-tab-target="rust">Rust localtune-edge</button>
      <button type="button" class="seg-btn" data-tab-target="e2e">Pause + Rust Verify</button>
    </div>
  </div>
  <div class="tab-panel active" data-tab-group="qs" data-tab-panel="cpp">
    <div class="code-wrap"><div class="code-bar"><span>sh · configure, build, test, and install</span><button type="button" class="copy-btn">Copy</button></div>
    <pre><code>cmake -S . -B build/release -G Ninja \\
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON -DLOCALTUNE_BUILD_BENCHMARKS=ON \\
  -DUSE_BLAS=OFF -DLOCALTUNE_ENABLE_TEST_ASSERTS=ON
cmake --build build/release --parallel 2
ctest --test-dir build/release --no-tests=error --output-on-failure
cmake --install build/release --prefix "$PWD/out/install"</code></pre></div>
  </div>
  <div class="tab-panel" data-tab-group="qs" data-tab-panel="rust">
    <div class="code-wrap"><div class="code-bar"><span>sh · zero-dependency Rust control plane (std only)</span><button type="button" class="copy-btn">Copy</button></div>
    <pre><code>cargo build --manifest-path rust/Cargo.toml --release --offline --target-dir build/rust
cargo test --manifest-path rust/Cargo.toml --offline --target-dir build/rust
./build/rust/release/localtune-edge probe --json</code></pre></div>
  </div>
  <div class="tab-panel" data-tab-group="qs" data-tab-panel="e2e">
    <div class="code-wrap"><div class="code-bar"><span>sh · deterministic fixture → admit → pause → Rust SHA-256 verify</span><button type="button" class="copy-btn">Copy</button></div>
    <pre><code>python3 -B tools/make_tiny_fixture.py --out .private/tiny --kind gpt2 --seed 42
./out/install/bin/localtune plan --model .private/tiny --config examples/sft.json --json
./out/install/bin/localtune train --model .private/tiny --config examples/sft.json --data examples/data/sft.jsonl --job .private/job --max-updates 2 --pause-after-update 1 --json
./build/rust/release/localtune-edge verify-journal --job .private/job --json</code></pre></div>
  </div>
</section>

<section id="explore">
  <h2>Guide Map</h2>
  <div class="grid-2">
    <a class="card" href="problem-statement.html"><h4>1. Problem Statement (PS)</h4><p>Why mobile-only &amp; cloud-only training falls short, failure modes solved, and explicit non-goals.</p><span class="mono-path">problem-statement.html &rarr;</span></a>
    <a class="card" href="how-it-works.html"><h4>2. Architecture &amp; Algorithms</h4><p>Inline SVG stack &amp; checkpoint diagrams, SFT/DPO/KTO equations, frozen-base autograd fix, and C11 ABI.</p><span class="mono-path">how-it-works.html &rarr;</span></a>
    <a class="card" href="platforms.html"><h4>3. Platforms Supported</h4><p>Windows, macOS, Linux, and Android arm64 telemetry syscalls, atomic replace, build status, and caveats.</p><span class="mono-path">platforms.html &rarr;</span></a>
    <a class="card" href="models-and-training.html"><h4>4. Models, CLI, Rust &amp; Android</h4><p>GPT-2, Gemma 3, Qwen2&ndash;3.5, Llama-3 matrix, Rust safe control plane, C++ CLI, and Compose companion app.</p><span class="mono-path">models-and-training.html &rarr;</span></a>
    <a class="card" href="benchmarks.html"><h4>5. Empirical Benchmarks</h4><p>Interactive charts and verified LocalTune host benchmark suites across C++, Rust, and Python tooling.</p><span class="mono-path">benchmarks.html &rarr;</span></a>
    <a class="card" href="roadmap.html"><h4>6. Updates &amp; Roadmap</h4><p>Evolution timeline, Phases 00&ndash;14 progress bar, exclusions, blockers, and upcoming milestones.</p><span class="mono-path">roadmap.html &rarr;</span></a>
  </div>
</section>

<section id="references">
  <h2>Key Reference</h2>
  <ol class="refs">
    <li id="ref-1"><strong>LocalTune (2026).</strong> Offline-first local &amp; edge fine-tuning runtime with unified C++17 core, pure C11 ABI, Rust edge CLI, and benchmark harness.</li>
  </ol>
</section>
"""
    write_primary(
        0,
        home_hero,
        home_body,
        [
            (2, "abstract", "Abstract & Scope"),
            (2, "quick-bench", "Empirical Snapshot"),
            (2, "quickstart", "Offline Quickstart"),
            (2, "explore", "Guide Map"),
            (2, "references", "Key Reference"),
        ],
    )

    # ---- PAGE 2: problem-statement.html ----
    ps_md = sanitize_md_for_site("docs/PROBLEM_STATEMENT.md", (repo_root / "docs" / "PROBLEM_STATEMENT.md").read_text(encoding="utf-8-sig"))
    ps_html, ps_toc = render_markdown(ps_md, "docs/PROBLEM_STATEMENT.md", all_doc_map, "")
    ps_html = re.sub(r"<h1[^>]*>.*?</h1>", "", ps_html, count=1, flags=re.S)
    ps_html += """
<h2 id="cite">Citation</h2>
<div class="code-wrap"><div class="code-bar"><span>bibtex</span><button type="button" class="copy-btn">Copy</button></div>
<pre><code>@software{localtune_2026,
  title={LocalTune: Offline-First Local and Edge Fine-Tuning Runtime},
  year={2026},
  version={0.1.0},
  license={Apache-2.0}
}</code></pre></div>
"""
    ps_toc += [(2, "cite", "Citation")]
    write_primary(
        1,
        build_compact_hero("", "02 · Problem Statement (PS)", "Problem Statement & Engineering Mandate", "Why private on-device LLM adaptation needed a unified, crash-safe, cross-platform runtime.", [("Problem Statement", "")]),
        ps_html,
        ps_toc,
    )

    # ---- PAGE 3: how-it-works.html ----
    arch_md = (repo_root / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8-sig")
    arch_html, arch_toc = render_markdown(arch_md, "docs/ARCHITECTURE.md", all_doc_map, "")
    arch_html = re.sub(r"<h1[^>]*>.*?</h1>", "", arch_html, count=1, flags=re.S)
    hiw_body = (
        figure_architecture()
        + figure_lifecycle()
        + """
<h2 id="objectives">Training Objectives &amp; Equations</h2>
<p>LocalTune executes three local post-training objectives over frozen base weights plus trainable low-rank adapters (<code>A</code>, <code>B</code>):</p>
<div class="eq-box"><span><em>W&prime;</em> = <em>W</em><sub>0</sub> + (<em>&alpha;</em> / <em>r</em>) &middot; <em>B</em><em>A</em> &nbsp;&nbsp;(<em>W</em><sub>0</sub> frozen, gated by <code>requires_grad()</code>)</span><span class="eq-num">(1) LoRA</span></div>
<div class="eq-box"><span>&Lscr;<sub>DPO</sub> = &minus;log &sigma;&bigl(&beta;[(log &pi;<sub>&theta;</sub>(<em>y</em><sup>+</sup>|<em>x</em>) &minus; log &pi;<sub>ref</sub>(<em>y</em><sup>+</sup>|<em>x</em>)) &minus; (log &pi;<sub>&theta;</sub>(<em>y</em><sup>&minus;</sup>|<em>x</em>) &minus; log &pi;<sub>ref</sub>(<em>y</em><sup>&minus;</sup>|<em>x</em>))]&bigr)</span><span class="eq-num">(2) DPO</span></div>
<div class="eq-box"><span>&Lscr;<sub>KTO</sub> = &lambda;<sub><em>y</em></sub> &middot; &bigl(1 &minus; &sigma;(<em>s</em><sub><em>y</em></sub> &middot; &beta;(log &pi;<sub>&theta;</sub>(<em>y</em>|<em>x</em>) &minus; log &pi;<sub>ref</sub>(<em>y</em>|<em>x</em>) &minus; <em>z</em><sub>ref</sub>))&bigr) &nbsp;(<em>z</em><sub>ref</sub> detached)</span><span class="eq-num">(3) KTO</span></div>
<div class="callout ok"><strong class="c-title">Autograd Frozen-Base Fix</strong>In <code>native/finetune_ops/core/autograd_engine.cpp</code>, leaf writeback explicitly checks <code>requires_grad() || retains_grad()</code> so frozen base parameters never receive <code>.grad()</code> allocations during backward passes — verified by <code>LlamaArchitecture</code> and all 56 CTest checks.</div>

<h2 id="architecture-spec">Detailed Layered Specification</h2>
"""
        + arch_html
    )
    write_primary(
        2,
        build_compact_hero("", "03 · Architecture & Algorithms", "How LocalTune Works", "One C++17 core, zero-load admission planning, SHA-256 atomic journals, and pure C11 ABI.", [("Architecture", "")]),
        hiw_body,
        [(2, "diagrams", "Architecture Diagrams"), (2, "objectives", "Objectives & Equations"), (2, "architecture-spec", "Layered Specification")] + arch_toc,
    )

    # ---- PAGE 4: platforms.html ----
    plat_md = sanitize_md_for_site("docs/PLATFORM_GUIDE.md", (repo_root / "docs" / "PLATFORM_GUIDE.md").read_text(encoding="utf-8-sig"))
    plat_html, plat_toc = render_markdown(plat_md, "docs/PLATFORM_GUIDE.md", all_doc_map, "")
    plat_html = re.sub(r"<h1[^>]*>.*?</h1>", "", plat_html, count=1, flags=re.S)
    plat_extra = """
<h2 id="support-summary">At-a-Glance Matrix</h2>
<div class="table-wrap"><table>
  <thead><tr><th>Platform</th><th>C++17 Core &amp; CLI</th><th>Rust <code>localtune-edge</code></th><th>GPU Backend</th><th>Status Here</th></tr></thead>
  <tbody>
    <tr><td><strong>Windows x86_64</strong></td><td><span class="badge ok">Verified</span> MinGW GCC 16</td><td><span class="badge ok">Verified</span> MSVC std-only</td><td>CPU-only</td><td>56/56 CTest, 5/5 Rust</td></tr>
    <tr><td><strong>macOS Apple Silicon / Intel</strong></td><td><span class="badge blue">Source Ready</span> AppleClang + opt. Accelerate</td><td><span class="badge blue">Source Ready</span> <code>mach host_statistics64</code></td><td>CPU-only (Metal research)</td><td>Untested on Mac hardware</td></tr>
    <tr><td><strong>Linux x86_64 / arm64</strong></td><td><span class="badge blue">CI Authored</span> GCC/Clang + ASan/UBSan</td><td><span class="badge blue">Source Ready</span> <code>/proc/meminfo</code></td><td>CPU-only</td><td>WSL lacks build tools</td></tr>
    <tr><td><strong>Android arm64-v8a</strong></td><td><span class="badge warn">Static Only</span> <code>localtune_jni</code> (16 KB)</td><td>Optional cross-target</td><td>CPU-only</td><td>Blocked (no SDK/NDK/device)</td></tr>
  </tbody>
</table></div>
<div class="callout warn"><strong class="c-title">Windows Rust ABI Note</strong>When Rust defaults to <code>x86_64-pc-windows-msvc</code> and <code>liblocaltune_core.a</code> is built with MinGW (<code>gnu</code>), run <code>localtune-edge</code> standalone for preflight/probe/verify-journal and <code>localtune.exe</code> for training — or match both toolchains to link <code>--features native-ffi</code>.</div>
"""
    write_primary(
        3,
        build_compact_hero("", "04 · Platforms Supported", "Windows, macOS, Linux & Android", "Cross-platform OS memory telemetry, atomic file replacement, and honest per-host verification status.", [("Platforms", "")]),
        plat_html + plat_extra,
        plat_toc + [(2, "support-summary", "At-a-Glance Matrix")],
    )

    # ---- PAGE 5: models-and-training.html ----
    model_trs = []
    for r in model_rows:
        st = r.get("status", "")
        bcls = "ok" if "PASS" in st else ("warn" if st == "ASSET_ABSENT" else "")
        model_trs.append(
            "<tr>"
            f'<td class="mono">{esc(r.get("model",""))}</td>'
            f'<td>{esc(r.get("objective",""))}</td>'
            f'<td class="mono">{esc(r.get("dtype",""))}</td>'
            f'<td>{esc(r.get("targets",""))}</td>'
            f'<td>{esc(r.get("quality",""))}</td>'
            f'<td><span class="badge {bcls}">{esc(st)}</span></td>'
            f'<td>{esc(r.get("evidence",""))}</td>'
            "</tr>"
        )
    ms_md = sanitize_md_for_site("docs/MODEL_SUPPORT.md", (repo_root / "docs" / "MODEL_SUPPORT.md").read_text(encoding="utf-8-sig"))
    ms_html, ms_toc = render_markdown(ms_md, "docs/MODEL_SUPPORT.md", all_doc_map, "")
    ms_html = re.sub(r"<h1[^>]*>.*?</h1>", "", ms_html, count=1, flags=re.S)
    model_matrix_section = ""
    if model_rows:
        model_matrix_section = f"""
<h2 id="model-matrix">Machine-Readable Model Matrix</h2>
<div class="table-wrap"><table>
  <thead><tr><th>Model</th><th>Objective</th><th>Dtype</th><th>LoRA Targets</th><th>Quality / Note</th><th>Status</th><th>Evidence</th></tr></thead>
  <tbody>{"".join(model_trs)}</tbody>
</table></div>
"""
    models_body = ms_html + model_matrix_section + f"""

<h2 id="rust-edge">Rust Edge Control Plane (<code>rust/localtune-edge</code>)</h2>
<p>Zero external crates, 100% offline <code>std</code> build, <code>#![forbid(unsafe_code)]</code> across 6 of 8 modules. Only OS telemetry (<code>platform.rs</code>) and optional <code>--features native-ffi</code> (<code>ffi.rs</code>) use guarded <code>unsafe</code> with documented <code>// SAFETY:</code> invariants.</p>
<div class="table-wrap"><table>
  <thead><tr><th>Command</th><th>Mode</th><th>Purpose</th></tr></thead>
  <tbody>
    <tr><td class="mono">probe --json</td><td>Pure Rust</td><td>Detect OS, arch, CPUs, RAM, disk, and edge device class</td></tr>
    <tr><td class="mono">inspect --model ...</td><td>Pure Rust</td><td>Bounded zero-load validation + SHA-256 fingerprint</td></tr>
    <tr><td class="mono">inspect-data --data ...</td><td>Pure Rust</td><td>Streaming strict JSONL v1 validator (<code>sft</code>, <code>dpo</code>, <code>kto</code>)</td></tr>
    <tr><td class="mono">plan --model ... --config ...</td><td>Pure Rust</td><td>Checked-overflow stage-wise RAM &amp; disk admission (exit <code>4</code> refusal)</td></tr>
    <tr><td class="mono">verify-journal --job ...</td><td>Pure Rust</td><td>Read-only SHA-256 check of <code>CURRENT</code>, manifest, <code>state.bin</code>, orphan staging</td></tr>
    <tr><td class="mono">train / resume / eval / activate / rollback / delete / bench</td><td><code>native-ffi</code></td><td>RAII delegation to matching-ABI C11 <code>lt_job_*</code> handles</td></tr>
  </tbody>
</table></div>

<h2 id="cpp-cli">Modular C++17 CLI &amp; Android Companion</h2>
<div class="grid-2">
  <div class="card"><h4>C++17 CLI (<code>cli/localtune</code>)</h4><p>13 verbs strictly over <code>&lt;localtune/localtune.h&gt;</code> with RAII <code>CoutSilenceGuard</code> for clean <code>--json</code> stdout: <code>help</code>, <code>version</code>, <code>capabilities</code>, <code>inspect</code>, <code>inspect-data</code>, <code>plan</code>, <code>train</code>, <code>resume</code>, <code>evaluate</code>, <code>activate</code>, <code>rollback</code>, <code>delete</code>, <code>benchmark</code>.</p><span class="mono-path">cli/CMakeLists.txt</span></div>
  <div class="card"><h4>Android SDK &amp; Compose App</h4><p>Hardened <code>localtune_jni</code> (34/34 symbols, 16 KB page alignment, no OpenBLAS) plus redesigned 5-destination Material 3 UI (<code>Home</code>, <code>Session</code>, <code>Compare</code>, <code>Versions</code>, <code>Privacy</code>), zero <code>&lt;uses-permission&gt;</code>, <code>allowBackup="false"</code>.</p><span class="mono-path">android/{{sdk,app,sample}}</span></div>
</div>
"""
    write_primary(
        4,
        build_compact_hero("", "05 · Models, CLI, Rust & Android", "Supported Stack & Surfaces", "Model families, training targets, C++17 CLI, zero-dependency Rust control plane, and Android UI.", [("Models & CLI", "")]),
        models_body,
        ms_toc + ([(2, "model-matrix", "Model Matrix")] if model_rows else []) + [(2, "rust-edge", "Rust localtune-edge"), (2, "cpp-cli", "CLI & Android")],
    )

    # ---- PAGE 6: benchmarks.html ----
    hist_md = sanitize_md_for_site("docs/HISTORICAL_VALIDATION.md", (repo_root / "docs" / "HISTORICAL_VALIDATION.md").read_text(encoding="utf-8-sig"))
    hist_html, hist_toc = render_markdown(hist_md, "docs/HISTORICAL_VALIDATION.md", all_doc_map, "")
    hist_html = re.sub(r"<h1[^>]*>.*?</h1>", "", hist_html, count=1, flags=re.S)
    bench_body = f"""
<section id="explorer">
  <h2>Interactive Benchmark Explorer</h2>
  <p>Inspect LocalTune&rsquo;s verified Windows host suites alongside prior reference benchmarks (clearly labeled as <strong>not re-run in this workspace</strong>).</p>
  {interactive_bench_figure()}
</section>

<section id="localtune-verified">
  <h2>LocalTune Verified Host Summary (Windows x86_64)</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>Suite / Check</th><th>Toolchain</th><th class="num">Result</th><th>Timing / Detail</th></tr></thead>
    <tbody>
      <tr><td><strong>Debug CTest</strong></td><td>MinGW GCC 16, <code>-UNDEBUG</code></td><td class="num"><span class="badge ok">56/56</span></td><td>54 executed + 2 explicit skips</td></tr>
      <tr><td><strong>Release CTest</strong></td><td>MinGW GCC 16, <code>-O3 -UNDEBUG</code></td><td class="num"><span class="badge ok">56/56</span></td><td><code>10.31 s</code> (<code>CLIE2E 1.02s</code>, <code>BenchRunnerSmoke 0.13s</code>)</td></tr>
      <tr><td><strong>Out-of-Tree Consumers</strong></td><td><code>out/install</code> &rarr; <code>build/consumer</code></td><td class="num"><span class="badge ok">2/2</span></td><td><code>ConsumerC11 0.09s</code>, <code>ConsumerCXX17 0.08s</code></td></tr>
      <tr><td><strong>Symbol Audit (<code>nm</code>)</strong></td><td><code>liblocaltune_core.a</code></td><td class="num"><span class="badge ok">53</span></td><td><code>53 lt_*</code> exported, <code>0</code> legacy C symbols</td></tr>
      <tr><td><strong>Rust <code>localtune-edge</code></strong></td><td><code>rustc 1.95.0</code> MSVC, std-only</td><td class="num"><span class="badge ok">5/5</span></td><td><code>4.61 s</code> release build, 0 clippy warnings, cross-tool SHA-256 ok</td></tr>
      <tr><td><strong>Python Tooling &amp; Comparator</strong></td><td><code>tests/tooling</code> + <code>bench_compare</code></td><td class="num"><span class="badge ok">19 + 12</span></td><td>19/19 unittest + 12/12 comparator self-test</td></tr>
    </tbody>
  </table></div>
</section>

<section id="reference-benchmarks">
  <h2>Historical Reference Benchmarks (Prior Runs)</h2>
  {hist_html}
</section>
"""
    write_primary(
        5,
        build_compact_hero("", "06 · Empirical Benchmarks", "Benchmarks & Reference Results", "Interactive SVG charts separating verified LocalTune host runs from prior reference benchmarks.", [("Benchmarks", "")]),
        bench_body,
        [(2, "explorer", "Interactive Explorer"), (2, "localtune-verified", "LocalTune Host Runs"), (2, "reference-benchmarks", "Reference Benchmarks")] + hist_toc,
    )

    # ---- PAGE 7: roadmap.html ----
    rm_md = (repo_root / "docs" / "ROADMAP.md").read_text(encoding="utf-8-sig")
    rm_html, rm_toc = render_markdown(rm_md, "docs/ROADMAP.md", all_doc_map, "")
    rm_html = re.sub(r"<h1[^>]*>.*?</h1>", "", rm_html, count=1, flags=re.S)
    timeline_and_progress = """
<h2 id="evolution">Current Milestones &amp; Open Work</h2>
<div class="timeline">
  <div class="tl-item ok"><div class="tl-head"><span class="tl-title">Unified C++17 Core &amp; Durable Runtime</span><span class="tl-date">2026-12-30 · Host Verified</span></div><p>Single <code>LocalTune::core</code> library, zero-load <code>model_inspector</code>, SAX JSONL v1 reader, overflow-safe <code>BudgetPlanner</code>, SHA-256 <code>CheckpointJournal</code>, and pure C11 <code>lt_*</code> ABI (53 symbols).</p></div>
  <div class="tl-item ok"><div class="tl-head"><span class="tl-title">Model Breadth, Autograd Fix &amp; CLI / Benchmarks</span><span class="tl-date">2026-12-30 · Host Verified</span></div><p><code>GPT-2</code>, <code>Gemma 3</code>, <code>Qwen2/3/3.5</code>, and <code>Llama / Llama-3</code> RoPE, frozen-base <code>requires_grad()</code> writeback gating, modular C++ CLI, <code>localtune_bench</code>, <code>localtune_memory_matrix</code>, and exact pause/resume parity.</p></div>
  <div class="tl-item ok"><div class="tl-head"><span class="tl-title">Rust Edge CLI &amp; Tauri v2 Desktop Workbench</span><span class="tl-date">2026-12-30 · In Development</span></div><p>Zero-dependency <code>rust/localtune-edge</code> CLI plus React/TypeScript/shadcn Tauri v2 desktop workbench sharing the Rust library (synthetic Windows coverage).</p></div>
  <div class="tl-item"><div class="tl-head"><span class="tl-title">Open Validation: Installers, Real Weights &amp; Device QA</span><span class="tl-date">Next</span></div><p>Run multi-OS CI + ASan/UBSan, verify real pretrained checkpoints, validate native desktop installers per OS/arch, and run Android Gradle/APK/device QA once SDK/device tooling is available.</p></div>
</div>
"""
    write_primary(
        6,
        build_compact_hero("", "07 · Status & Roadmap", "Current Scope & Next Steps", "Honest status across the C++17 core, Rust CLI, Tauri desktop workbench, and Android companion.", [("Roadmap", "")]),
        rm_html + timeline_and_progress,
        rm_toc + [(2, "evolution", "Current Milestones")],
    )

    # ---- PAGE 8: docs.html (Paginated Docs Library) ----
    doc_trs = []
    for d in doc_entries:
        doc_trs.append(
            f'<tr data-cat="{esc(d["category"].lower())}">'
            f'<td><a href="{d["url"]}"><strong>{esc(d["title"])}</strong></a><div style="font-size:0.78rem;color:#6b7280;margin-top:2px">{esc(d["excerpt"])}</div></td>'
            f'<td><span class="badge blue">{esc(d["category"])}</span></td>'
            f'<td class="mono">{esc(d["path"])}</td>'
            "</tr>"
        )
    cat_opts = '<option value="all">All categories</option>' + "".join(
        f'<option value="{esc(c.lower())}">{esc(c)}</option>' for c in cat_order
    )
    docs_lib_body = f"""
<div class="controls">
  <input type="search" class="filter-input" data-filter-input="doclib" placeholder="Search all {len(doc_entries)} docs..." />
  <select class="filter-input" data-filter-select="doclib" style="min-width:190px">{cat_opts}</select>
</div>
<div class="table-wrap"><table data-paginate-table="doclib" data-page-size="12">
  <thead><tr><th>Document</th><th>Category</th><th>Source Path</th></tr></thead>
  <tbody>{"".join(doc_trs)}</tbody>
</table></div>
<div class="table-pager" data-pager-for="doclib"></div>
"""
    write_primary(
        7,
        build_compact_hero("", "08 · Documentation Library", "Complete Offline Docs Index", f"Every public Markdown guide, specification, and technical reference ({len(doc_entries)} documents) rendered cleanly for offline reading.", [("Docs Library", "")]),
        docs_lib_body,
        [],
    )

    # ---- RENDER ALL INDIVIDUAL MARKDOWN DOCS ----
    for i, d in enumerate(doc_entries):
        body_html, toc = render_markdown(d["raw_md"], d["path"], all_doc_map, "../")
        body_html = re.sub(r"<h1[^>]*>.*?</h1>", "", body_html, count=1, flags=re.S)
        meta_hero = build_compact_hero(
            "../",
            f'{d["category"]} · Doc {i + 1} / {len(doc_entries)}',
            d["title"],
            f'Rendered directly from {d["path"]}.',
            [("Docs Library", "docs.html"), (d["title"], "")],
        )
        prev_d = (doc_entries[i - 1]["title"][:34], doc_entries[i - 1]["url"]) if i > 0 else ("Docs Library", "docs.html")
        next_d = (doc_entries[i + 1]["title"][:34], doc_entries[i + 1]["url"]) if i + 1 < len(doc_entries) else None
        ws = max(0, i - 3)
        we = min(len(doc_entries), i + 4)
        dots = [("Docs", "docs.html", False)] + [(str(j + 1), doc_entries[j]["url"], j == i) for j in range(ws, we)]
        page_html = render_shell(
            title=d["title"],
            hero_html=meta_hero,
            body_html=body_html,
            active_url=d["url"],
            active_group="docs",
            prefix="../",
            toc=toc,
            prev_link=prev_d,
            next_link=next_d,
            dot_links=dots,
            docs_count=len(doc_entries),
            search_index_inline=search_json,
        )
        write_text(out_dir / d["url"], page_html)

    return {
        "primary_pages": len(PRIMARY_PAGES),
        "rendered_docs": len(doc_entries),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    out = (args.out or (root / "site")).resolve()
    stats = build_site(root, out)
    print(json.dumps({"out": out.name, **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
