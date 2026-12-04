"""Build the research-blog page from Markdown.

    python scripts/build_blog.py                      # writes page/index.html
    python scripts/build_blog.py --preview FILE       # also writes a body-only copy for a claude.ai preview page
    python scripts/build_blog.py --pages              # also commits the built site to the local gh-pages branch

Sources (all under page/):
  content/meta.yaml    title, authors, affiliations, links, logos, BibTeX
  content/NN-*.md      top-level sections, rendered in filename order
  figures/<name>.json  animated figure specs (kind + data), drawn by src/figures.js
  src/                 page template, masthead, footer, stylesheet, scripts

Markdown conventions on top of CommonMark (raw HTML allowed):
  # Title {#id .lede}            "In short" opener; the insight list is appended to it
  # Title {#id .part}            Part I, II, ... ; its ## subsections are insights
  # Title {#id .appendix}        appendix; its ## subsections are lettered A, B, ...
  # Title {#id .references}      numbered reference list (ids ref-1, ref-2, ...)
  # Title {#id}                  plain section
  ## Title {#id .insight short="one-line gist"}     numbered insight (Insight 1, 2, ...)
  ## Title {#id .question short="one-line answer"}   numbered question (Q1, Q2, ...), older style
  !finding <text>                the one-sentence finding under an insight or question
  !idea <text>                   draft note / placeholder (shown as a dashed "Draft" box)
  ::: figure <name>  /  caption  /  :::   animated figure, numbered automatically
  {{bibtex}}                     the citation block built from meta.yaml
  [@1] or [@1, 4]                citation into the reference list
"""
from __future__ import annotations

import html
import json
import base64
import re
import subprocess
from datetime import datetime
from pathlib import Path

import yaml
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1] / "page"
CONTENT, FIGURES, SRC, OUT = ROOT / "content", ROOT / "figures", ROOT / "src", ROOT / "index.html"

MD = MarkdownIt("commonmark", {"html": True}).enable("table")
HEADING = re.compile(r"^(#{1,2}) (.+?)(?:\s*\{([^}]*)\})?\s*$")
ATTR = re.compile(r'#([\w-]+)|\.([\w-]+)|([\w-]+)="([^"]*)"')
CITE = re.compile(r"\[@(\d[\d,\s]*)\]")
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]
ICONS = {
    "code": '<path d="m8 7-5 5 5 5M16 7l5 5-5 5"/>',
    "cite": '<path d="M7 7h4v4H7zM7 11c0 3-1 5-3 6M15 7h4v4h-4zM15 11c0 3-1 5-3 6"/>',
    "paper": '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6"/>',
}
esc = html.escape


def parse_attrs(s: str | None) -> dict:
    out = {"id": None, "classes": set()}
    for m in ATTR.finditer(s or ""):
        if m[1]:
            out["id"] = m[1]
        elif m[2]:
            out["classes"].add(m[2])
        else:
            out[m[3]] = m[4]
    return out


def split_sections(text: str) -> list[dict]:
    """Split a file into heading-led chunks at '#' and '##' (ignoring code fences)."""
    chunks, fenced = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        m = None if fenced else HEADING.match(line)
        if m:
            chunks.append({"level": len(m[1]), "title": m[2].strip(), **parse_attrs(m[3]), "body": []})
        elif chunks:
            chunks[-1]["body"].append(line)
    return chunks


def cite(m: re.Match) -> str:
    nums = [n.strip() for n in m[1].split(",") if n.strip()]
    return '<span class="cite">[' + ", ".join(f'<a href="#ref-{n}">{n}</a>' for n in nums) + "]</span>"


def inline(md: str) -> str:
    return MD.renderInline(CITE.sub(cite, md))


class Builder:
    def __init__(self, meta: dict):
        self.meta = meta
        self.n_fig = 0
        self.questions: list[dict] = []

    # ---- blocks ----
    def figure(self, name: str, caption: str) -> str:
        spec = json.loads((FIGURES / f"{name}.json").read_text())
        self.n_fig += 1
        ph = " data-placeholder" if spec.get("placeholder") else ""
        cap = f"<figcaption><b>Figure {self.n_fig}.</b> {inline(caption)}</figcaption>" if caption else ""
        data = json.dumps(spec, ensure_ascii=False).replace("</", "<\\/")
        return (f'<figure class="fig" id="fig-{name}"{ph}><button class="replay" type="button">↻ Replay</button>'
                f'<div class="viz" data-kind="{esc(spec["kind"])}"></div>'
                f'<script type="application/json">{data}</script>{cap}</figure>')

    def body(self, lines: list[str]) -> str:
        out, blocks, i = [], [], 0
        hold = lambda html_: (blocks.append(html_), out.extend(["", f"@@B{len(blocks) - 1}@@", ""]))
        while i < len(lines):
            line = lines[i]
            if line.startswith("!finding "):
                hold(f'<p class="answer">{inline(line[9:].strip())}</p>')
            elif line.startswith("!idea "):
                hold(f'<aside class="idea"><p>{inline(line[6:].strip())}</p></aside>')
            elif line.startswith("::: figure "):
                name, cap = line[11:].strip(), []
                i += 1
                while lines[i].strip() != ":::":
                    cap.append(lines[i].strip())
                    i += 1
                hold(self.figure(name, " ".join(cap)))
            elif line.strip() == "{{bibtex}}":
                hold(f'<div class="bibwrap"><button class="copy" type="button">Copy</button><pre class="bib">{esc(bibtex(self.meta))}</pre></div>')
            else:
                out.append(CITE.sub(cite, line))
            i += 1
        rendered = MD.render("\n".join(out))
        for k, b in enumerate(blocks):
            rendered = rendered.replace(f"<p>@@B{k}@@</p>", b)
        return rendered

    # ---- sections ----
    def section(self, sec: dict, subs: list[dict], n_part: int) -> str:
        cls, sid, title = sec["classes"], sec["id"], sec["title"]
        short = esc(sec.get("short", title))
        if "lede" in cls:
            return (f'<section class="lede" id="{sid}"><div class="col"><h2 class="lede-h">{inline(title)}</h2>'
                    f'{self.body(sec["body"])}@@SUMMARY@@</div></section>')
        if "part" in cls:
            no = ROMAN[n_part - 1]
            head = f'<div class="part-k">Part {no}</div><h2 class="sec-h" data-toc data-no="{no}" data-short="{short}">{inline(title)}</h2>'
        else:
            head = f'<h2 class="sec-h" data-toc data-short="{short}">{inline(title)}</h2>'
        kind = "part" if "part" in cls else "appendix" if "appendix" in cls else "plain"
        refs = " references" if "references" in cls else ""
        html_ = self.body(sec["body"])
        if refs:
            k = iter(range(1, 1000))
            html_ = re.sub(r"<li>", lambda _: f'<li id="ref-{next(k)}">', html_)
        inner = [f'<div class="col">{head}{html_}</div>']
        for j, sub in enumerate(subs):
            label, no = "", ""
            if "insight" in sub["classes"] or "question" in sub["classes"]:
                self.questions.append(sub)
                n = len(self.questions)
                no = str(n) if "insight" in sub["classes"] else f"Q{n}"
                label = f'<div class="qlabel">{"Insight " + no if "insight" in sub["classes"] else no}</div>'
            elif kind == "appendix":
                no = chr(ord("A") + j)
                label = f'<div class="qlabel">Appendix {no}</div>'
            head = f'{label}<h2 class="sub-h" data-no="{no}">{inline(sub["title"])}</h2>'
            inner.append(f'<section class="q" id="{sub["id"]}"><div class="col">{head}{self.body(sub["body"])}</div></section>')
        return f'<section class="part-sec {kind}{refs}" id="{sid}">\n' + "\n".join(inner) + "\n</section>"

    def build_body(self, files: list[Path]) -> str:
        parts, n_part = [], 0
        for path in files:
            chunks = split_sections(path.read_text())
            i = 0
            while i < len(chunks):
                sec, subs = chunks[i], []
                i += 1
                while i < len(chunks) and chunks[i]["level"] == 2:
                    subs.append(chunks[i])
                    i += 1
                n_part += "part" in sec["classes"]
                parts.append(self.section(sec, subs, n_part))
        rows = "".join(f'<li><a href="#{q["id"]}">{inline(q["title"])}</a><span>{inline(q.get("short", ""))}</span></li>' for q in self.questions)
        return "\n\n".join(parts).replace("@@SUMMARY@@", f'<ol class="qindex">{rows}</ol>')


# ---- masthead pieces ----
_LOGO_UID = iter(range(1, 10_000))


def inline_svg(path: Path, label: str, recolor: str | None) -> str:
    """Inline an SVG logo: brand fill -> currentColor, ids made unique per copy."""
    svg, uid = path.read_text().strip(), next(_LOGO_UID)
    if recolor:
        svg = svg.replace(f'fill="{recolor}"', 'fill="currentColor"')
    svg = re.sub(r'id="([^"]+)"', rf'id="\1-{uid}"', svg)
    svg = re.sub(r"url\(#([^)]+)\)", rf"url(#\1-{uid})", svg)
    return svg.replace("<svg ", f'<svg role="img" aria-label="{esc(label)}" ', 1)


def logo(meta: dict, key: str, full: bool) -> str:
    spec = meta["logos"][key]
    path = ROOT / spec["file"]
    if path.exists():
        mark = (inline_svg(path, spec["name"], spec.get("recolor")) if path.suffix == ".svg"
                else f'<img src="data:image/{path.suffix[1:]};base64,{base64.b64encode(path.read_bytes()).decode()}" alt="{esc(spec["name"])}">')
    else:
        name = re.sub(r"^(BioMed)(IA)$", r"\1<i>\2</i>", esc(spec["name"]))
        mark = f"<b>{name}</b>" + (f'<small>{esc(spec["line"])}</small>' if full else "")
    tag = f'a href="{esc(spec["url"])}"' if full else "span"
    return f'<{tag} class="wm wm-{key}">{mark}</{tag.split()[0]}>'


def authors_html(meta: dict) -> tuple[str, str]:
    star = "*" if meta.get("equal_contribution") else ""
    auth = "".join(f'<span>{esc(a["name"])}<sup class="af">{",".join(map(str, a["affils"]))}{star}</sup></span>' for a in meta["authors"])
    aff = "".join(f'<span><sup class="af">{i}</sup>{esc(t)}</span>' for i, t in enumerate(meta["affiliations"], 1))
    if star:
        aff += '<span class="note">* Equal contribution</span>'
    return auth, aff


def links_html(meta: dict) -> str:
    out = []
    for i, l in enumerate(meta["links"]):
        icon = f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">{ICONS.get(l.get("icon"), "")}</svg>'
        attrs = f'href="{esc(l["url"])}"' if l["url"] else 'href="#" aria-disabled="true" title="Coming soon"'
        out.append(f'<a class="btn{"" if i == 0 else " ghost"}" {attrs}>{icon}{esc(l["label"])}</a>')
    return "".join(out)


def bibtex(meta: dict) -> str:
    when = datetime.strptime(meta["date"], "%d %B %Y") if meta.get("date") else datetime.now()
    names = " and ".join(f'{a["name"].split()[-1]}, {" ".join(a["name"].split()[:-1])}' for a in meta["authors"])
    rows = [("title", "{" + meta["title"] + "}"), ("author", names), ("year", str(when.year)),
            ("howpublished", f'{meta["venue"]}, MBZUAI')]
    if meta["bibtex"].get("url"):
        rows.append(("url", meta["bibtex"]["url"]))
    body = ",\n".join(f"  {k:<12} = {{{v}}}" for k, v in rows)
    month = f',\n  month        = {when.strftime("%b").lower()}' if meta.get("date") else ""
    return f'@misc{{{meta["bibtex"]["key"]},\n{body}{month}\n}}'


def fill(template: str, values: dict) -> str:
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values[m[1]], template)


def build() -> Path:
    meta = yaml.safe_load((CONTENT / "meta.yaml").read_text())
    body = Builder(meta).build_body(sorted(CONTENT.glob("[0-9]*.md")))
    auth, aff = authors_html(meta)
    values = {
        "title": esc(meta["title"]), "description": esc(meta["description"]),
        "subtitle": esc(meta["subtitle"]), "venue": esc(meta["venue"]), "date": esc(meta.get("date") or ""),
        "venue_date": esc(" · ".join(x for x in (meta["venue"], meta.get("date")) if x)),
        "year": meta["date"].split()[-1] if meta.get("date") else str(datetime.now().year), "authors": auth, "affiliations": aff, "links": links_html(meta),
    }
    logos = lambda: {f"logo_{k}{sfx}": logo(meta, k, full)
                     for k in meta["logos"] for sfx, full in (("", False), ("_full", True))}
    values |= {"masthead": fill((SRC / "masthead.html").read_text(), values | logos()),
               "footer": fill((SRC / "footer.html").read_text(), values | logos()),  # fresh copies: inlined SVG ids stay unique
               "body": body, "blog_css": (SRC / "blog.css").read_text(),
               "figures_js": (SRC / "figures.js").read_text(), "page_js": (SRC / "page.js").read_text()}
    OUT.write_text(fill((SRC / "page.html").read_text(), values))
    return OUT


def write_preview(page: Path, dest: Path) -> None:
    """Same page without <html>/<head>/<body> wrappers (claude.ai artifact pages add their own)."""
    s = page.read_text()
    head = re.sub(r'<meta charset[^>]*>\s*|<meta name="viewport"[^>]*>\s*', "", s[s.index("<head>") + 6 : s.index("</head>")])
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(head.strip() + "\n" + s[s.index("<body>") + 6 : s.index("</body>")].strip() + "\n")


def commit_pages(page: Path, branch: str = "gh-pages") -> str:
    """Commit index.html, assets/ and .nojekyll to `branch` (site at its root) using git plumbing.

    Nothing is checked out and the working tree and index are untouched. Push the branch and set
    GitHub Pages to deploy from it (root folder).
    """
    git = lambda *a, inp=None: subprocess.run(["git", *a], input=inp, capture_output=True, text=True, check=True, cwd=page.parent).stdout.strip()
    blob = lambda path=None, data="": git("hash-object", "-w", str(path)) if path else git("hash-object", "-w", "--stdin", inp=data)
    entries = [f"100644 blob {blob(page)}\tindex.html", f"100644 blob {blob(data='')}\t.nojekyll"]
    assets = sorted(p for p in (ROOT / "assets").glob("*") if p.is_file())
    if assets:
        sub = git("mktree", inp="".join(f"100644 blob {blob(a)}\t{a.name}\n" for a in assets))
        entries.append(f"040000 tree {sub}\tassets")
    tree = git("mktree", inp="\n".join(entries) + "\n")
    try:
        parent = git("rev-parse", "--verify", "-q", f"refs/heads/{branch}")
    except subprocess.CalledProcessError:
        parent = ""
    if parent and git("rev-parse", f"{parent}^{{tree}}") == tree:
        return parent  # site unchanged
    source = git("rev-parse", "--short", "HEAD")
    commit = git("commit-tree", tree, *(["-p", parent] if parent else []), "-m", f"Build page from {source}")
    git("update-ref", f"refs/heads/{branch}", commit)
    return commit


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preview", type=Path, help="also write a body-only copy here")
    ap.add_argument("--pages", action="store_true", help="also commit the built site to the local gh-pages branch")
    args = ap.parse_args()
    out = build()
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")
    if args.preview:
        write_preview(out, args.preview)
        print(f"wrote {args.preview}")
    if args.pages:
        print(f"gh-pages at {commit_pages(out)[:7]}")
