"""Build Phil's manual source checklist from the web links embedded in a PDF."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from html import escape
from pathlib import Path
import re
from string import Template
from urllib.parse import urlsplit

try:
    import fitz  # PyMuPDF
except ImportError as error:
    raise SystemExit('Install the PDF reader with: python -m pip install "PyMuPDF>=1.23.6"') from error


def reference_locations(document):
    """Locate numbered references in biblatex, hyperref/BibTeX and the Adélie TeX."""
    refs = []
    sections = []
    for name, dest in document.resolve_names().items():
        page = dest.get("page", -1)
        point = dest.get("to")
        if not 0 <= page < len(document) or not isinstance(point, (tuple, list)):
            continue
        y = (fitz.Point(*point) * document[page].transformation_matrix).y
        position = (page, y)
        if name.startswith("cite.") or re.fullmatch(r"ref\d+", name):
            refs.append((position, name))
        elif re.match(r"^(sub)*section[.*]", name):
            sections.append(position)
    return sorted(refs), sorted(sections)


def source_snippet(page, top, bottom):
    """Read the printed source beside the destination, including the work's title."""
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            words = "".join(s["text"] for s in line["spans"]).strip()
            y = (line["bbox"][1] + line["bbox"][3]) / 2
            if top - 2 <= y < bottom and words and not re.fullmatch(r"\d+", words):
                lines.append((line["bbox"][1], line["bbox"][0], words))
    text = " ".join(s for _, _, s in sorted(lines))
    text = re.split(r"https?\s*:\s*/\s*/|\bURL:", text, maxsplit=1, flags=re.I)[0]
    return re.sub(r"\s+", " ", text).strip()


def web_links(document):
    refs, sections = reference_locations(document)
    starts = [position for position, _ in refs]
    boundaries = sorted(starts + sections)
    titles = {}
    for index, (position, name) in enumerate(refs, 1):
        p, y = position
        stop = bisect_right(boundaries, position)
        bottom = document[p].rect.height
        if stop < len(boundaries) and boundaries[stop][0] == p:
            bottom = boundaries[stop][1] - 2
        snippet = source_snippet(document[p], y, min(bottom, y + 90))
        number = re.match(r"^\s*\[(\d+)\]|^\s*(\d+)\.\s", snippet)
        label = (next(value for value in number.groups() if value) if number
                 else name[3:] if name.startswith("ref") else str(index))
        snippet = re.sub(r"^(?:\[\d+\]|\d+\.)\s*", "", snippet)
        titles[position] = f"[{label}] {snippet}".strip()

    records = defaultdict(lambda: {"pages": set(), "sources": [], "labels": []})
    for p, page in enumerate(document):
        words = page.get_text("words")
        for link in page.get_links():
            url = link.get("uri", "")
            if urlsplit(url).scheme.lower() not in ("https", "http"):
                continue
            record = records[url]
            record["pages"].add(p + 1)
            rect = link["from"]
            pos = (p, (rect.y0 + rect.y1) / 2)
            stop = bisect_right(boundaries, pos)
            source = titles.get(boundaries[stop-1]) if stop else None
            if source and source not in record["sources"]:
                record["sources"].append(source)
            label_words = [w[4] for w in words
                           if rect.contains(fitz.Point((w[0]+w[2])/2, (w[1]+w[3])/2))]
            label = " ".join(label_words).strip()
            if label and label not in record["labels"]:
                record["labels"].append(label)
    return records


def write_checklist(document, output):
    title = document.metadata.get("title") or Path(document.name).stem
    records = web_links(document)
    rows = []
    for url, info in records.items():
        pages = ", ".join(str(p) for p in sorted(info["pages"]))
        label = " · ".join(info["sources"]) or " ".join(info["labels"]) or url
        rows.append(f'<li><input type="checkbox" aria-label="Checked {escape(label, quote=True)}">'
                    f'<div><a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">'
                    f'{escape(label)}</a><small>PDF p. {pages}</small>'
                    f'<small>{escape(url)}</small></div></li>')
    html = """<!doctype html>
<html lang="en-GB"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Source link checklist</title><style>
:root{color-scheme:light dark}body{font:1rem/1.5 system-ui,sans-serif;max-width:58rem;margin:2rem auto;padding:0 1rem}
h1{font-size:1.45rem}ul{list-style:none;padding:0}li{display:flex;align-items:start;gap:.8rem;padding:.7rem 0;border-bottom:1px solid #8888}
input{margin-top:.4rem}button{font:inherit;margin:.2rem .3rem .2rem 0}a,small{overflow-wrap:anywhere}small{display:block}a:visited{color:#9869b6}
</style><h1>Source links · ${title}</h1>
<p>Open each link and check that it works and points to the intended work, passage or recording. Tick it after checking. PDF page numbers count from the cover.</p>
<p><button id="all">Open all links</button><button id="unchecked">Open unchecked</button><button id="reset">Reset checkboxes</button></p>
<p aria-live="polite">Checked <span id="count">0</span> of ${total} links</p>
<ul>${rows}</ul>
<script>
const items = Array.from(document.querySelectorAll('li'));
function tick(item) { return item.querySelector('input'); }
function update() { document.querySelector('#count').textContent = items.filter(item => tick(item).checked).length; }
function openLinks(selection) { selection.forEach(item => window.open(item.querySelector('a').href, '_blank', 'noopener,noreferrer')); }
document.querySelector('#all').onclick = () => openLinks(items);
document.querySelector('#unchecked').onclick = () => openLinks(items.filter(item => !tick(item).checked));
document.querySelector('#reset').onclick = () => { items.forEach(item => { tick(item).checked=false; }); update(); };
document.addEventListener('change', update); update();
</script></html>"""
    output.write_text(Template(html).substitute(title=escape(title), total=len(rows),
                                               rows="\n".join(rows)), encoding="utf-8")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="defaults to verify-links.html beside the PDF")
    args = parser.parse_args()
    output = args.output or args.pdf.with_name("verify-links.html")
    if output.suffix.lower() not in (".htm", ".html"):
        parser.error("choose an .html output file")
    with fitz.open(args.pdf) as pdf:
        total = write_checklist(pdf, output)
    print(f"{total} distinct web links in {output}")
