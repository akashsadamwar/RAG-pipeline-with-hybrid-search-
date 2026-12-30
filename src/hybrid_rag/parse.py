"""Turn a file into titled chunks with Unstructured."""

import os
import re
import sys
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("UNSTRUCTURED_DISABLE_NOTICE", "1")
if sys.platform == "win32":
    # In Git Bash, importing python-magic loads Git's own libmagic and never returns. Unstructured
    # works without it and goes by the file extension, the only thing we need.
    sys.modules["magic"] = None

from unstructured.chunking.title import chunk_by_title  # noqa: E402
from unstructured.documents.elements import Element, Table, Title  # noqa: E402
from unstructured.partition.auto import partition  # noqa: E402
from unstructured.partition.md import partition_md  # noqa: E402

SUFFIXES = {".md", ".html", ".htm", ".docx", ".pdf", ".txt"}

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
FRONT_MATTER_TITLE = re.compile(r"^title:\s*(.+?)\s*$", re.MULTILINE)
HUGO_SHORTCODE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.DOTALL)
HEADING_ATTRIBUTES = re.compile(r"""\{:?(?:\s*(?:[.#][\w-]+|[\w-]+=(?:"[^"]*"|'[^']*')))+\s*\}""")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


@dataclass(frozen=True)
class Chunk:
    heading_path: str  # document title, then headings, joined by " > "
    content: str

    @property
    def search_text(self) -> str:
        """What gets embedded. Matches the generated search_text column that BM25 indexes."""
        return f"{self.heading_path}\n{self.content}"


@dataclass(frozen=True)
class ParsedDocument:
    title: str
    chunks: list[Chunk]


def parse(path: Path, max_chars: int) -> ParsedDocument:
    title = None
    if path.suffix.lower() == ".md":
        text = path.read_text(encoding="utf-8")
        if match := FRONT_MATTER.match(text):
            text = text[match.end() :]
            if found := FRONT_MATTER_TITLE.search(match.group(1)):
                title = found.group(1).strip("\"'")
        for markup in (HUGO_SHORTCODE, HTML_COMMENT, HEADING_ATTRIBUTES):
            text = markup.sub("", text)
        elements = partition_md(text=text) if text.strip() else []
    else:
        elements = partition(filename=str(path))

    if title is None:
        title = next((e.text for e in elements if isinstance(e, Title)), path.stem)
    return ParsedDocument(title, _chunk(elements, title, max_chars))


def _chunk(elements: list[Element], title: str, max_chars: int) -> list[Chunk]:
    by_id = {e.id: e for e in elements}
    chunks = chunk_by_title(
        elements,
        max_characters=max_chars,
        new_after_n_chars=int(max_chars * 0.8),
        combine_text_under_n_chars=max_chars // 5,
    )
    result = []
    for chunk in chunks:
        parts = chunk.metadata.orig_elements or [chunk]
        content = _table_text(chunk) if isinstance(chunk, Table) else chunk.text
        if any(not isinstance(p, Title) for p in parts) and content.strip():
            headings = _shared_headings(parts, by_id)
            path = headings if headings[:1] == [title] else [title, *headings]
            result.append(Chunk(" > ".join(path), content.strip()))
    return result


def _shared_headings(parts: list[Element], by_id: dict[str, Element]) -> list[str]:
    """Headings above every body element in the chunk, outermost first."""
    paths = [_headings(p, by_id) for p in parts if not isinstance(p, Title)]
    shared = []
    for level in zip(*paths, strict=False):
        if len(set(level)) > 1:
            break
        shared.append(level[0])
    return shared


def _headings(element: Element, by_id: dict[str, Element]) -> list[str]:
    path: list[str] = []
    seen = set()
    parent = by_id.get(element.metadata.parent_id or "")
    while parent is not None and parent.id not in seen:
        seen.add(parent.id)
        if isinstance(parent, Title):
            path.append(parent.text)
        parent = by_id.get(parent.metadata.parent_id or "")
    return path[::-1]


class _Rows(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th") and self.rows:
            self.rows[-1].append("")

    def handle_data(self, data):
        if self.rows and self.rows[-1]:
            self.rows[-1][-1] += data


def _table_text(table: Element) -> str:
    """Keep cell boundaries, which Unstructured's plain table text drops."""
    parser = _Rows()
    parser.feed(table.metadata.text_as_html or "")
    rows = [" | ".join(" ".join(cell.split()) for cell in row) for row in parser.rows if any(row)]
    return "\n".join(rows) or table.text
