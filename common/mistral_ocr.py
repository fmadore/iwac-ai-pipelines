"""Shared Mistral Document AI (OCR) plumbing.

Two pipelines now send PDFs to Mistral's dedicated OCR endpoint — the newspaper
scans in ``AI_ocr_extraction`` and the scholarly publications in
``AI_publication_extraction`` — so the Markdown normalisation, the upload and
cleanup, the served-model check, and the oversized-file split live here rather
than being copied between them.

What the two pipelines do *not* share is what they keep. A newspaper page's
running head is furniture; a journal article's page foot is where the footnotes
are. That decision stays in the caller: this module hands back typed blocks and
offers :func:`classify_blocks` to label them, but never silently drops text.

The model id is **pinned**. ``mistral-ocr-latest`` currently resolves to 4.1,
but it is a rolling alias — and whatever ran is what ``03`` stamps into an
``iwac:ocrModel`` annotation. The same reasoning retired ``gemini-flash-latest``
as an annotation key; see ``iwac_config`` for that history.
"""

from __future__ import annotations

import html
import io
import json
import logging
import re
from dataclasses import dataclass, field
from html.entities import html5
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from common.llm_registry import check_served_model
from common.rate_limiter import RateLimiter, QuotaExhaustedError, is_mistral_quota_exhausted
from common.retry import retry_with_backoff

LOGGER = logging.getLogger(__name__)

#: Pinned OCR release. ``mistral-ocr-latest`` aliases to this today; the alias
#: is deliberately not used, because a run that cannot name its model cannot be
#: cited. Verified against ``client.models.list()`` on 2026-08-18.
MISTRAL_OCR_MODEL = "mistral-ocr-4-1"

#: Hard API limits. A file over the size cap is rejected outright, so
#: :class:`MistralOcrClient` splits it by page range rather than failing.
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_PAGES_PER_DOCUMENT = 1000

#: Safety margin for the split: pypdf's per-part overhead is small but real, and
#: a part that comes back over the cap costs a whole round trip to discover.
SPLIT_TARGET_BYTES = 45 * 1024 * 1024

#: The structural labels OCR 4+ assigns to blocks. Declared so an unexpected
#: label from a future release is visible as such instead of silently joining
#: the body text.
BLOCK_LABELS = frozenset({
    "text", "title", "list", "table", "image", "equation", "caption",
    "code", "references", "aside_text", "header", "footer", "signature",
})

#: Labels whose content is prose the archive wants, in reading order.
BODY_LABELS = frozenset({
    "text", "title", "list", "table", "equation", "caption", "code", "signature",
})

#: Labels that carry scholarly apparatus — footnotes and bibliography. On this
#: corpus footnotes come back as ``footer``, not ``aside_text`` (measured on a
#: 33-page Cahiers du CERLESHS article: 0 ``aside_text``, 53 substantive
#: ``footer`` blocks totalling 7,388 characters), which is why ``footer`` needs
#: the page-furniture test below rather than a blanket drop.
APPARATUS_LABELS = frozenset({"references", "aside_text"})

# HTTP statuses worth retrying (transient rate limit / server errors).
TRANSIENT_STATUS = {429, 500, 502, 503, 504}

#: What every OCR request asks for, direct or batched, so the two paths cannot
#: drift apart: a batch run must produce what a direct run would.
OCR_REQUEST_OPTIONS: Dict[str, Any] = {
    "include_blocks": True,      # OCR 4+: paragraph-level structure
    "table_format": "html",      # tables survive as markup, not soup
    "extract_header": True,
    "extract_footer": True,
    # OCR 4.1: every block carries average/minimum content confidence and a
    # confidence in its own label; every page its average and minimum. Verified
    # live 2026-12-09 — the SDK accepts "block" since 3.x, and no word-level
    # array comes back with it.
    "confidence_scores_granularity": "block",
}

#: Confidence fields kept from a block or a page. Anything else the API adds
#: (the per-word array, under another granularity) is not carried along.
BLOCK_CONFIDENCE_KEYS = (
    "average_content_confidence_score",
    "minimum_content_confidence_score",
    "block_type_confidence_score",
)
PAGE_CONFIDENCE_KEYS = ("average_page_confidence_score", "minimum_page_confidence_score")

#: List price of the OCR endpoint, USD per 1,000 pages (mistral.ai/pricing,
#: checked 2026-11-26). The Batch API bills half.
PRICE_PER_1000_PAGES = 4.0
BATCH_PRICE_PER_1000_PAGES = 2.0

#: HTTP deadline for one Mistral request (upload, signed URL, OCR). A part can
#: run to the API's page limit, so the deadline is generous; the point is that it
#: is finite, as for the Gemini and Claude clients.
OCR_REQUEST_TIMEOUT_SECONDS = 1800.0

#: Batch job states after which nothing more will happen.
BATCH_TERMINAL_STATUSES = frozenset({"SUCCESS", "FAILED", "TIMEOUT_EXCEEDED", "CANCELLED"})


# --- Markdown -> plain text normalisation ---------------------------------
# Mistral OCR returns Markdown (headings, emphasis, tables, and image
# placeholders such as ``![img-0.jpeg](img-0.jpeg)``). For an archival
# full-text field consumed by search / NER / embeddings, that formatting is
# noise, so we strip the syntax while preserving the underlying text.

_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")          # ![alt](url)  -> removed
_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")        # [text](url)  -> text
_BOLD_RE = re.compile(r"(\*\*|__)(.+?)\1")             # **t** / __t__ -> t
_ITALIC_RE = re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])")  # *t* -> t
_CODE_RE = re.compile(r"`([^`]+)`")                    # `t`          -> t
_HEADER_RE = re.compile(r"^\s{0,3}#{1,6}\s+")          # ## Heading   -> Heading
_HR_RE = re.compile(r"^\s*([-*_])\1{2,}\s*$")          # --- *** ___  -> removed
_BLOCKQUOTE_RE = re.compile(r"^\s{0,3}>\s?")           # > quote      -> quote
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)*\|?\s*$")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")

# HTML tables (``table_format="html"``) reach the plain-text path as markup.
_HTML_ROW_END_RE = re.compile(r"</(?:tr|thead|tbody|caption|table)\s*>", re.I)
_HTML_CELL_END_RE = re.compile(r"</(?:td|th)\s*>", re.I)
_HTML_BREAK_RE = re.compile(r"<br\s*/?>|</(?:p|div|li)\s*>", re.I)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

#: An HTML entity, semicolon included. Without that condition the ``&copy`` in
#: a printed ``?id=1&copy=2`` would become ``©``.
_ENTITY_RE = re.compile(r"&(?:#\d+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);")

#: Where a table stood in the page: ``[tbl-0.html](tbl-0.html)``. See
#: :func:`inline_tables`.
_TABLE_REF_RE = re.compile(r"\[(tbl-\d+\.\w+)\]\(\1\)")

# Mistral OCR sometimes renders footnote superscripts / math as inline LaTeX
# (e.g. ``$^{7}$``, ``XX$^{e}$``, ``$_{2}$``). Convert these to Unicode
# super/subscripts so they match the document's other footnote markers
# (¹ ² ³ …). Only ``$…$`` spans containing \, ^ or _ are treated as math, so
# literal text (and stray dollar signs) is left untouched.
_AUTOLINK_RE = re.compile(r"<(https?://[^>\s]+)>")          # <https://x> -> https://x
_INLINE_MATH_RE = re.compile(r"\$([^$\n]*[\\^_][^$\n]*)\$")
_SUP_MAP = str.maketrans("0123456789e+-()n", "⁰¹²³⁴⁵⁶⁷⁸⁹ᵉ⁺⁻⁽⁾ⁿ")
_SUB_MAP = str.maketrans("0123456789+-()", "₀₁₂₃₄₅₆₇₈₉₊₋₍₎")


def _delatex(match: "re.Match[str]") -> str:
    """Render an inline-LaTeX span (``$…$`` content) as readable plain text."""
    inner = match.group(1)
    inner = re.sub(r"\^\{([^}]*)\}", lambda m: m.group(1).translate(_SUP_MAP), inner)
    inner = re.sub(r"_\{([^}]*)\}", lambda m: m.group(1).translate(_SUB_MAP), inner)
    inner = re.sub(r"\\[a-zA-Z]+\s*", "", inner)            # drop \mathrm, \text, …
    return inner.replace("^", "").replace("_", "").replace("{", "").replace("}", "")


def _html_table_to_text(fragment: str) -> str:
    """Flatten an HTML table to tab-separated rows, one row per line.

    A tab only ever separates two cells: whitespace inside a cell, line breaks
    included, becomes one space. An empty cell keeps its place, so a table
    whose first column has no heading still lines up.
    """
    text = _HTML_BREAK_RE.sub(" ", re.sub(r"\s+", " ", fragment))
    text = _HTML_CELL_END_RE.sub("\t", text)
    text = _HTML_ROW_END_RE.sub("\n", text)
    text = _HTML_TAG_RE.sub("", text)
    rows = ["\t".join(" ".join(cell.split()) for cell in line.split("\t")) for line in text.split("\n")]
    return "\n".join(row.rstrip("\t") for row in rows if row.strip())


def _entity_to_text(match: "re.Match[str]") -> str:
    """One HTML entity as the character it stands for; any space as a plain one."""
    entity = match.group(0)
    char = html.unescape(entity) if entity[1] == "#" else html5.get(entity[1:], entity)
    return " " if char.isspace() else char


def inline_tables(page: Dict[str, Any]) -> List[str]:
    """Put a page's tables back where the endpoint left a reference to them.

    With ``table_format`` set, a table is not in the page's Markdown: only
    ``[tbl-0.html](tbl-0.html)`` is, and the markup is in ``page["tables"]``.
    Read as an ordinary link, that reference left the words ``tbl-0.html`` in
    the text and lost the table.

    Changes *page* in place, Markdown and blocks alike. Returns the references
    no table answers; they are removed from the text, so the caller has to
    report them.
    """
    contents = {str(table.get("id")): table.get("content") or "" for table in page.get("tables") or []}
    missing: List[str] = []

    def table_for(match: "re.Match[str]") -> str:
        table = contents.get(match.group(1))
        if table:
            return f"\n\n{table}\n\n"
        if match.group(1) not in missing:
            missing.append(match.group(1))
        return ""

    for holder, key in [(page, "markdown"), *((block, "content") for block in page.get("blocks") or [])]:
        if holder.get(key):
            holder[key] = _TABLE_REF_RE.sub(table_for, holder[key]).strip()
    return missing


def whole_page_markdown(page: Dict[str, Any]) -> str:
    """A page's Markdown between its header and footer, which are returned apart."""
    parts = ((page.get(key) or "").strip() for key in ("header", "markdown", "footer"))
    return "\n\n".join(part for part in parts if part)


def markdown_to_plain_text(md: str) -> str:
    """Convert Mistral OCR Markdown to clean plain text.

    Strips headings, emphasis, inline code, links, horizontal rules and image
    placeholders; flattens Markdown *and* HTML tables to tab-separated rows.
    The result matches the plain-text convention used by the Gemini OCR path,
    which the project standardises on for ``bibo:content``.
    """
    if not md:
        return ""

    if "<table" in md.lower():
        md = re.sub(
            r"<table.*?</table\s*>",
            lambda m: _html_table_to_text(m.group(0)),
            md,
            flags=re.I | re.S,
        )

    out_lines: List[str] = []
    in_code_fence = False
    for raw_line in md.splitlines():
        line = raw_line

        # Fenced code blocks (```): drop the fences, keep the inner text.
        if line.lstrip().startswith("```"):
            in_code_fence = not in_code_fence
            continue

        # Drop horizontal rules and Markdown table separator rows.
        if _HR_RE.match(line) or _TABLE_SEP_RE.match(line):
            continue

        # Strip heading and blockquote markers (keep the text).
        line = _HEADER_RE.sub("", line)
        line = _BLOCKQUOTE_RE.sub("", line)

        # Table content row -> tab-separated cells.
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            cells = [c.strip() for c in stripped[1:-1].split("|")]
            line = "\t".join(cells)

        out_lines.append(line)

    text = "\n".join(out_lines)

    # Inline elements (images first, so links don't eat the alt text of ![]()).
    text = _IMG_RE.sub("", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _BOLD_RE.sub(r"\2", text)
    text = _ITALIC_RE.sub(r"\1", text)
    text = _CODE_RE.sub(r"\1", text)
    text = _AUTOLINK_RE.sub(r"\1", text)   # unwrap <https://…> autolinks
    text = _INLINE_MATH_RE.sub(_delatex, text)  # $^{7}$ -> ⁷, XX$^{e}$ -> XXᵉ
    text = _ENTITY_RE.sub(_entity_to_text, text)  # last: a decoded < or | is text, not markup

    # Normalise whitespace: trim trailing spaces, collapse 3+ blank lines.
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = _MULTI_BLANK_RE.sub("\n\n", text)

    # A leading tab is the empty first cell of a table; every other space goes.
    return text.rstrip().lstrip(" \n\xa0")


# --- Block classification --------------------------------------------------

#: A Roman numeral up to 89, as front matter is numbered. The grammar and the
#: single case are what tell one from a word: any mix of the letters i, v, x,
#: l, c, d and m also matches "Id." (idem), the shortest French footnote, and
#: "Dim." and "Dix".
_ROMAN = r"(?=[ivxl])(?:xl|l?x{0,3})(?:ix|iv|v?i{0,3})"
_FOLIO_DECORATION = r"[\s\-–—\[\]()|.,·*]*"

#: A page number, with or without decoration: ``12``, ``- 12 -``, ``[iv]``.
_PAGE_NUMBER_RE = re.compile(
    rf"^{_FOLIO_DECORATION}(?:\d{{1,5}}|{_ROMAN}|{_ROMAN.upper()}){_FOLIO_DECORATION}$"
)

#: A note that only says "same source as above", with or without its number.
#: It comes back word for word from page to page, as a running head does.
_REPEATED_NOTE_RE = re.compile(
    r"^\W*[\d⁰¹²³⁴-⁹]*\W*(?:id|idem|ibid|ibidem|(?:op|loc|art)\W+cit)\W*$", re.I
)


def is_page_number(text: str) -> bool:
    """True when a header/footer holds nothing but a folio number."""
    stripped = (text or "").strip()
    return bool(stripped) and bool(_PAGE_NUMBER_RE.match(stripped))


#: A running head is a title or a byline; a footnote is a sentence or a
#: citation. Text longer than this is never treated as furniture — a long
#: string repeating across pages is likelier a block quote than a running head,
#: and keeping it costs a little noise where dropping it costs content.
MAX_RUNNING_HEAD_CHARS = 120


def _normalise_for_repeat(text: str) -> str:
    """Fold a running head to a comparable key (case and punctuation removed).

    Digits are deliberately **kept**. Folding them would let "Titre — 12" and
    "Titre — 13" match, which is the one thing this comparison cannot do — but
    it would equally collapse "Ibid., p. 12" and "Ibid., p. 45" onto a single
    key, and a thesis whose notes share that boilerplate would have them
    deleted as furniture. The two failure modes are not symmetrical: an
    unmatched running head survives into the text as a stray title line, while
    a matched footnote is gone. Folio numbers, the case this would have caught,
    are already excluded by :func:`is_page_number` before the comparison.
    """
    return re.sub(r"\W+", " ", (text or "").lower()).strip()


def find_running_furniture(
    pages: Sequence[Dict[str, Any]],
    *,
    min_share: float = 0.3,
    min_pages: int = 3,
    max_chars: int = MAX_RUNNING_HEAD_CHARS,
) -> set:
    """Identify header/footer text that repeats across the document.

    A running head is the same string on page after page; a footnote is unique
    to its page. So repetition — not position — is what separates furniture
    from apparatus. The exception is a note such as "Ibid.", which repeats and
    is apparatus all the same.

    Only text shorter than *max_chars* is eligible, which is what keeps a
    numbered footnote out of this test even when digit-folding makes several of
    them look alike.

    Returns the set of normalised keys seen on at least *min_share* of pages
    (and at least *min_pages* pages, so a three-page extract is not pruned on
    the strength of two coincidences).
    """
    total = len(pages)
    if total < min_pages:
        return set()

    counts: Dict[str, int] = {}
    for page in pages:
        seen_here = set()
        for block in page.get("blocks") or []:
            if block.get("type") not in {"header", "footer"}:
                continue
            content = (block.get("content") or "").strip()
            if not content or len(content) > max_chars or is_page_number(content):
                continue
            if _REPEATED_NOTE_RE.match(content):
                continue
            seen_here.add(_normalise_for_repeat(content))
        for key in seen_here:
            counts[key] = counts.get(key, 0) + 1

    threshold = max(min_pages, int(total * min_share))
    return {key for key, n in counts.items() if n >= threshold and key}


@dataclass
class ClassifiedBlock:
    """One OCR block with the role this pipeline assigns it."""

    page_index: int
    type: str
    content: str
    #: ``body`` (prose), ``apparatus`` (footnotes / bibliography) or
    #: ``furniture`` (running heads, folio numbers) — dropped from the text but
    #: kept in the sidecar so the decision stays auditable.
    role: str
    bbox: Optional[Dict[str, int]] = None
    #: The block's :data:`BLOCK_CONFIDENCE_KEYS`, when the response carried them.
    confidence: Optional[Dict[str, float]] = None

    @property
    def is_kept(self) -> bool:
        return self.role != "furniture"


def classify_blocks(
    pages: Sequence[Dict[str, Any]],
    *,
    keep_first_page_furniture: bool = True,
) -> List[ClassifiedBlock]:
    """Label every block ``body`` / ``apparatus`` / ``furniture``.

    ``header`` and ``footer`` are the only ambiguous labels, and they are
    resolved by evidence rather than by position:

    * a folio number is furniture,
    * text repeating across the document is a running head — furniture,
    * anything else in a page foot is apparatus (a footnote), because on
      scholarly PDFs that is overwhelmingly what it is.

    On page 1 the head and foot carry front matter — byline, journal citation,
    the ``*`` note on the title — so *keep_first_page_furniture* keeps them.
    """
    running = find_running_furniture(pages)
    out: List[ClassifiedBlock] = []

    for page in pages:
        index = page.get("index", 0)
        for block in page.get("blocks") or []:
            btype = block.get("type") or "text"
            content = block.get("content") or ""
            bbox = None
            if "top_left_x" in block:
                bbox = {
                    "top_left_x": block.get("top_left_x"),
                    "top_left_y": block.get("top_left_y"),
                    "bottom_right_x": block.get("bottom_right_x"),
                    "bottom_right_y": block.get("bottom_right_y"),
                }

            if btype in APPARATUS_LABELS:
                role = "apparatus"
            elif btype in {"header", "footer"}:
                first_page = index == 0 and keep_first_page_furniture
                if is_page_number(content):
                    role = "furniture"
                elif _normalise_for_repeat(content) in running:
                    role = "body" if first_page else "furniture"
                elif btype == "footer":
                    role = "apparatus"
                else:
                    role = "body" if first_page else "furniture"
            elif btype == "image":
                # An image block's "content" is a placeholder, not text.
                role = "furniture"
            else:
                role = "body"

            out.append(ClassifiedBlock(
                index, btype, content, role, bbox,
                confidence=confidence_fields(block.get("confidence_scores"), BLOCK_CONFIDENCE_KEYS),
            ))

    return out


def confidence_fields(scores: Optional[Dict[str, Any]], keys: Sequence[str]) -> Optional[Dict[str, float]]:
    """The named scores of a block or page, or None when the response has none."""
    if not scores:
        return None
    kept = {key: scores[key] for key in keys if scores.get(key) is not None}
    return kept or None


def low_confidence_pages(pages: Sequence[Dict[str, Any]], threshold: float) -> List[int]:
    """Page numbers (1-based, as the text's markers) whose average falls below *threshold*.

    The average, not the minimum: one smudged word drags a page's minimum
    below 0.5 on a clean synthetic page, so the minimum flags everything.
    """
    flagged = []
    for page in pages:
        scores = confidence_fields(page.get("confidence_scores"), PAGE_CONFIDENCE_KEYS) or {}
        average = scores.get("average_page_confidence_score")
        if average is not None and average < threshold:
            flagged.append(int(page.get("index", 0)) + 1)
    return flagged


def render_plain_text(
    blocks: Iterable[ClassifiedBlock], *, page_markers: bool = True
) -> str:
    """Join kept blocks into the plain text written to ``bibo:content``.

    Blocks arrive in reading order, so footnotes already trail the body of
    their own page and no reordering is needed. Page markers match the
    convention the Gemini OCR path established (``--- Page N ---``).
    """
    by_page: Dict[int, List[str]] = {}
    for block in blocks:
        if not block.is_kept:
            continue
        text = markdown_to_plain_text(block.content)
        if text:
            by_page.setdefault(block.page_index, []).append(text)

    if not by_page:
        return ""

    chunks: List[str] = []
    for position, index in enumerate(sorted(by_page), start=1):
        body = "\n\n".join(by_page[index])
        if position == 1 or not page_markers:
            chunks.append(body)
        else:
            chunks.append(f"\n\n--- Page {index + 1} ---\n\n{body}")
    return "".join(chunks).strip()


# --- Oversized documents ---------------------------------------------------


@dataclass
class PdfPart:
    """A page range of a source PDF, small enough to upload on its own."""

    data: bytes
    first_page_index: int
    page_count: int


def split_pdf_for_upload(
    pdf_path: Path, *, target_bytes: int = SPLIT_TARGET_BYTES
) -> List[PdfPart]:
    """Split a PDF into parts under the upload cap, preserving page indices.

    Returns a single whole-file part when the document already fits, so callers
    can treat every document the same way. Scanned theses in this collection run
    to 2.3 MB per page, so the parts can be a handful of pages each.
    """
    from pypdf import PdfReader, PdfWriter  # local import: pypdf is heavy

    size = pdf_path.stat().st_size
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)

    if size <= target_bytes and total_pages <= MAX_PAGES_PER_DOCUMENT:
        return [PdfPart(pdf_path.read_bytes(), 0, total_pages)]

    # Estimate how many pages fit, then verify each part and halve any that
    # still overshoot. Estimating first avoids re-serialising the document once
    # per page, which on a 276 MB scan is minutes of pure CPU.
    per_page = max(1, size // max(1, total_pages))
    step = max(1, min(int(target_bytes // per_page), MAX_PAGES_PER_DOCUMENT))

    def serialise(start: int, count: int) -> bytes:
        writer = PdfWriter()
        for offset in range(count):
            writer.add_page(reader.pages[start + offset])
        buf = io.BytesIO()
        writer.write(buf)
        return buf.getvalue()

    parts: List[PdfPart] = []
    start = 0
    while start < total_pages:
        count = min(step, total_pages - start)
        while True:
            data = serialise(start, count)
            if len(data) <= MAX_UPLOAD_BYTES or count == 1:
                break
            count = max(1, count // 2)
        if len(data) > MAX_UPLOAD_BYTES:
            LOGGER.warning(
                "%s page %d alone is %.1f MB — over the %d MB cap; sending anyway",
                pdf_path.name, start + 1, len(data) / 1e6, MAX_UPLOAD_BYTES // 1024 // 1024,
            )
        parts.append(PdfPart(data, start, count))
        start += count

    return parts


# --- The endpoint ----------------------------------------------------------


def status_code(error: Exception) -> Optional[int]:
    """Best-effort extraction of an HTTP status code from a Mistral SDK error.

    Mistral's ``SDKError`` exposes the response as ``raw_response`` (an
    httpx.Response), so the status lives at ``error.raw_response.status_code``
    rather than on a ``.code`` attribute.
    """
    resp = getattr(error, "raw_response", None)
    code = getattr(resp, "status_code", None)
    if code is None:
        code = getattr(error, "status_code", None)
    return code


@dataclass
class OcrResult:
    """One document's OCR output, already stitched across parts."""

    pages: List[Dict[str, Any]]
    model: str
    pages_processed: int = 0
    parts: int = 1
    warnings: List[str] = field(default_factory=list)
    #: What Mistral billed, summed from every part's ``usage_info``; None when
    #: a part reported nothing, so a cost estimate falls back to the page count.
    pages_billed: Optional[int] = None


class MistralOcrClient:
    """Wraps ``client.ocr.process`` with upload, retry, quota and splitting.

    Every request asks for structural blocks; what the caller keeps is its own
    business (see :func:`classify_blocks`).
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = MISTRAL_OCR_MODEL,
        requests_per_minute: Optional[int] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        from mistralai.client import Mistral  # local import: keeps CI import-light

        self.client = Mistral(api_key=api_key, timeout_ms=int(OCR_REQUEST_TIMEOUT_SECONDS * 1000))
        self.model = model
        self.logger = logger or LOGGER
        self.rate_limiter = RateLimiter(requests_per_minute, logger=self.logger)

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _is_retryable(error: Exception) -> bool:
        """Retry transient errors only; quota exhaustion is terminal."""
        from mistralai.client.errors import SDKError

        if is_mistral_quota_exhausted(error):
            return False
        if isinstance(error, SDKError):
            return status_code(error) in TRANSIENT_STATUS
        return True

    def _process_part(self, part: PdfPart, name: str) -> Tuple[List[Dict[str, Any]], Optional[int]]:
        """Upload one part and OCR it, returning raw page dicts and the pages billed.

        The uploaded file is named by id, as in a batch line: the endpoint takes
        a ``file`` chunk directly (verified live 2026-12-09), so no signed URL is
        fetched and none can expire between a retry and the next.

        Raises:
            QuotaExhaustedError: the account quota is dead — the batch should
                stop rather than burn retries on every remaining document.
            ServedModelMismatchError: another model answered than the one pinned.
        """
        from mistralai.client.errors import SDKError

        uploaded_id: Optional[str] = None

        @retry_with_backoff(max_retries=3, base_delay=5.0, is_retryable=self._is_retryable)
        def _run():
            nonlocal uploaded_id
            if uploaded_id is None:
                uploaded = self.client.files.upload(
                    file={"file_name": name, "content": part.data}, purpose="ocr",
                )
                if not uploaded or not uploaded.id:
                    raise RuntimeError("File upload returned no id")
                uploaded_id = uploaded.id

            self.rate_limiter.wait()
            response = self.client.ocr.process(
                model=self.model,
                document={"type": "file", "file_id": uploaded_id},
                **OCR_REQUEST_OPTIONS,
            )
            if not response.pages:
                raise RuntimeError("OCR response contained no pages")
            return response

        try:
            response = _run()
        except SDKError as exc:
            code = status_code(exc)
            if is_mistral_quota_exhausted(exc) or code == 429:
                raise QuotaExhaustedError(str(exc)) from exc
            raise
        finally:
            if uploaded_id is not None:
                try:
                    self.client.files.delete(file_id=uploaded_id)
                except Exception:  # best effort — never mask the real error
                    pass

        # Checked after the retry loop, not inside it: a reroute is not transient.
        check_served_model(self.model, getattr(response, "model", None))
        return (_rebase_pages(response.pages, part.first_page_index),
                _pages_billed(getattr(response, "usage_info", None)))

    # -- public ------------------------------------------------------------

    def process_page_bytes(self, pdf_bytes: bytes, name: str = "page.pdf") -> str:
        """OCR a single-page PDF byte buffer and return normalised plain text.

        The header and footer are kept, whatever the page: the caller asks for
        one page in place of another engine's, and that engine reads all of it.
        """
        pages, billed = self._process_part(PdfPart(pdf_bytes, 0, 1), name)
        result = assemble_result(pages, [(0, 1)], model=self.model, pages_billed=billed)
        for warning in result.warnings:
            self.logger.warning("%s: %s", name, warning)
        return "\n\n".join(
            text for page in result.pages if (text := markdown_to_plain_text(whole_page_markdown(page)))
        )

    def process_pdf(self, pdf_path: Path) -> OcrResult:
        """OCR a whole PDF, splitting it first when it exceeds the upload cap."""
        parts = split_pdf_for_upload(pdf_path)
        if len(parts) > 1:
            self.logger.info("Split %s into %d parts", pdf_path.name, len(parts))

        all_pages: List[Dict[str, Any]] = []
        billed: List[Optional[int]] = []
        for position, part in enumerate(parts, start=1):
            suffix = f"_part{position}" if len(parts) > 1 else ""
            pages, part_billed = self._process_part(part, f"{pdf_path.stem}{suffix}.pdf")
            all_pages.extend(pages)
            billed.append(part_billed)

        return assemble_result(
            all_pages, [(p.first_page_index, p.page_count) for p in parts],
            model=self.model, warnings=_split_warnings(pdf_path, parts),
            pages_billed=_sum_billed(billed),
        )

    # -- batch -------------------------------------------------------------
    #
    # The Batch API bills half the list price and answers within 24 hours.
    # Each PDF (or each part of an oversized one) is uploaded once and named in
    # the batch by file id, as the direct path does, so nothing expires while
    # the job waits in the queue. The manifest ``submit_batch`` returns is all
    # that collecting the results needs, from another process if need be.

    def _upload(self, name: str, content: bytes, purpose: str) -> str:
        @retry_with_backoff(max_retries=3, base_delay=5.0, is_retryable=self._is_retryable)
        def _run() -> str:
            uploaded = self.client.files.upload(
                file={"file_name": name, "content": content}, purpose=purpose,
            )
            if not uploaded or not uploaded.id:
                raise RuntimeError("File upload returned no id")
            return uploaded.id

        return _quota_guard(_run)

    def delete_files(self, file_ids: Iterable[str]) -> None:
        """Delete uploaded files, best effort: a leftover file costs nothing."""
        for file_id in file_ids:
            try:
                self.client.files.delete(file_id=file_id)
            except Exception as exc:  # never mask the caller's real outcome
                self.logger.warning("Could not delete Mistral file %s: %s", file_id, exc)

    def submit_batch(
        self,
        documents: Sequence[Dict[str, Any]],
        *,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Upload documents and queue one batch job that OCRs all of them.

        *documents* are ``{"pdf_path": Path, "source_sha256": str}`` entries.
        Returns the manifest to save: job id, model, and for every document the
        parts sent, each with its file id and the page range it covers.

        Raises:
            QuotaExhaustedError: on a dead quota, after deleting what was uploaded.
        """
        manifest_docs: Dict[str, Any] = {}
        uploaded: List[str] = []
        lines: List[str] = []
        try:
            for doc in documents:
                pdf_path = Path(doc["pdf_path"])
                parts = split_pdf_for_upload(pdf_path)
                entry: Dict[str, Any] = {
                    "pdf": pdf_path.name,
                    "source_sha256": doc["source_sha256"],
                    "pages": sum(p.page_count for p in parts),
                    "warnings": _split_warnings(pdf_path, parts),
                    "parts": [],
                }
                for position, part in enumerate(parts, start=1):
                    suffix = f"_part{position}" if len(parts) > 1 else ""
                    file_id = self._upload(f"{pdf_path.stem}{suffix}.pdf", part.data, "ocr")
                    uploaded.append(file_id)
                    custom_id = f"{pdf_path.stem}::{position}"
                    entry["parts"].append({
                        "custom_id": custom_id,
                        "file_id": file_id,
                        "first_page_index": part.first_page_index,
                        "page_count": part.page_count,
                    })
                    lines.append(json.dumps({
                        "custom_id": custom_id,
                        "body": {"document": {"type": "file", "file_id": file_id},
                                 **OCR_REQUEST_OPTIONS},
                    }))
                manifest_docs[pdf_path.stem] = entry
                self.logger.info("Uploaded %s for batch (%d part(s))", pdf_path.name, len(parts))

            input_id = self._upload("batch_input.jsonl", "\n".join(lines).encode("utf-8"), "batch")
            uploaded.append(input_id)
            job = _quota_guard(lambda: self.client.batch.jobs.create(
                endpoint="/v1/ocr", input_files=[input_id], model=self.model,
                metadata=metadata or None,
            ))
        except BaseException:
            self.delete_files(uploaded)
            raise

        return {
            "job_id": job.id,
            "model": self.model,
            "batch_input_file": input_id,
            "documents": manifest_docs,
        }

    def batch_job(self, job_id: str):
        """The current state of a batch job (``status``, request counters…)."""
        return _quota_guard(lambda: self.client.batch.jobs.get(job_id=job_id))

    def _download_jsonl(self, file_id: Optional[str]) -> List[Dict[str, Any]]:
        if not file_id:
            return []
        response = self.client.files.download(file_id=file_id)
        raw = response.read() if hasattr(response, "read") else bytes(response)
        return parse_jsonl(raw.decode("utf-8"))

    def collect_batch(
        self, manifest: Dict[str, Any], job
    ) -> Tuple[Dict[str, OcrResult], Dict[str, str]]:
        """Read a finished job's output into one :class:`OcrResult` per document.

        Returns ``(results, errors)`` keyed by document stem; see
        :func:`assemble_batch_results`.
        """
        outputs = self._download_jsonl(getattr(job, "output_file", None))
        outputs += self._download_jsonl(getattr(job, "error_file", None))
        return assemble_batch_results(manifest, outputs)

    def cleanup_batch(self, manifest: Dict[str, Any], job=None) -> None:
        """Delete every file the batch uploaded or produced."""
        ids = [part["file_id"] for doc in manifest["documents"].values() for part in doc["parts"]]
        ids.append(manifest["batch_input_file"])
        for attr in ("output_file", "error_file"):
            file_id = getattr(job, attr, None) if job is not None else None
            if file_id:
                ids.append(file_id)
        self.delete_files(ids)


# --- Helpers shared by the direct and batch paths ---------------------------


def _quota_guard(call):
    """Run *call*, turning a quota or rate-limit refusal into QuotaExhaustedError."""
    from mistralai.client.errors import SDKError

    try:
        return call()
    except SDKError as exc:
        if is_mistral_quota_exhausted(exc) or status_code(exc) == 429:
            raise QuotaExhaustedError(str(exc)) from exc
        raise


def _split_warnings(pdf_path: Path, parts: Sequence[PdfPart]) -> List[str]:
    if len(parts) <= 1:
        return []
    return [
        f"{pdf_path.stat().st_size / 1e6:.0f} MB exceeds the "
        f"{MAX_UPLOAD_BYTES // 1024 // 1024} MB upload cap — "
        f"sent as {len(parts)} parts"
    ]


def _pages_billed(usage_info: Any) -> Optional[int]:
    """``usage_info.pages_processed`` from an SDK object or a batch body dict."""
    if usage_info is None:
        return None
    value = (usage_info.get("pages_processed") if isinstance(usage_info, dict)
             else getattr(usage_info, "pages_processed", None))
    return int(value) if value is not None else None


def _sum_billed(counts: Sequence[Optional[int]]) -> Optional[int]:
    """Total of every part's billed pages; None when any part reported none."""
    if not counts or any(c is None for c in counts):
        return None
    return sum(counts)


def _rebase_pages(pages: Iterable[Any], first_page_index: int) -> List[Dict[str, Any]]:
    """Page dicts with their index re-based onto the source document.

    A split file then still reports the page numbers a reader would see.
    """
    out: List[Dict[str, Any]] = []
    for page in pages:
        data = page.model_dump() if hasattr(page, "model_dump") else dict(page)
        data["index"] = first_page_index + int(data.get("index", 0))
        out.append(data)
    return out


def assemble_result(
    pages: List[Dict[str, Any]],
    ranges: Sequence[Tuple[int, int]],
    *,
    model: str,
    warnings: Optional[List[str]] = None,
    pages_billed: Optional[int] = None,
) -> OcrResult:
    """Stitch part pages into one result, refusing anything short of full coverage.

    *ranges* are the ``(first_page_index, page_count)`` of every part sent.
    Every path to a text goes through here, so this is also where the tables
    go back into their pages.
    """
    pages = sorted(pages, key=lambda p: p.get("index", 0))
    expected = [i for first, count in ranges for i in range(first, first + count)]
    if [page.get("index") for page in pages] != expected:
        raise RuntimeError("Incomplete OCR page coverage; refusing to publish a partial document")
    warnings = list(warnings or [])
    for page in pages:
        lost = inline_tables(page)
        if lost:
            warnings.append(f"page {page['index'] + 1}: Mistral refers to {', '.join(lost)} "
                            "but did not return it; that table is missing from the text")
    return OcrResult(
        pages=pages,
        model=model,
        pages_processed=len(pages),
        parts=len(ranges),
        warnings=warnings,
        pages_billed=pages_billed,
    )


def parse_jsonl(text: str) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _batch_line_error(line: Dict[str, Any]) -> Optional[str]:
    """Why a batch output line holds no usable OCR response, or None."""
    if line.get("error"):
        return str(line["error"])
    response = line.get("response") or {}
    code = response.get("status_code")
    if code is not None and code != 200:
        return f"HTTP {code}: {response.get('body')}"
    if not (response.get("body") or {}).get("pages"):
        return "response contained no pages"
    return None


def assemble_batch_results(
    manifest: Dict[str, Any], outputs: Iterable[Dict[str, Any]]
) -> Tuple[Dict[str, OcrResult], Dict[str, str]]:
    """Match batch output lines to the manifest's documents and stitch them.

    A document lands in *errors*, never in *results*, when any of its parts
    failed, is missing, or came back without every page — so a partial text is
    never handed on. Pages go through the SDK's own response model before being
    dumped, so a batched page is the same dict the direct path builds.

    Raises:
        ServedModelMismatchError: a line was answered by another model than the
            manifest's — the whole job is refused, as a direct run would stop.
    """
    from mistralai.client.models import OCRResponse

    by_id = {line.get("custom_id"): line for line in outputs}
    results: Dict[str, OcrResult] = {}
    errors: Dict[str, str] = {}
    for stem, doc in manifest["documents"].items():
        pages: List[Dict[str, Any]] = []
        billed: List[Optional[int]] = []
        problem: Optional[str] = None
        for part in doc["parts"]:
            line = by_id.get(part["custom_id"])
            problem = "no output line" if line is None else _batch_line_error(line)
            if problem:
                problem = f"{part['custom_id']}: {problem}"
                break
            response = OCRResponse.model_validate(line["response"]["body"])
            check_served_model(manifest["model"], response.model)
            pages.extend(_rebase_pages(response.pages, part["first_page_index"]))
            billed.append(_pages_billed(response.usage_info))
        if problem is None:
            try:
                results[stem] = assemble_result(
                    pages,
                    [(p["first_page_index"], p["page_count"]) for p in doc["parts"]],
                    model=manifest["model"], warnings=doc.get("warnings"),
                    pages_billed=_sum_billed(billed),
                )
                continue
            except RuntimeError as exc:
                problem = str(exc)
        errors[stem] = problem
    return results, errors
