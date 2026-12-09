"""Which words of a merged transcription no page transcription contains.

A merge of overlapping views fails where the views leave a gap: a model asked
for one fluent article fills ``disc[…]`` + ``[…]teurs`` with a plausible word.
Comparing the merged text against the line-level page transcriptions finds
those words without a second model. A word missing from every page reading is
a lead, not proof: the page step may have misread a word the merge got right.

``dropped`` is the converse — page words the merge lost — and is expected to
be non-empty where the photographs show other articles.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Set

WORD = re.compile(r"[^\W\d_]+")
CUT = "[…]"
# Column, sidebar and page markers the prompts ask for; their words are not text.
MARKER_LINE = re.compile(r"^\s*(\[(Colonne \d+|Encadré|Fac-similé)\]|--- Page \d+ ---)\s*$")


def words(text: str) -> List[str]:
    """Lower-cased NFC words, apostrophes and hyphens splitting them."""
    return WORD.findall(unicodedata.normalize("NFC", text).lower())


def _content_lines(text: str) -> List[str]:
    return [line for line in text.splitlines() if not MARKER_LINE.match(line)]


def supported_words(page_text: str) -> Set[str]:
    """Every word a page reading can vouch for, line breaks undone.

    The page step keeps the source's line breaks, so ``affermisse-`` /
    ``ment`` and ``san`` / ``cesse`` are vouched for as ``affermissement``
    and ``sancesse``: the merge joins them. A join across a ``[…]`` cut is
    never vouched for — that is the invention this check exists to find.
    """
    lines = [line.strip() for line in _content_lines(page_text)]
    vouched: Set[str] = set(words("\n".join(lines)))
    for line, following in zip(lines, lines[1:], strict=False):
        if line.endswith(CUT) or following.startswith(CUT):
            continue
        tail, head = words(line), words(following)
        if tail and head:
            vouched.add(tail[-1] + head[0])
    return vouched


@dataclass
class SupportReport:
    total_words: int
    unsupported: Dict[str, int] = field(default_factory=dict)
    dropped: Set[str] = field(default_factory=set)
    gaps: int = 0
    uncertain: int = 0

    @property
    def unsupported_count(self) -> int:
        return sum(self.unsupported.values())


def check(merged: str, page_texts: Iterable[str], *, min_length: int = 2) -> SupportReport:
    """Compare a merged transcription with the page readings it came from."""
    vouched: Set[str] = set()
    page_words: Set[str] = set()
    for text in page_texts:
        vouched |= supported_words(text)
        page_words |= set(words("\n".join(_content_lines(text))))
    merged_words = words("\n".join(_content_lines(merged)))
    unsupported: Dict[str, int] = {}
    for word in merged_words:
        if len(word) >= min_length and word not in vouched:
            unsupported[word] = unsupported.get(word, 0) + 1
    merged_set = set(merged_words)
    dropped = {w for w in page_words - merged_set if len(w) >= min_length}
    return SupportReport(
        total_words=len(merged_words),
        unsupported=dict(sorted(unsupported.items(), key=lambda kv: (-kv[1], kv[0]))),
        dropped=dropped,
        gaps=merged.count(CUT),
        uncertain=merged.count("[?]"),
    )
