"""A dead quota or a rerouted model stops a run; it is never one failed item.

``ServedModelMismatchError`` subclasses ``QuotaExhaustedError`` so every loop
stops on it and keeps what it saved. Each test below feeds a loop a client that
raises it on the second item and checks the loop neither carries on nor
reports it as an ordinary failure.
"""

import asyncio
import csv
import importlib.util
import io
import sys
from pathlib import Path

import pytest

from common.rate_limiter import QuotaExhaustedError, ServedModelMismatchError

_ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class SecondCallFails:
    """A callable that answers once, then raises ServedModelMismatchError."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.calls >= 2:
            raise ServedModelMismatchError("asked for gemini-3.8-flash, served gemini-3.9-flash")
        return self.answer


class NoProgress:
    def update(self, *args, **kwargs):
        pass


# --- AI_NER/01 ----------------------------------------------------------------

ner = _load("ner_quota", "AI_NER/01_NER_AI.py")


def _ner_items(n):
    return [{"o:id": i, "dcterms:title": [{"@value": f"T{i}"}],
             "bibo:content": [{"@value": f"Texte {i}"}]} for i in range(1, n + 1)]


def _ner_writer():
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=["o:id", "Title", "bibo:content", "Subject AI", "Spatial AI"])
    return out, writer


def test_ner_sync_stops_on_the_second_item():
    ner_fn = SecondCallFails(ner.NERResult(persons=[], organizations=[], locations=[], subjects=[]))
    out, writer = _ner_writer()
    stats = ner.ProcessingStats(total_items=4)
    with pytest.raises(ServedModelMismatchError):
        ner.process_items_batch(_ner_items(4), writer, stats, None, ner_fn, NoProgress(), 0)
    assert ner_fn.calls == 2
    assert stats.failed_items == 0 and stats.successful_items == 1


def test_ner_async_stops_and_keeps_written_rows(tmp_path):
    ner_fn = SecondCallFails(ner.NERResult(persons=[], organizations=[], locations=[], subjects=[]))
    output = tmp_path / "ner.csv"
    stats = ner.ProcessingStats(total_items=6)
    with pytest.raises(ServedModelMismatchError):
        asyncio.run(ner.process_items_async(_ner_items(6), str(output), stats, None, 1,
                                            ner_fn, NoProgress(), 0))
    assert ner_fn.calls == 2
    rows = list(csv.DictReader(output.open(encoding="utf-8")))
    assert [r["o:id"] for r in rows] == ["1"]


# --- common.outcomes.pool_until_quota (02b, AI_summary) ----------------------

def test_pool_stops_on_quota_and_yields_ordinary_errors():
    import time

    from common.outcomes import pool_until_quota

    started = []

    def fn(job):
        started.append(job)
        if job == 2:
            raise ServedModelMismatchError("rerouted")
        if job == 1:
            raise ValueError("one bad article")
        if job > 2:
            time.sleep(0.2)  # still running when the stop is seen: it finishes
        return job * 10

    seen = []
    with pytest.raises(ServedModelMismatchError):
        for job, result, error in pool_until_quota(fn, range(20), workers=1):
            seen.append((job, result, type(error).__name__ if error else None))
    assert seen[:2] == [(0, 0, None), (1, None, "ValueError")]
    assert max(started) <= 3  # the queued jobs were cancelled


def test_pool_can_treat_any_escaped_error_as_fatal():
    """The offline annotator: one escaped error must not run the whole queue."""
    from common.outcomes import pool_until_quota

    started = []

    def fn(job):
        started.append(job)
        if job == 0:
            raise RuntimeError("model route gone")
        return job

    with pytest.raises(RuntimeError):
        list(pool_until_quota(fn, range(10), workers=1, stop_on_error=True))
    assert max(started) <= 1  # the queued jobs were cancelled


# --- AI_summary/02 ------------------------------------------------------------

summary = _load("summary_quota", "AI_summary/02_AI_generate_summaries.py")


@pytest.mark.parametrize("workers", [1, 2])
def test_summary_stops_and_keeps_what_it_wrote(tmp_path, workers):
    from common.checkpoint import JsonCheckpoint

    input_dir, french_dir, english_dir = tmp_path / "in", tmp_path / "fr", tmp_path / "en"
    input_dir.mkdir()
    for name in "abcdefgh":
        (input_dir / f"{name}.txt").write_text(f"article {name}", encoding="utf-8")
    checkpoint = JsonCheckpoint.open(french_dir / ".summary_checkpoint.json", {"model": "pinned"})

    class Client:
        generate_structured = SecondCallFails(summary.BilingualSummary(summary_fr="résumé", summary_en="summary"))

    with pytest.raises(QuotaExhaustedError):
        summary.process_txt_files(Client(), str(input_dir), str(french_dir), str(english_dir),
                                  "system", checkpoint, workers=workers)
    written = sorted(p.name for p in french_dir.glob("*.txt"))
    assert written and len(written) < 8
    assert Client.generate_structured.calls < 8


# --- AI_reference_indexing/02 ------------------------------------------------

enrich = _load("enrich_quota", "AI_reference_indexing/02_enrich_references.py")


def test_reference_enrichment_stops_and_keeps_written_rows(tmp_path):
    rows = [{"o:id": str(i), "Title": f"T{i}", enrich.CONTENT_COLUMN: "texte"} for i in range(1, 5)]
    fieldnames = list(rows[0]) + [enrich.SUBJECT_COLUMN, enrich.SPATIAL_COLUMN]
    output = tmp_path / "enriched.csv"

    class Client:
        generate_structured = SecondCallFails(enrich.ReferenceKeywords(subjects=["Confréries"], spatial=[]))

    stats = enrich.run(Client(), "system", rows, {}, output,
                       fieldnames=fieldnames, resume=False, reindex=True)
    assert stats["stopped"] == 1 and stats["failed"] == 0
    assert Client.generate_structured.calls == 2
    assert [r["o:id"] for r in csv.DictReader(output.open(encoding="utf-8"))] == ["1"]


# --- AI_publication_extraction/04 --------------------------------------------

citations = _load("citations_quota", "AI_publication_extraction/04_extract_citations.py")


def test_citation_extraction_raises_instead_of_counting_a_failed_chunk():
    blocks = [{"role": "apparatus", "content": f"citation {i} " + "Y" * 400} for i in range(40)]
    sidecar = {"pages": [{"index": 0, "blocks": blocks}]}
    assert len(citations.apparatus_chunks(sidecar)) > 2

    class Client:
        generate_structured = SecondCallFails(citations.CitationList(citations=[]))

    with pytest.raises(ServedModelMismatchError):
        citations.extract_for_item(Client(), sidecar, "prompt")
    assert Client.generate_structured.calls == 2


# --- AI_youtube_transcription/02 ---------------------------------------------

def test_youtube_exits_non_zero_when_the_quota_stopped_it(tmp_path, monkeypatch):
    youtube = _load("youtube_quota", "AI_youtube_transcription/02_AI_transcribe_youtube.py")
    work_list = tmp_path / "work.csv"
    work_list.write_text("", encoding="utf-8")
    from types import SimpleNamespace

    videos = [SimpleNamespace(item_id=i, duration_seconds=60) for i in (1, 2)]

    class Transcriber:
        def __init__(self, **kwargs):
            pass

        def transcribe_video(self, video, output_dir):
            raise ServedModelMismatchError("rerouted")

    monkeypatch.setattr(youtube, "read_work_list", lambda path: videos)
    monkeypatch.setattr(youtube, "select_prompt", lambda number: ("prompt", "label"))
    monkeypatch.setattr(youtube, "YouTubeTranscriber", Transcriber)
    monkeypatch.setattr(youtube, "open_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(youtube, "select_pending", lambda videos, *a: (list(videos), 0))
    monkeypatch.setattr(youtube, "write_language_report", lambda *a: None)
    monkeypatch.setattr(youtube, "print_summary", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["02", "--model", next(iter(youtube.ALLOWED_MODELS)),
                                      "--work-list", str(work_list), "--output-dir", str(tmp_path)])

    assert youtube.main() == 1  # no video finished: all([]) used to make this 0
