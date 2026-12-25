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


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, RuntimeError])
def test_an_interrupted_pool_does_not_send_the_queued_jobs(interruption):
    """Leaving the pool waits for it, so Ctrl-C went on paying for the whole queue."""
    from common.outcomes import pool_until_quota

    started = []
    with pytest.raises(interruption):
        for _job, _result, _error in pool_until_quota(started.append, range(50), workers=1):
            raise interruption
    assert len(started) < 5


# --- every adapter in common.llm_provider -------------------------------------
# Real SDKs on a fake transport: what each one raises for a given HTTP answer is
# the part a stub would have to guess.

_OPENAI = "https://platform.openai.com/account"
_REFUSALS = [
    ("gpt-6-luna", 429, {"error": {
        "message": "You exceeded your current quota, please check your plan and billing details.",
        "type": "insufficient_quota", "code": "insufficient_quota"}}, True),
    ("gpt-6-luna", 429, {"error": {
        "message": "Rate limit reached on requests per day (RPD): Limit 10000.",
        "type": "requests", "code": "rate_limit_exceeded"}}, True),
    ("gpt-6-luna", 429, {"error": {
        "message": f"Rate limit reached on tokens per min (TPM). Please try again in 4.2s. "
                   f"Add a payment method at {_OPENAI}/billing to increase your rate limit.",
        "type": "tokens", "code": "rate_limit_exceeded"}}, False),
    ("deepseek-v4-flash-0731", 402, {"error": {"message": "Insufficient credits.", "code": 402}}, True),
    ("deepseek-v4-flash-0731", 403, {"error": {
        "message": "Key limit exceeded (total limit).", "code": 403}}, True),
    ("deepseek-v4-flash-0731", 403, {"error": {"message": "Your input was flagged", "code": 403}}, False),
    ("claude-haiku-5-5", 400, {"type": "error", "error": {
        "type": "invalid_request_error",
        "message": "Your credit balance is too low to access the Anthropic API."}}, True),
    ("claude-haiku-5-5", 400, {"type": "error", "error": {
        "type": "invalid_request_error", "message": "messages: at least one message is required"}}, False),
    ("mistral-small", 402, {"message": "Payment required"}, True),
    ("mistral-small", 429, {"message": "Requests rate limit exceeded", "type": "rate_limited"}, False),
    ("gemini-3.8-flash", 429, {"error": {
        "code": 429, "status": "RESOURCE_EXHAUSTED",
        "message": "Quota exceeded for metric: generate_requests_per_model_per_day, limit: 0"}}, True),
    ("gemini-3.8-flash", 429, {"error": {
        "code": 429, "status": "RESOURCE_EXHAUSTED",
        "message": "You exceeded your current quota. Please retry in 23.3s."}}, False),
]


def _client_answering(monkeypatch, key, status, body):
    """The adapter for *key*, its real SDK answered by a fake server."""
    import anthropic
    import httpx2
    import openai
    from google import genai
    from google.genai import types
    from mistralai.client import Mistral

    from common.llm_provider import LLMConfig, build_llm_client, get_model_option

    for name in ("OPENAI", "MISTRAL", "ANTHROPIC", "OPENROUTER", "GEMINI"):
        monkeypatch.setenv(f"{name}_API_KEY", "test-key")
    requests = []

    def answer(request):
        requests.append(request)
        return httpx2.Response(status, json=body, request=request)

    client = build_llm_client(get_model_option(key), config=LLMConfig(sdk_max_retries=0))
    http = httpx2.Client(transport=httpx2.MockTransport(answer))
    client._client = {
        "OpenAIResponsesClient": lambda: openai.OpenAI(api_key="k", max_retries=0, http_client=http),
        "OpenRouterClient": lambda: openai.OpenAI(api_key="k", max_retries=0, http_client=http),
        "AnthropicClient": lambda: anthropic.Anthropic(api_key="k", max_retries=0, http_client=http),
        "MistralClient": lambda: Mistral(api_key="k", client=http),
        "GeminiGenerateContentClient": lambda: genai.Client(
            api_key="k", vertexai=False, http_options=types.HttpOptions(httpx_client=http)),
    }[type(client).__name__]()
    return client, requests


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize(
    "key, status, body, stops", _REFUSALS,
    ids=[f"{key}-{status}-{'stop' if stops else 'retry'}-{i}" for i, (key, status, _, stops) in enumerate(_REFUSALS)])
def test_a_refusal_about_money_stops_the_run(monkeypatch, key, status, body, stops, structured):
    """The text pipelines stop on QuotaExhaustedError, which no adapter raised:
    an empty account was asked again for every remaining document."""
    from pydantic import BaseModel

    class Answer(BaseModel):
        text: str = ""

    client, requests = _client_answering(monkeypatch, key, status, body)
    with pytest.raises(Exception) as caught:
        if structured:
            client.generate_structured("system", "user", Answer)
        else:
            client.generate("system", "user")
    assert isinstance(caught.value, QuotaExhaustedError) is stops
    assert len(requests) == 1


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

youtube = _load("youtube_quota", "AI_youtube_transcription/02_AI_transcribe_youtube.py")


def _youtube_run(tmp_path, monkeypatch, second_video):
    """main() on two videos: the first is transcribed, the second raises.

    Returns the exit code and what the language report was given.
    """
    from types import SimpleNamespace

    work_list = tmp_path / "work.csv"
    work_list.write_text("", encoding="utf-8")
    videos = [SimpleNamespace(item_id=i, duration_seconds=60) for i in (1, 2)]
    reported = []

    class Transcriber:
        def __init__(self, **kwargs):
            pass

        def transcribe_video(self, video, output_dir):
            if video.item_id == 2:
                raise second_video
            return youtube.VideoResult(video=video, status="partial")

    monkeypatch.setattr(youtube, "read_work_list", lambda path: videos)
    monkeypatch.setattr(youtube, "select_prompt", lambda number: ("prompt", "label"))
    monkeypatch.setattr(youtube, "YouTubeTranscriber", Transcriber)
    monkeypatch.setattr(youtube, "open_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(youtube, "select_pending", lambda videos, *a: (list(videos), 0))
    monkeypatch.setattr(youtube, "write_language_report",
                        lambda folder, results: reported.extend(r.video.item_id for r in results))
    monkeypatch.setattr(sys, "argv", ["02", "--model", next(iter(youtube.ALLOWED_MODELS)),
                                      "--work-list", str(work_list), "--output-dir", str(tmp_path)])
    return youtube.main(), reported


def test_youtube_exits_non_zero_and_names_what_stopped_it(tmp_path, monkeypatch, capsys):
    code, reported = _youtube_run(tmp_path, monkeypatch, ServedModelMismatchError("rerouted"))
    assert code == 1 and reported == [1]
    printed = capsys.readouterr().out
    assert "Another model answered" in printed and "quota" not in printed.lower()


def test_youtube_reports_the_languages_it_heard_before_ctrl_c(tmp_path, monkeypatch):
    """A video marked done is skipped by the next run, which cannot report it."""
    code, reported = _youtube_run(tmp_path, monkeypatch, KeyboardInterrupt())
    assert code != 0 and reported == [1]


# --- A rerouted model is not an empty account ---------------------------------

def _reroutes(*args, **kwargs):
    raise ServedModelMismatchError("asked for one model, another answered")


def test_the_reason_for_a_stop_survives_the_scripts_that_pass_it_on(monkeypatch, tmp_path):
    """Two scripts re-raised every stop as a plain QuotaExhaustedError, so the
    operator was told to wait for a quota that was not the problem."""
    from types import SimpleNamespace

    correction = _load("ocr_correction_quota", "AI_ocr_correction/02_correct_ocr_text.py")
    with pytest.raises(ServedModelMismatchError):
        correction.correct_text_with_llm(SimpleNamespace(generate=_reroutes), "texte", "system")

    magazine = _load("magazine_quota", "AI_summary_issue/magazine_extraction.py")
    monkeypatch.setattr(magazine, "build_llm_client",
                        lambda option, config: SimpleNamespace(generate_structured=_reroutes))
    with pytest.raises(ServedModelMismatchError):
        magazine.build_text_consolidator(None)("system", "[]")


def test_a_voxtral_transcript_by_another_model_is_refused(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    voxtral = _load("voxtral_quota", "AI_audio_summary/02b_AI_transcribe_audio_voxtral.py")
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"audio")
    worker = voxtral.VoxtralTranscriber.__new__(voxtral.VoxtralTranscriber)
    worker.model, worker.language, worker.diarize = "voxtral-small-transcribe-3-0", None, False
    worker.rate_limiter, worker.client = MagicMock(), MagicMock()
    complete = worker.client.audio.transcriptions.complete

    complete.return_value = SimpleNamespace(text="Bonjour", model="voxtral-small-transcribe-3-0", segments=None)
    assert worker.transcribe_audio(audio)[0] == "Bonjour"
    complete.return_value = SimpleNamespace(text="Bonjour", model="voxtral-small-transcribe-4-0", segments=None)
    with pytest.raises(ServedModelMismatchError):
        worker.transcribe_audio(audio)
    assert complete.call_count == 2, "asking again gets the same model"
