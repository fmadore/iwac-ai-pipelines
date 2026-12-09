"""OCR of articles photographed in several overlapping views, merged into one text.

A bound newspaper hides the inner margin of each page, so these PDFs hold a
full view whose columns are cut at the fold and then close-ups of the hidden
margins. Page-by-page OCR (``AI_ocr_extraction``) returns each view on its
own, cut lines and repeats included. Two ways to get one article out:

``single``
    One request: the whole PDF and the article's title; the model reads every
    view and writes the merged article.
``twostep``
    Each page is first read on its own at line level, with every cut marked
    ``[…]`` and nothing joined across a fold (``prompts/page_addendum.md``).
    A second request gets the whole PDF *and* those page readings and writes
    the merged article.

``--approach both`` runs the two and writes a comparison report. Every merged
text is checked against the page readings (``support_check.py``): a word that
no page reading contains is listed, because a gap between two views is where
a model fills in a plausible word.

Both merges use the house OCR prompt (``AI_ocr_extraction/ocr_system_prompt.md``)
followed by ``prompts/consolidation_addendum.md``, at HIGH media resolution.

Outputs, under ``OCR_Results/<model key>/``:
    pages/<key>.txt         line-level page readings (twostep, and the check)
    single/<key>.txt        merged article, one request
    twostep/<key>.txt       merged article, two steps
    comparison.md / .json   per-item figures for each approach

Usage:
    python 02_multiview_ocr.py --model gemini-4-neon --thinking-level low --approach both --limit 5
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from google.genai import errors as genai_errors
from google.genai import types
from rich.console import Console

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.artifacts import artifact_matches, commit_artifact, invalidate_artifact, read_artifact
from common.checkpoint import CheckpointMismatch
from common.checkpoint import atomic_write_text, sha256_file
from common.console_utils import count_table, key_value_table
from common.gemini_page_processor import GeminiPageProcessor, PagePolicy
from common.gemini_utils import (
    INLINE_REQUEST_LIMIT_BYTES,
    build_gemini_client,
    build_generation_config,
    delete_uploaded_file,
    extract_text_from_response,
    finish_reason_name,
    get_thinking_level,
    upload_and_wait_active,
)
from common.llm_provider import GEMINI_DOCUMENT_MODELS, get_model_option, summary_from_option
from common.log_redaction import configure_logging
from common.pdf_utils import PdfPageSource
from common.rate_limiter import QuotaExhaustedError, RateLimiter, is_quota_exhausted
from support_check import check  # beside this script, first on sys.path when run

console = Console()
script_dir = Path(__file__).resolve().parent
LOG_FILE = script_dir / "log" / "multiview_ocr.log"
BASE_PROMPT = script_dir.parent / "AI_ocr_extraction" / "ocr_system_prompt.md"
PAGE_ADDENDUM = script_dir / "prompts" / "page_addendum.md"
MERGE_ADDENDUM = script_dir / "prompts" / "consolidation_addendum.md"
MEDIA_RESOLUTION = "HIGH"
PAGE_USER_PROMPT = (
    "Transcribe this single view at line level, keeping every cut visible as the rules require."
)
RETRYABLE = (429, 500, 503)
MAX_ATTEMPTS = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OCR and merge articles photographed in overlapping views.")
    parser.add_argument("--model", choices=GEMINI_DOCUMENT_MODELS, default=None)
    parser.add_argument("--thinking-level", default="low",
                        help="Requested depth, clamped to the model's rungs (default: low)")
    parser.add_argument("--approach", choices=("single", "twostep", "both"), default="both")
    parser.add_argument("--pdf-dir", type=Path, default=script_dir / "PDF")
    parser.add_argument("--items", nargs="*", default=None, help="Zotero item keys (default: all)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Regenerate outputs that are already current")
    parser.add_argument("--rpm", type=int, default=None, help="Requests per minute limit")
    return parser.parse_args()


@dataclass
class MergeResult:
    approach: str
    ok: bool = False
    finish_reason: str = ""
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    skipped: bool = False
    error: str = ""


@dataclass
class ItemReport:
    key: str
    title: str
    pages: int
    page_step_ok: Optional[bool] = None
    merges: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)


def _pdf_part(client, pdf_bytes: bytes):
    """Inline below the request cap, else an upload the caller must delete."""
    if len(pdf_bytes) <= INLINE_REQUEST_LIMIT_BYTES:
        return types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf",
                                     media_resolution=f"MEDIA_RESOLUTION_{MEDIA_RESOLUTION}"), None
    uploaded = upload_and_wait_active(client, pdf_bytes, mime_type="application/pdf", max_wait=120, poll_interval=2.0)
    return types.Part.from_uri(file_uri=uploaded.uri, mime_type="application/pdf",
                               media_resolution=f"MEDIA_RESOLUTION_{MEDIA_RESOLUTION}"), uploaded


def merge_request(client, model: str, config, pdf_bytes: bytes, user_prompt: str,
                  limiter: RateLimiter, result: MergeResult) -> Optional[str]:
    """One whole-document request, retried on transient errors only."""
    for attempt in range(MAX_ATTEMPTS):
        uploaded = None
        started = time.monotonic()
        try:
            part, uploaded = _pdf_part(client, pdf_bytes)
            limiter.wait()
            response = client.models.generate_content(model=model, contents=[part, user_prompt], config=config)
            result.seconds = round(time.monotonic() - started, 1)
            usage = response.usage_metadata
            if usage is not None:
                result.input_tokens = usage.prompt_token_count or 0
                result.output_tokens = usage.candidates_token_count or 0
                result.thought_tokens = usage.thoughts_token_count or 0
            result.finish_reason = finish_reason_name(response.candidates[0].finish_reason) if response.candidates else "NONE"
            text = extract_text_from_response(response)
            result.ok = bool(text) and result.finish_reason == "STOP"
            return text or None
        except QuotaExhaustedError:
            raise
        except genai_errors.APIError as exc:
            if is_quota_exhausted(exc):
                raise QuotaExhaustedError(str(exc)) from exc
            result.error = str(exc)[:300]
            if getattr(exc, "code", 0) not in RETRYABLE:
                return None
        except (TimeoutError, ConnectionError) as exc:
            result.error = str(exc)[:300]
        finally:
            if uploaded is not None:
                delete_uploaded_file(client, uploaded)
        if attempt < MAX_ATTEMPTS - 1:
            time.sleep(5 * 2 ** attempt + random.uniform(0, 2))
    return None


def current_pages(pages_file: Path, source_hash: str, system_instruction: str) -> bool:
    """True when a complete page reading of this PDF under this prompt exists."""
    try:
        payload = read_artifact(pages_file)
    except CheckpointMismatch:
        return False
    sent = payload["context"].get("configuration", {}).get("system_instruction")
    return payload["source_sha256"] == source_hash and sent == system_instruction


def article_line(meta: dict) -> str:
    parts = [f"Article : « {meta.get('title', '')} »"]
    if meta.get("publication"):
        parts.append(meta["publication"])
    if meta.get("date"):
        parts.append(meta["date"])
    return ", ".join(parts) + "."


def write_merge(path: Path, text: Optional[str], result: MergeResult, context: dict, source_hash: str) -> None:
    if not text:
        return
    destination = path if result.ok else path.parent / "partial" / path.name
    atomic_write_text(destination, text.strip() + "\n")
    commit_artifact(destination, context=context, source_sha256=source_hash, complete=result.ok,
                    details={k: v for k, v in asdict(result).items() if k not in ("skipped", "error")})


def report_markdown(model_key: str, level: str, reports: list[ItemReport]) -> str:
    lines = [f"# Multiview OCR comparison — {model_key}, thinking {level}", "",
             "| Item | Pages | Approach | Words | `[…]` | `[?]` | Unsupported | Dropped | In / out / thought tokens | s |",
             "|---|---:|---|---:|---:|---:|---:|---:|---|---:|"]
    for r in reports:
        for approach, merge in r.merges.items():
            c = r.checks.get(approach, {})
            lines.append(
                f"| {r.key} {r.title[:40]} | {r.pages} | {approach} | {c.get('total_words', '')} | {c.get('gaps', '')} "
                f"| {c.get('uncertain', '')} | {c.get('unsupported_count', '')} | {c.get('dropped_count', '')} "
                f"| {merge['input_tokens']} / {merge['output_tokens']} / {merge['thought_tokens']} | {merge['seconds']} |")
    lines += ["", "## Words in a merged text that no page reading contains", ""]
    for r in reports:
        for approach, c in r.checks.items():
            if c.get("unsupported"):
                words = ", ".join(f"{w}×{n}" if n > 1 else w for w, n in list(c["unsupported"].items())[:40])
                lines.append(f"- **{r.key} {approach}**: {words}")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    configure_logging(log_file=LOG_FILE, terminal=False)
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        console.print("[red]✗[/] GEMINI_API_KEY not found")
        return 1

    option = get_model_option(args.model, allowed_keys=GEMINI_DOCUMENT_MODELS)
    level = get_thinking_level(option.model, args.thinking_level)
    base = BASE_PROMPT.read_text(encoding="utf-8")
    page_system = base + "\n" + PAGE_ADDENDUM.read_text(encoding="utf-8")
    merge_system = base + "\n" + MERGE_ADDENDUM.read_text(encoding="utf-8")

    manifest_file = args.pdf_dir / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
    keys = args.items or sorted(p.stem for p in args.pdf_dir.glob("*.pdf"))
    if args.limit:
        keys = keys[: args.limit]
    missing = [k for k in keys if not (args.pdf_dir / f"{k}.pdf").is_file()]
    if missing or not keys:
        console.print(f"[red]✗[/] No PDF for: {', '.join(missing) or 'any item'} in {args.pdf_dir}")
        return 1

    approaches = ("single", "twostep") if args.approach == "both" else (args.approach,)
    console.print(key_value_table([
        ("Model", summary_from_option(option)), ("Thinking level", level),
        ("Media resolution", MEDIA_RESOLUTION), ("Approaches", ", ".join(approaches)), ("Items", str(len(keys))),
    ]))

    client = build_gemini_client(api_key, model=option.model)
    limiter = RateLimiter(args.rpm, logger=logging.getLogger(__name__))
    page_processor = GeminiPageProcessor(
        client, option.model,
        build_generation_config(option.model, thinking_level=level, system_instruction=page_system),
        PagePolicy(user_prompt=PAGE_USER_PROMPT, media_resolution=MEDIA_RESOLUTION),
        rate_limiter=limiter, console=console, logger=logging.getLogger(__name__), model_key=option.key,
    )
    merge_config = build_generation_config(option.model, thinking_level=level, system_instruction=merge_system)
    out_root = script_dir / "OCR_Results" / option.key
    reports: list[ItemReport] = []
    failures = 0

    try:
        for key in keys:
            pdf_path = args.pdf_dir / f"{key}.pdf"
            meta = manifest.get(key, {})
            pdf_bytes = pdf_path.read_bytes()
            source_hash = sha256_file(pdf_path)
            pages_file = out_root / "pages" / f"{key}.txt"
            console.rule(f"{key} — {meta.get('title', '')[:70]}")

            if not args.force and current_pages(pages_file, source_hash, page_system):
                page_count, page_ok = len(PdfPageSource(pdf_path)), True
            else:
                page_result = page_processor.process_pdf(pdf_path, pages_file)
                page_count, page_ok = page_result.total_pages, page_result.ok
            report = ItemReport(key=key, title=meta.get("title", ""), pages=page_count, page_step_ok=page_ok)
            page_text = pages_file.read_text(encoding="utf-8") if page_ok else ""
            if not page_ok:
                failures += 1

            for approach in approaches:
                out_file = out_root / approach / f"{key}.txt"
                result = MergeResult(approach=approach)
                if approach == "twostep" and not page_text:
                    result.error = "page step incomplete"
                    report.merges[approach] = asdict(result)
                    continue
                prompt = article_line(meta) + (
                    f" Le PDF en contient {page_count} vues."
                    if approach == "single" else
                    "\n\nVoici la lecture de chaque vue, faite page par page, avec `[…]` là où la vue coupe le texte. "
                    "Servez-vous-en avec les images ; si une lecture et l'image divergent, l'image l'emporte.\n\n"
                    + page_text
                ) + "\n\nTranscrivez l'article en un seul texte."
                context = {"pipeline": f"multiview-{approach}-v1", "model_key": option.key, "model_id": option.model,
                           "thinking_level": level, "system_prompt_sha": sha256_file(MERGE_ADDENDUM),
                           "base_prompt_sha": sha256_file(BASE_PROMPT), "user_prompt": prompt,
                           "media_resolution": MEDIA_RESOLUTION}
                if not args.force and artifact_matches(out_file, context, source_hash):
                    stored = read_artifact(out_file)["details"]
                    result = MergeResult(**{k: v for k, v in stored.items() if k in MergeResult.__dataclass_fields__})
                    result.ok, result.skipped = True, True
                    text = out_file.read_text(encoding="utf-8")
                else:
                    invalidate_artifact(out_file)
                    text = merge_request(client, option.model, merge_config, pdf_bytes, prompt, limiter, result)
                    write_merge(out_file, text, result, context, source_hash)
                if not result.ok:
                    failures += 1
                    console.print(f"  [red]✗[/] {approach}: {result.finish_reason or result.error}")
                else:
                    console.print(f"  [green]✓[/] {approach}: {result.seconds}s, "
                                  f"{result.output_tokens} out / {result.thought_tokens} thought tokens")
                report.merges[approach] = asdict(result)
                if text and page_text:
                    c = check(text, [page_text])
                    report.checks[approach] = {
                        "total_words": c.total_words, "gaps": c.gaps, "uncertain": c.uncertain,
                        "unsupported_count": c.unsupported_count, "unsupported": c.unsupported,
                        "dropped_count": len(c.dropped), "dropped": sorted(c.dropped),
                    }
            reports.append(report)
    except QuotaExhaustedError as exc:
        console.print(f"[red]✗ {exc}[/] — stopping; finished items are saved.")
        failures += 1

    if reports:
        atomic_write_text(out_root / "comparison.json",
                          json.dumps([asdict(r) for r in reports], ensure_ascii=False, indent=2) + "\n")
        atomic_write_text(out_root / "comparison.md", report_markdown(option.key, level, reports))
    console.print(count_table([("Items", str(len(reports))), ("Failures", str(failures)),
                               ("Report", str(out_root / "comparison.md"))], title="Multiview OCR"))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
