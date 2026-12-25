"""
Shared page-by-page Gemini PDF processing loop.

``AI_ocr_extraction/02_gemini_ocr_processor.py`` and
``AI_htr_extraction/gemini_htr_processor.py`` were the same machine with
different prompts: split a PDF into single-page documents, send each page
inline (falling back to the Files API when it is too large), retry only
transient failures, interpret ``finish_reason``, join the surviving pages with
``--- Page N ---`` markers, skip the PDFs an earlier run finished, and abort the
whole batch on quota exhaustion.

Keeping two copies let them drift, and each drift lost something:

- HTR gated inline requests on ``page_size_mb < 20`` — above the API's own cap,
  so oversized pages were sent inline and rejected. Both now use
  ``INLINE_REQUEST_LIMIT_BYTES``.
- HTR wrote ``[ERROR: ...]`` placeholders into the output file and then judged
  success by ``st_size > 100``, so a file of nothing but error markers counted
  as processed — and would have been uploaded to Omeka as page content by an
  ``03`` step. Failures are now recorded in the result, never in the text.
- OCR salvaged partial text on ``MAX_TOKENS``; HTR discarded the page. Both now
  salvage.

Provider-specific behaviour stays with the pipeline through :class:`PagePolicy`.

Usage:
    policy = PagePolicy(
        user_prompt="Transcribe this page.",
        on_blocked=my_recitation_fallback,   # optional
    )
    processor = GeminiPageProcessor(client, model_name, config, policy, console=console)
    result = processor.process_pdf(pdf_path, output_dir / f"{pdf_path.stem}.txt")
"""

import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from google.genai import types
from google.genai import errors as genai_errors
from rich.console import Console

from common.gemini_utils import (
    INLINE_REQUEST_LIMIT_BYTES,
    TRUNCATION_MARKER,
    delete_uploaded_file,
    extract_text_from_response,
    finish_reason_name,
    upload_and_wait_active,
)
from common.pdf_utils import PdfPageSource
from common.checkpoint import atomic_write_text, sha256_file
from common.artifacts import artifact_matches, commit_artifact, invalidate_artifact
from common.rate_limiter import QuotaExhaustedError, RateLimiter, is_quota_exhausted

LOGGER = logging.getLogger(__name__)

#: What the OCR and HTR prompts ask for on a page with no text. A model asked to
#: transcribe a blank page otherwise describes it ("The page contains no legible
#: text…"), and that sentence would be uploaded as archive full text; an empty
#: answer cannot be told from a failed request. The loop turns the marker into
#: an empty page that still counts as read.
BLANK_PAGE_MARKER = "[BLANK PAGE]"

# Transient Gemini API errors worth retrying with backoff. Anything else — in
# particular programming errors — must surface immediately instead of being
# retried (a NameError was once retried with backoff here for months).
RETRYABLE_API_CODES = (429, 500, 503)


class PageNotRead(Exception):
    """The model answered, and there is no text in its answer.

    Raised for ``RECITATION`` and for a ``MAX_TOKENS`` cut before the first
    word. It is an answer, not a failed request: sending the page again, inline
    or through the Files API, pays a second time for the same one.
    """


@dataclass(frozen=True)
class PageFallback:
    """Another model, asked to read the pages Gemini answers ``RECITATION`` on.

    Its text is not Gemini's, and the write step records one model per
    document, so a document with a page read this way is kept in ``partial/``.

    Attributes:
        model: What the sidecar names as the reader of those pages.
        read_page: Receives the page as a one-page PDF and its number; returns
            the text, or None when this model does not read it either. A
            :class:`QuotaExhaustedError` it raises stops the batch.
    """

    model: str
    read_page: Callable[[bytes, int], Optional[str]]


@dataclass
class PagePolicy:
    """The provider-specific parts of a page request.

    Attributes:
        user_prompt: Sent after the document part, per Google's guidance that
            the document should come first.
        media_resolution: Optional per-Part resolution, set on the inline part
            and on the uploaded file alike. A PDF part accepts at most ``HIGH``;
            ``ULTRA_HIGH`` is for image parts and a 400 on a PDF (verified on
            every Gemini model, 2026-10-23), so it is refused here.
        on_blocked: Called when the model returns RECITATION, to ask **the same
            model** in other words. Receives the page content (Part or uploaded
            File) and page number, and returns recovered text or None.
        fallback: Another model for the pages still blocked after that. Without
            one they are skipped.
        max_retries: Attempts per path, inline and Files API (including the first).
        base_delay: Initial backoff in seconds; doubles per attempt.
    """

    user_prompt: str
    media_resolution: Optional[str] = None
    on_blocked: Optional[Callable[[object, int], Optional[str]]] = None
    fallback: Optional[PageFallback] = None
    max_retries: int = 3
    base_delay: float = 5.0

    def __post_init__(self):
        if self.media_resolution and self.media_resolution.upper() == "ULTRA_HIGH":
            raise ValueError("A PDF page accepts media_resolution up to HIGH; ULTRA_HIGH is image-only")


@dataclass
class PdfResult:
    """Outcome of one PDF."""

    pdf_path: Path
    total_pages: int
    successful_pages: int = 0
    failed_pages: List[int] = field(default_factory=list)
    truncated_pages: List[int] = field(default_factory=list)
    blank_pages: List[int] = field(default_factory=list)
    #: Pages read by :attr:`PagePolicy.fallback`, not by the run's model.
    fallback_pages: List[int] = field(default_factory=list)
    quota_exhausted: bool = False
    #: Finished by an earlier run with the same settings; nothing was sent.
    skipped: bool = False
    output_file: Optional[Path] = None
    output_size: int = 0

    @property
    def success_rate(self) -> float:
        return (self.successful_pages / self.total_pages * 100) if self.total_pages else 0.0

    @property
    def ok(self) -> bool:
        """True only for a complete, untruncated, one-model document written this run."""
        return (self.total_pages > 0 and self.successful_pages == self.total_pages
                and not self.failed_pages and not self.truncated_pages and not self.fallback_pages
                and not self.quota_exhausted and self.output_file is not None)


class GeminiPageProcessor:
    """Runs a PDF through Gemini one page at a time."""

    def __init__(
        self,
        client,
        model_name: str,
        generation_config,
        policy: PagePolicy,
        *,
        rate_limiter: Optional[RateLimiter] = None,
        console: Optional[Console] = None,
        logger: Optional[logging.Logger] = None,
        verbose: bool = False,
        model_key: Optional[str] = None,
    ):
        self.client = client
        self.model_name = model_name
        self.generation_config = generation_config
        self.policy = policy
        self.rate_limiter = rate_limiter or RateLimiter(None)
        self.console = console or Console()
        self.logger = logger or LOGGER
        self.verbose = verbose
        self.model_key = model_key or model_name

    # ---- Request helpers ---------------------------------------------------

    def _resolution(self) -> dict:
        if not self.policy.media_resolution:
            return {}
        return {"media_resolution": f"MEDIA_RESOLUTION_{self.policy.media_resolution.upper()}"}

    def _build_part(self, page_bytes: bytes):
        """Wrap page bytes as a PDF Part, with optional per-Part resolution."""
        return types.Part.from_bytes(data=page_bytes, mime_type="application/pdf", **self._resolution())

    def _uploaded_part(self, uploaded):
        """Refer to an uploaded page at the same resolution as the inline path.

        Passing the File object itself sends no resolution, so a page that fell
        back to the Files API was read at the default (MEDIUM) without a word.
        """
        return types.Part.from_uri(
            file_uri=uploaded.uri, mime_type="application/pdf", **self._resolution()
        )

    def _generate(self, page_content):
        self.rate_limiter.wait()
        return self.client.models.generate_content(
            model=self.model_name,
            contents=[page_content, self.policy.user_prompt],  # document first, then prompt
            config=self.generation_config,
        )

    def _extract(self, response, page_content, page_num: int) -> str:
        """Validate a response and pull out the text.

        Raises:
            PageNotRead: RECITATION with no recovery, or MAX_TOKENS with
                nothing salvageable. Neither is worth sending again.
            RuntimeError: when the response is structurally invalid or empty,
                so the caller can retry or fall back.
        """
        if not response.candidates:
            raise RuntimeError("No candidates in Gemini response")

        candidate = response.candidates[0]
        finish_reason = candidate.finish_reason
        reason = finish_reason_name(finish_reason)

        if reason == "RECITATION":
            if self.policy.on_blocked is not None:
                self.console.print(
                    f"  [yellow]⚠[/] Page {page_num}: copyright detection triggered, trying alternative..."
                )
                recovered = self.policy.on_blocked(page_content, page_num)
                if recovered:
                    return recovered
            self.logger.warning("Page %d: RECITATION — Gemini blocked output", page_num)
            raise PageNotRead("content blocked (potential copyrighted material)")

        if reason == "MAX_TOKENS":
            # Partial text is still valuable for a transcription; keep it and
            # mark the cut rather than discarding the page.
            partial = extract_text_from_response(response)
            if partial:
                self.console.print(
                    f"  [yellow]⚠ Page {page_num} truncated[/] - output exceeded max tokens (partial text saved)"
                )
                self.logger.warning(
                    "Page %d: MAX_TOKENS — truncated but %d chars recovered", page_num, len(partial)
                )
                return partial + TRUNCATION_MARKER
            self.logger.error("Page %d: MAX_TOKENS but no text could be extracted", page_num)
            raise PageNotRead("output exceeded max tokens before any text")

        if not candidate.content or not candidate.content.parts:
            raise RuntimeError(f"No valid response. Finish reason: {finish_reason}")

        text = extract_text_from_response(response)
        if not text:
            raise RuntimeError("Empty text response from Gemini")
        return text

    # ---- Per-page paths ----------------------------------------------------

    def process_page_inline(self, page_bytes: bytes, page_num: int) -> Optional[str]:
        """Send the page as inline bytes, retrying transient errors with backoff.

        Retrying inline before falling back to the Files API avoids an extra
        upload on overloaded pages — and is essential on Vertex AI, where the
        Files API does not exist.
        """
        part = self._build_part(page_bytes)
        for attempt in range(self.policy.max_retries):
            retryable = False
            try:
                if self.verbose:
                    self.console.print(f"  └─ [cyan]📄[/] Processing page {page_num} inline...")
                return self._extract(self._generate(part), part, page_num)
            except QuotaExhaustedError:
                raise
            except genai_errors.APIError as exc:
                if is_quota_exhausted(exc):
                    raise QuotaExhaustedError(str(exc)) from exc
                retryable = getattr(exc, "code", 0) in RETRYABLE_API_CODES
                self._log_error(
                    exc,
                    f"inline PDF processing (attempt {attempt + 1}/{self.policy.max_retries})",
                    page_num,
                )
            except (TimeoutError, ConnectionError) as exc:
                retryable = True
                self._log_error(
                    exc,
                    f"inline PDF processing (attempt {attempt + 1}/{self.policy.max_retries})",
                    page_num,
                )
            except RuntimeError as exc:
                self._log_error(exc, "inline PDF processing", page_num)
                return None

            if not retryable:
                return None
            if attempt < self.policy.max_retries - 1:
                delay = self.policy.base_delay * (2 ** attempt) + random.uniform(0, 2)
                self.console.print(f"    [dim]Retrying page {page_num} inline in {delay:.1f}s...[/]")
                time.sleep(delay)

        return None

    def process_page_upload(self, page_bytes: bytes, page_num: int) -> Optional[str]:
        """Send the page via the Files API, retrying only transient failures.

        The upload is deleted after every attempt, success or failure: uploads
        expire after 48h, but leaked multi-GB files waste quota meanwhile.
        """
        for attempt in range(self.policy.max_retries):
            retryable = False
            try:
                return self._process_uploaded_page(page_bytes, page_num)
            except QuotaExhaustedError:
                raise
            except genai_errors.APIError as exc:
                if is_quota_exhausted(exc):
                    raise QuotaExhaustedError(str(exc)) from exc
                retryable = getattr(exc, "code", 0) in RETRYABLE_API_CODES
                self._log_error(
                    exc, f"upload PDF processing (attempt {attempt + 1}/{self.policy.max_retries})", page_num
                )
            except (TimeoutError, ConnectionError) as exc:
                retryable = True
                self._log_error(
                    exc, f"upload PDF processing (attempt {attempt + 1}/{self.policy.max_retries})", page_num
                )
            except RuntimeError as exc:
                # Empty/blocked responses and upload failures: not worth retrying.
                self._log_error(exc, "upload PDF processing", page_num)
                return None

            if not retryable:
                return None
            if attempt < self.policy.max_retries - 1:
                delay = self.policy.base_delay * (2 ** attempt) + random.uniform(0, 2)
                self.console.print(f"    [dim]Retrying in {delay:.1f}s...[/]")
                time.sleep(delay)
            else:
                self.console.print(f"  [red]✗[/] Page {page_num}: max retries reached.")

        return None

    def _process_uploaded_page(self, page_bytes: bytes, page_num: int) -> Optional[str]:
        """Upload, generate, and always release one temporary Gemini file."""
        uploaded = None
        try:
            if self.verbose:
                self.console.print(f"  └─ [cyan]⬆[/]  Uploading page {page_num}...")
            uploaded = upload_and_wait_active(
                self.client,
                page_bytes,
                mime_type="application/pdf",
                max_wait=60,
                poll_interval=1.0,
            )
            part = self._uploaded_part(uploaded)
            return self._extract(self._generate(part), part, page_num)
        finally:
            if uploaded is not None:
                delete_uploaded_file(self.client, uploaded)

    def process_page(self, page_bytes: bytes, page_num: int) -> Optional[str]:
        """Try inline, then the Files API. Returns text or None.

        Vertex AI has no Files API: there every page goes inline, whatever its
        size, and a page refused inline has failed.

        Raises:
            PageNotRead: the model answered without text.
        """
        files_api = getattr(self.client, "vertexai", False) is not True
        text = None
        if len(page_bytes) <= INLINE_REQUEST_LIMIT_BYTES or not files_api:
            text = self.process_page_inline(page_bytes, page_num)
        if not text and files_api:
            text = self.process_page_upload(page_bytes, page_num)
        return text

    def _read_page(self, page_bytes: bytes, page_num: int, result: PdfResult) -> Optional[str]:
        """One page's text, from the fallback model when the run's own gives none."""
        try:
            return self.process_page(page_bytes, page_num)
        except PageNotRead as exc:
            fallback = self.policy.fallback
            if fallback is None:
                self.console.print(f"  [yellow]⚠ Page {page_num} skipped[/] - {exc}")
                return None
            self.console.print(f"  [yellow]⚠[/] Page {page_num}: {exc}; trying {fallback.model}...")
        text = fallback.read_page(page_bytes, page_num)
        if text:
            result.fallback_pages.append(page_num)
        else:
            self.console.print(f"  [yellow]⚠ Page {page_num} skipped[/] - {fallback.model} gave no text either")
        return text

    # ---- Whole PDF ---------------------------------------------------------

    def artifact_context(self) -> Dict[str, Any]:
        """What this run sends, as the sidecar records it and a re-run compares it."""
        config = self.generation_config
        if hasattr(config, "model_dump"):
            config = config.model_dump(mode="json", exclude_none=True)
        elif not isinstance(config, dict):  # ClaudePageProcessor's request settings are a dict
            config = str(config)
        return {"pipeline": "gemini-pages-v2", "model_key": self.model_key, "model_id": self.model_name,
                "configuration": config,
                "user_prompt": self.policy.user_prompt, "media_resolution": self.policy.media_resolution}

    def is_current(self, pdf_path: Path, output_file: Path) -> bool:
        """True when *output_file* is this PDF's complete text under these settings."""
        return artifact_matches(output_file, self.artifact_context(), sha256_file(pdf_path))

    def process_pdf(
        self,
        pdf_path: Path,
        output_file: Path,
        *,
        progress=None,
    ) -> PdfResult:
        """Commit complete OCR, or salvage incomplete text in ``partial/``.

        Existing text survives a failed regeneration, but its manifest is
        invalidated first so a write step cannot upload it as current output.

        Raises:
            QuotaExhaustedError: after saving whatever completed, so the caller
                can stop the batch.
        """
        invalidate_artifact(output_file)
        source_hash = sha256_file(pdf_path)
        # Parse the document once, not once per page.
        page_source = PdfPageSource(pdf_path)
        total_pages = len(page_source)
        result = PdfResult(pdf_path=pdf_path, total_pages=total_pages)
        pages: List[Tuple[int, str]] = []
        stop_error: Optional[QuotaExhaustedError] = None

        page_task = progress.add_task("[dim]  Pages", total=total_pages) if progress else None

        for page_idx in range(total_pages):
            page_num = page_idx + 1
            try:
                text = self._read_page(page_source.page_bytes(page_idx), page_num, result)
                if text and is_blank_page(text):
                    pages.append((page_num, ""))
                    result.successful_pages += 1
                    result.blank_pages.append(page_num)
                elif text and text.strip():
                    pages.append((page_num, text))
                    result.successful_pages += 1
                    if TRUNCATION_MARKER in text:
                        result.truncated_pages.append(page_num)
                else:
                    result.failed_pages.append(page_num)

            except QuotaExhaustedError as exc:
                stop_error = exc
                remaining = total_pages - page_idx
                self.console.print(
                    f"  [red]✗ {exc}[/]\n  Completed {result.successful_pages}/{total_pages} "
                    f"pages, {remaining} remaining — stopping early"
                )
                self.logger.error(
                    "Stopped during %s at page %d (%d pages completed, %d remaining): %s",
                    pdf_path.name, page_num, result.successful_pages, remaining, exc,
                )
                result.quota_exhausted = True
                break

            except Exception as exc:
                result.failed_pages.append(page_num)
                self.logger.error("Error processing page %d of %s: %s", page_num, pdf_path, exc)

            if progress and page_task is not None:
                progress.update(page_task, advance=1)

        if progress and page_task is not None:
            progress.remove_task(page_task)

        if pages:
            complete = (result.successful_pages == total_pages and not result.truncated_pages
                        and not result.fallback_pages and not result.quota_exhausted)
            destination = output_file if complete else output_file.parent / "partial" / output_file.name
            atomic_write_text(destination, _join_pages(pages))
            details = {"total_pages": total_pages, "successful_pages": result.successful_pages,
                       "failed_pages": result.failed_pages, "truncated_pages": result.truncated_pages,
                       "blank_pages": result.blank_pages}
            if result.fallback_pages:
                details["fallback_model"] = self.policy.fallback.model
                details["fallback_pages"] = result.fallback_pages
            commit_artifact(destination, context=self.artifact_context(), source_sha256=source_hash,
                            complete=complete, details=details)
            result.output_file = destination
            result.output_size = destination.stat().st_size

        self._report(result)

        if result.quota_exhausted:
            # The original, so a ServedModelMismatchError keeps its class and message.
            raise stop_error

        return result

    # ---- Reporting ---------------------------------------------------------

    def _report(self, result: PdfResult) -> None:
        name = result.pdf_path.name
        if result.quota_exhausted and result.successful_pages:
            self.console.print(
                f"  [yellow]⚠[/] {result.successful_pages}/{result.total_pages} pages "
                f"(stopped early, partial results saved)"
            )
        elif result.quota_exhausted:
            self.console.print("  [red]✗[/] Stopped before any pages completed - no output file created")
        elif not result.successful_pages:
            self.console.print(f"  [red]✗[/] All {result.total_pages} pages failed - no output file created")
        elif result.failed_pages:
            self.console.print(
                f"  [yellow]⚠[/] {result.successful_pages}/{result.total_pages} pages "
                f"([red]failed: {result.failed_pages}[/])"
            )
        else:
            self.console.print(
                f"  [green]✓[/] {result.successful_pages}/{result.total_pages} pages "
                f"({result.success_rate:.0f}%)"
            )
        if result.blank_pages:
            self.console.print(f"  [dim]Blank pages:[/] {result.blank_pages}")
        if result.fallback_pages:
            self.console.print(
                f"  [yellow]⚠[/] Pages {result.fallback_pages} were read by {self.policy.fallback.model}: "
                f"text kept in partial/, because an uploaded text records one model"
            )
        if result.output_size:
            self.console.print(f"  [dim]Output size:[/] {result.output_size:,} bytes")

        self.logger.info(
            "PDF %s: %d/%d pages successful (%.1f%%)",
            name, result.successful_pages, result.total_pages, result.success_rate,
        )
        if result.failed_pages:
            self.logger.warning("PDF %s: failed pages: %s", name, result.failed_pages)
        if result.fallback_pages:
            self.logger.warning("PDF %s: pages %s read by %s, text kept in partial/",
                                name, result.fallback_pages, self.policy.fallback.model)

    def _log_error(self, error: Exception, context: str, page_num: Optional[int]) -> None:
        page_info = f" (page {page_num})" if page_num else ""
        if isinstance(error, genai_errors.APIError):
            code = getattr(error, "code", "unknown")
            message = getattr(error, "message", str(error))
            hint = _API_ERROR_HINTS.get(code, "Check the full error log for details.")
            self.console.print(f"  [red]✗ API error{page_info}[/] - code {code}: {str(message)[:80]}")
            self.logger.error(
                "Gemini API error during %s%s\n  HTTP code: %s\n  Message: %s\n  Suggestion: %s",
                context, page_info, code, message, hint,
            )
        else:
            self.console.print(
                f"  [red]✗ Error{page_info}[/] - {type(error).__name__}: {str(error)[:80]}"
            )
            self.logger.error(
                "Error during %s%s: %s", context, page_info, error, exc_info=True
            )


_API_ERROR_HINTS = {
    429: "Reduce request frequency, or pass --rpm to throttle proactively.",
    400: "Check request parameters, content format, or file size.",
    401: "Verify GEMINI_API_KEY is valid and has proper permissions.",
    403: "Verify GEMINI_API_KEY is valid and has proper permissions.",
    404: "Verify the model name or resource exists.",
    500: "Gemini API is experiencing issues. Retry later.",
    503: "Gemini API is experiencing issues. Retry later.",
}


def is_blank_page(text: str) -> bool:
    """True when a page answer is the blank-page marker.

    Bracketed header lines beside it are tolerated: the multilingual HTR prompt
    asks every answer to open with a ``[Language: …]`` header.
    """
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return (BLANK_PAGE_MARKER in lines
            and all(line.startswith("[") and line.endswith("]") for line in lines))


def _join_pages(pages: List[Tuple[int, str]]) -> str:
    """Join page texts with markers; the first page carries no header."""
    parts: List[str] = []
    for index, (page_num, text) in enumerate(pages):
        if index == 0:
            parts.append(text)
        else:
            parts.append(f"\n\n--- Page {page_num} ---\n\n{text}")
    return "".join(parts)


@dataclass
class BatchResult:
    """Outcome of a directory of PDFs."""

    results: List[PdfResult] = field(default_factory=list)
    #: What ended the batch early, for the caller to print: an exhausted quota,
    #: or another model answering than the one asked for.
    stop_error: Optional[QuotaExhaustedError] = None
    elapsed_seconds: float = 0.0

    @property
    def quota_exhausted(self) -> bool:
        return self.stop_error is not None

    @property
    def processed(self) -> int:
        return sum(1 for r in self.results if r.ok)

    @property
    def skipped(self) -> int:
        return sum(1 for r in self.results if r.skipped)

    @property
    def failed(self) -> int:
        return len(self.results) - self.processed - self.skipped

    @property
    def total_size_mb(self) -> float:
        return sum(r.pdf_path.stat().st_size for r in self.results if r.ok) / (1024 * 1024)


def process_pdf_batch(
    processor: GeminiPageProcessor,
    pdf_files: List[Path],
    output_dir: Path,
    *,
    console: Optional[Console] = None,
    progress=None,
    force: bool = False,
) -> BatchResult:
    """Run every PDF through *processor*, stopping the batch on quota exhaustion.

    A single failing PDF must not abort the run; an exhausted quota must. A PDF
    whose text is already complete under these settings is skipped, so a run
    resumed after a stop pays only for what is left; *force* reads it again.
    """
    console = console or processor.console
    output_dir.mkdir(parents=True, exist_ok=True)
    batch = BatchResult()
    started = time.monotonic()

    pdf_task = progress.add_task("[cyan]Processing PDFs...", total=len(pdf_files)) if progress else None

    for pdf_path in pdf_files:
        if progress and pdf_task is not None:
            progress.update(pdf_task, description=f"[cyan]Processing {pdf_path.name}...")
        output_file = output_dir / f"{pdf_path.stem}.txt"

        try:
            if not force and processor.is_current(pdf_path, output_file):
                console.print(f"[dim]✓ {pdf_path.name}: already done, skipped[/]")
                processor.logger.info("PDF %s: already done, skipped", pdf_path.name)
                batch.results.append(
                    PdfResult(pdf_path=pdf_path, total_pages=0, skipped=True, output_file=output_file)
                )
            else:
                console.print()
                console.rule(f"[bold]📄 {pdf_path.name}[/]")
                console.print(f"  [dim]Size:[/] {pdf_path.stat().st_size / (1024 * 1024):.2f} MB")
                batch.results.append(processor.process_pdf(pdf_path, output_file, progress=progress))
        except QuotaExhaustedError as exc:
            batch.stop_error = exc
            batch.results.append(PdfResult(pdf_path=pdf_path, total_pages=0, quota_exhausted=True))
            processor.logger.error("Aborting the remaining PDFs: %s", exc)
            break
        except Exception as exc:
            console.print(f"[red]✗[/] Failed to process {pdf_path.name}: {exc}")
            processor.logger.error("Failed to process %s: %s", pdf_path.name, exc, exc_info=True)
            batch.results.append(PdfResult(pdf_path=pdf_path, total_pages=0))

        if progress and pdf_task is not None:
            progress.update(pdf_task, advance=1)

    batch.elapsed_seconds = time.monotonic() - started
    return batch
