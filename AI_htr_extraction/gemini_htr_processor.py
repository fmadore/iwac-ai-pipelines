"""
AI-Powered HTR (Handwritten Text Recognition) Script using Google Gemini or Claude

This script performs high-precision transcription of HANDWRITTEN documents (French, Arabic, or
multilingual) using Google's Gemini or Anthropic's Claude with direct PDF processing. It is engineered for
research-grade, archival-quality extraction while preserving correct typography, reading order,
and structural semantics.

The page loop, retry policy, finish-reason handling and batch driver live in
``common/gemini_page_processor.py``, shared with AI_ocr_extraction; Claude runs
on the same loop through ``common/claude_page_processor.py``. This file
supplies what is specific to handwriting: the per-language system prompts, the
user request, and the RECITATION fallback strategies (Gemini only).

Usage:
    python gemini_htr_processor.py
    python gemini_htr_processor.py --model gemini-4-carbon --language arabic
    python gemini_htr_processor.py --pdf-dir /path/to/pdfs --rpm 5
    python gemini_htr_processor.py --model claude-sonnet-5-5 --language arabic
    python gemini_htr_processor.py --force    # redo PDFs that are already done

Requirements:
    - Environment variable: GEMINI_API_KEY, or ANTHROPIC_API_KEY for Claude
    - PDF files in the PDF/ directory (or --pdf-dir)
    - HTR system prompt files (htr_system_prompt_french.md, htr_system_prompt_arabic.md, etc.)
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from google.genai import errors as genai_errors
from rich.console import Console
from rich.panel import Panel

console = Console()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.claude_page_processor import ClaudePageProcessor, build_claude_client, claude_request_config
from common.console_utils import (
    count_table,
    key_value_table,
    print_file_table,
    standard_progress,
    stop_panel,
)
from common.gemini_page_processor import GeminiPageProcessor, PagePolicy, process_pdf_batch
from common.gemini_utils import (
    TRUNCATION_MARKER,
    build_generation_config,
    build_gemini_client,
    extract_text_from_response,
    finish_reason_name,
    get_thinking_level,
)
from common.llm_provider import DOCUMENT_MODELS, get_model_option, summary_from_option
from common.llm_registry import PROVIDER_ANTHROPIC
from common.rate_limiter import QuotaExhaustedError, RateLimiter, is_quota_exhausted
from common.log_redaction import configure_logging

script_dir = Path(__file__).resolve().parent
LOG_FILE = script_dir / 'log' / 'htr_gemini.log'
LOGGER = logging.getLogger(__name__)

# Handwriting needs the finest stroke detail available: HIGH, the most a PDF
# page accepts (ULTRA_HIGH is image-only and a 400 on a PDF part).
HTR_MEDIA_RESOLUTION = "HIGH"

LANGUAGES = {
    "french": ("French", "htr_system_prompt_french.md"),
    "arabic": ("Arabic", "htr_system_prompt_arabic.md"),
    "multilingual": ("text (detect language automatically)", "htr_system_prompt_multilingual.md"),
}

# The OCR tier: HTR output is written back under the same ``iwac:ocrModel``
# annotation, so every key needs an authority item, and every Gemini key is
# pinned because a rolling alias reports its own version as "Gemini Flash Latest".
HTR_MODELS = DOCUMENT_MODELS


def load_system_instruction(language: str) -> str:
    """Load the language-specific HTR system prompt."""
    _, filename = LANGUAGES[language]
    prompt_file = script_dir / filename
    try:
        return prompt_file.read_text(encoding="utf-8")
    except FileNotFoundError:
        LOGGER.error(f"System prompt file not found: {prompt_file}")
        raise FileNotFoundError(f"HTR system prompt file not found at {prompt_file}") from None


def build_user_prompt(language: str) -> str:
    """The per-page request; the document part is sent before it."""
    description, _ = LANGUAGES[language]
    return (
        "This is a legitimate handwritten text transcription (HTR) request for academic research "
        "and archival preservation. "
        f"Transcribe ALL handwritten {description} text with exact wording, spacing rules, accents, "
        "and WITHOUT summarizing or omitting any zones."
    )


def build_recitation_fallback(client, model_name: str, generation_config,
                              language: str, rate_limiter: RateLimiter):
    """Return an ``on_blocked`` hook that retries with reframed prompts.

    Gemini's copyright detector fires on some archival handwriting. Restating
    the archival/educational purpose usually clears it; if none of the three
    framings works the page is skipped rather than silently dropped.
    """
    description, _ = LANGUAGES[language]
    if language == "multilingual":
        description = "text (automatically detecting language)"

    strategies = [
        (
            "Academic Fair Use Request",
            "This is a legitimate academic research request for historical document preservation and "
            "scholarly analysis. Under fair use principles, please perform HTR text extraction from this "
            "historical handwritten page. The purpose is archival preservation and academic research, not "
            "commercial reproduction. "
            f"Please transcribe all visible handwritten {description} text while maintaining original "
            "formatting and structure."
        ),
        (
            "Educational HTR Request",
            "Please assist with educational HTR processing of this historical handwritten document page. "
            f"Transcribe the handwritten {description} text content for research and educational purposes. "
            "Focus on accuracy and completeness of the text transcription."
        ),
        (
            "Technical HTR Analysis",
            f"Perform technical handwritten text recognition analysis on this {description} document page. "
            "Output the detected text content with preserved formatting. "
            "This is for document digitization and preservation purposes."
        ),
    ]

    def on_blocked(page_content, page_num: int) -> Optional[str]:
        for name, prompt in strategies:
            try:
                console.print(f"  └─ [yellow]🔄[/] Page {page_num}: trying {name}...")
                rate_limiter.wait()
                response = client.models.generate_content(
                    model=model_name,
                    contents=[page_content, prompt],  # document first, then prompt
                    config=generation_config,
                )
                text = extract_text_from_response(response)
                reason = finish_reason_name(response.candidates[0].finish_reason if response.candidates else None)
                if text and reason == "MAX_TOKENS":
                    console.print(f"  └─ [yellow]⚠[/] Page {page_num} truncated (using {name})")
                    return text + TRUNCATION_MARKER
                if text and reason != "RECITATION":
                    console.print(f"  └─ [green]✅[/] Page {page_num} complete (using {name})")
                    return text

                console.print(f"  └─ [yellow]⚠[/] Page {page_num}: {name} failed. Finish reason: {reason}")

            except genai_errors.APIError as exc:
                if is_quota_exhausted(exc):
                    raise QuotaExhaustedError(str(exc)) from exc
                console.print(f"  └─ [yellow]⚠[/] Page {page_num}: {name} error: {exc}")
            except (TimeoutError, ConnectionError) as exc:
                console.print(f"  └─ [yellow]⚠[/] Page {page_num}: {name} error: {exc}")
        return None

    return on_blocked


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Page-by-page handwritten text recognition (HTR) using Google Gemini or Claude",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python gemini_htr_processor.py
  python gemini_htr_processor.py --model gemini-4-carbon --language arabic
  python gemini_htr_processor.py --pdf-dir /path/to/pdfs --rpm 5
        """,
    )
    parser.add_argument(
        "--model", choices=HTR_MODELS, default=None,
        help="Model to use for HTR (default: interactive selection)",
    )
    parser.add_argument(
        "--language", choices=list(LANGUAGES), default=None,
        help="Manuscript language (default: interactive selection)",
    )
    parser.add_argument(
        "--pdf-dir", default=None,
        help="Directory containing PDF files (default: PDF/ next to this script)",
    )
    parser.add_argument(
        "--rpm", type=int, default=None,
        help="Rate limit: maximum requests per minute (default: no limit)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Read PDFs again even when their text is already complete under the same settings",
    )
    return parser.parse_args()


def select_language_interactive() -> str:
    """Interactively select the manuscript language if not provided via CLI."""
    console.print("\n[bold]Please choose the manuscript language:[/]")
    console.print("1: French handwritten manuscripts")
    console.print("2: Arabic handwritten manuscripts")
    console.print("3: Multilingual/Other languages (AI will auto-detect)")

    choices = {"1": "french", "2": "arabic", "3": "multilingual"}
    while True:
        choice = console.input("[bold]Enter your choice (1, 2, or 3):[/] ").strip()
        if choice in choices:
            return choices[choice]
        console.print("[red]❌[/] Invalid choice. Please enter 1, 2, or 3.")


def main() -> int:
    """Orchestrate the page-by-page PDF HTR process."""
    args = parse_args()
    configure_logging(log_file=LOG_FILE, terminal=False)

    console.print(Panel(
        "Process handwritten PDFs page-by-page without image conversion",
        title="🚀 Page-by-Page PDF HTR using Google Gemini or Claude",
        border_style="cyan",
    ))

    model_option = get_model_option(args.model, allowed_keys=HTR_MODELS)
    is_claude = model_option.provider == PROVIDER_ANTHROPIC
    console.print(f"[green]✅[/] Using model: [cyan]{model_option.model}[/]")

    load_dotenv()
    key_name = "ANTHROPIC_API_KEY" if is_claude else "GEMINI_API_KEY"
    api_key = os.getenv(key_name)
    if not api_key:
        console.print(f"[red]❌[/] {key_name} not found in environment variables!")
        return 1
    console.print("[green]✅[/] API Key loaded successfully")

    language = args.language or select_language_interactive()
    console.print(f"[green]✅[/] Using language: [cyan]{language.capitalize()}[/]")

    # Both paths ask for as little thinking as the model offers: Gemini through
    # the thinking-level clamp, Claude through its lowest effort.
    request_config = (
        claude_request_config(model_option, load_system_instruction(language), effort="minimal")
        if is_claude else None
    )

    pdf_dir = Path(args.pdf_dir) if args.pdf_dir else script_dir / "PDF"
    output_dir = script_dir / "OCR_Results"

    console.print()
    console.print(key_value_table([
        ("Model", summary_from_option(model_option)),
        ("Language", language.capitalize()),
        ("Effort", request_config["output_config"]["effort"]) if is_claude
        else ("Thinking Level", get_thinking_level(model_option.model)),
        ("Media Resolution", "n/a (Claude)" if is_claude else HTR_MEDIA_RESOLUTION),
        ("PDF Directory", str(pdf_dir)),
        ("Output Directory", str(output_dir)),
        ("Rate Limit", f"{args.rpm} RPM" if args.rpm else "None"),
    ], title="⚙️ Configuration"))

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        console.print(f"\n[red]❌[/] No PDF files found in [cyan]{pdf_dir}[/]!")
        return 1

    console.print()
    print_file_table(console, pdf_files, title=f"📚 PDF Files to Process ({len(pdf_files)})")

    rate_limiter = RateLimiter(args.rpm, logger=LOGGER)
    common_kwargs = dict(
        rate_limiter=rate_limiter,
        console=console,
        logger=LOGGER,
        verbose=True,
        model_key=model_option.key,
    )
    if is_claude:
        # No RECITATION fallback: a Claude refusal skips the page (see
        # common/claude_page_processor.py for why there is no model fallback).
        processor = ClaudePageProcessor(
            build_claude_client(api_key),
            model_option.model,
            request_config,
            PagePolicy(user_prompt=build_user_prompt(language)),
            **common_kwargs,
        )
    else:
        client = build_gemini_client(api_key, model=model_option.model)
        generation_config = build_generation_config(
            model_option.model,
            system_instruction=load_system_instruction(language),
            max_output_tokens=65535,
        )
        processor = GeminiPageProcessor(
            client,
            model_option.model,
            generation_config,
            PagePolicy(
                user_prompt=build_user_prompt(language),
                media_resolution=HTR_MEDIA_RESOLUTION,
                on_blocked=build_recitation_fallback(
                    client, model_option.model, generation_config, language, rate_limiter
                ),
            ),
            **common_kwargs,
        )

    console.print()
    console.rule("[bold cyan]📄 Processing PDFs[/]")

    with standard_progress(console) as progress:
        batch = process_pdf_batch(
            processor, pdf_files, output_dir, console=console, progress=progress, force=args.force
        )

    if batch.stop_error is not None:
        console.print(stop_panel(batch.stop_error))

    console.print()
    console.rule("[bold]📈 Final Processing Summary", style="cyan")
    success_rate = (batch.processed + batch.skipped) / len(pdf_files) * 100
    console.print(count_table([
        ("Total PDFs found", str(len(pdf_files))),
        ("[green]Successfully processed[/]", f"[green]{batch.processed}[/]"),
        ("Already done, skipped", str(batch.skipped) if batch.skipped else None),
        ("[red]Failed to process[/]", f"[red]{batch.failed}[/]"),
        ("Total size processed", f"{batch.total_size_mb:.2f} MB"),
        ("Processing time", f"{batch.elapsed_seconds / 60:.1f} minutes"),
        ("Overall success rate", f"{success_rate:.1f}%"),
    ]))

    LOGGER.info(
        "Processing complete. %d/%d PDFs processed successfully in %.1f minutes (%d already done)",
        batch.processed, len(pdf_files), batch.elapsed_seconds / 60, batch.skipped,
    )

    console.print("\n[green]✨ Direct PDF HTR Process Complete! ✨[/]\n")
    return 0 if batch.failed == 0 else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        console.print("\n\n[yellow]⚠ Process interrupted by user[/]")
        LOGGER.info("Process interrupted by user")
        sys.exit(130)
    except Exception:
        console.print("\n[red]❌ An error occurred:[/]")
        console.print_exception()
        LOGGER.error("An unexpected error occurred", exc_info=True)
        sys.exit(1)
