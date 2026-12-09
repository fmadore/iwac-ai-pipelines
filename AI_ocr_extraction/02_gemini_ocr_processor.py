"""
AI-Powered Direct PDF Processing using Google Gemini or Claude (Page-by-Page)

This script performs high-precision OCR on PDF documents by sending them directly to Gemini
or Claude page-by-page, without converting to images first. This leverages Gemini's native PDF understanding
while maintaining precise control over page-by-page extraction.

The page loop, retry policy, finish-reason handling and batch driver live in
``common/gemini_page_processor.py``, shared with AI_htr_extraction; Claude runs
on the same loop through ``common/claude_page_processor.py``. This file
supplies only what is specific to printed-page OCR: the system prompt, the user
request, and the generation settings.

Usage:
    python 02_gemini_ocr_processor.py
    python 02_gemini_ocr_processor.py --model gemini-4-carbon --rpm 5
    python 02_gemini_ocr_processor.py --model claude-sonnet-5-5

Requirements:
    - Environment variable: GEMINI_API_KEY, or ANTHROPIC_API_KEY for Claude
    - PDF files in the PDF/ directory
    - OCR system prompt in ocr_system_prompt.md

Model Selection (``DOCUMENT_MODELS``):
    * Gemini 3.8 Flash — fast, cost-effective
    * Gemini 4 Hydrogen — Gemini 4 fast tier
    * Gemini 4 Neon — between Hydrogen and Carbon
    * Gemini 4 Carbon — Gemini 4 strongest model, for complex layouts and poor scans
    All four run at LOW thinking, the shallowest rung each has.
    * Claude Sonnet 5.5 — Anthropic API, uses LOW effort (its lowest)

Advantages over image-based approach:
    - No Poppler dependency needed
    - Better document structure understanding
    - Processes images, diagrams, and tables natively
    - Simpler pipeline with fewer conversions
    - Page-by-page processing for better control
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

console = Console()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.console_utils import count_table, key_value_table, print_file_table, standard_progress
from common.claude_page_processor import ClaudePageProcessor, build_claude_client, claude_request_config
from common.gemini_page_processor import GeminiPageProcessor, PagePolicy, process_pdf_batch
from common.gemini_utils import build_generation_config, build_gemini_client, get_thinking_level
from common.llm_provider import DOCUMENT_MODELS, LLMConfig, get_model_option, summary_from_option
from common.llm_registry import PROVIDER_ANTHROPIC
from common.rate_limiter import RateLimiter
from common.log_redaction import configure_logging

script_dir = Path(__file__).resolve().parent
LOG_FILE = script_dir / 'log' / 'ocr_gemini_pdf.log'

# User request sent alongside each page; the system instruction carries the
# detailed OCR rules.
OCR_USER_PROMPT = (
    "Please perform complete OCR transcription of this single page. "
    "Extract all visible text maintaining original formatting and structure."
)

# Archival newspaper scans are dense and often degraded: always the highest
# resolution a PDF page accepts. That is HIGH — ULTRA_HIGH is image-only and a
# 400 on a PDF part. Set on the policy, so the inline and Files API paths agree.
OCR_MEDIA_RESOLUTION = "HIGH"


def load_system_instruction() -> str:
    """Load the OCR system prompt that carries the detailed extraction rules."""
    prompt_file = script_dir / "ocr_system_prompt.md"
    try:
        return prompt_file.read_text(encoding="utf-8")
    except FileNotFoundError:
        logging.error(f"System prompt file not found: {prompt_file}")
        raise FileNotFoundError(f"OCR system prompt file not found at {prompt_file}") from None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Page-by-page OCR of PDFs using Google Gemini or Claude."
    )
    parser.add_argument(
        "--model", choices=DOCUMENT_MODELS, default=None,
        help="Model to use (default: interactive selection)",
    )
    parser.add_argument(
        "--pdf-dir", type=Path, default=None,
        help="Directory containing PDF files (default: PDF/ next to this script)",
    )
    parser.add_argument(
        "--rpm", type=int, default=None,
        help="Requests per minute limit (e.g. 5 for free tier)",
    )
    return parser.parse_args()


def main() -> int:
    """Orchestrate the page-by-page PDF OCR process."""
    args = parse_args()
    configure_logging(log_file=LOG_FILE, terminal=False)

    console.print(Panel(
        "[bold]AI-Powered PDF OCR using Google Gemini or Claude[/bold]\n"
        "Processes PDFs page-by-page with native document understanding",
        title="📄 OCR Processor",
        border_style="cyan",
    ))

    console.print()
    console.rule("[bold cyan]🤖 Model Selection[/]")
    model_option = get_model_option(args.model, allowed_keys=DOCUMENT_MODELS)
    is_claude = model_option.provider == PROVIDER_ANTHROPIC

    load_dotenv()
    key_name = "ANTHROPIC_API_KEY" if is_claude else "GEMINI_API_KEY"
    api_key = os.getenv(key_name)
    if not api_key:
        console.print(f"[red]✗[/] {key_name} not found in environment variables!")
        return 1
    console.print("[green]✓[/] API Key loaded successfully")

    # OCR runs at the model's default temperature: Google recommends sending none
    # for Gemini 3, because a lowered one can make the model loop — on a page scan
    # that shows up as the same line repeating until max_output_tokens.
    #
    # Ask for the shallowest thinking there is and let the registry's clamp find
    # it: thinking cannot be disabled on any of these models, and which rungs
    # exist is per-model and changes between releases (Gemini 3.7 Flash dropped
    # MINIMAL; Gemma 4 has only MINIMAL and HIGH). Naming the rung here is how
    # this line used to encode "Flash means MINIMAL", which stopped being true.
    #
    # Claude's equivalent is the lowest effort it has, asked for the same way.
    if is_claude:
        request_config = claude_request_config(model_option, load_system_instruction(), effort="minimal")
        depth = ("Effort", request_config["output_config"]["effort"])
    else:
        llm_config = LLMConfig(
            thinking_level=get_thinking_level(model_option.model, "MINIMAL"),
        )
        depth = ("Thinking Level", get_thinking_level(model_option.model, llm_config.thinking_level))

    console.print(key_value_table([
        ("Model", summary_from_option(model_option)),
        depth,
        ("Media Resolution", "n/a (Claude)" if is_claude else OCR_MEDIA_RESOLUTION),
        ("Rate Limit", f"{args.rpm} RPM" if args.rpm else "None"),
    ]))

    pdf_dir = args.pdf_dir or (script_dir / "PDF")
    output_dir = script_dir / "OCR_Results"

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        console.print(f"[red]✗[/] No PDF files found in {pdf_dir}!")
        return 1

    console.print()
    print_file_table(console, pdf_files, title=f"📚 PDF Files to Process ({len(pdf_files)})")

    common_kwargs = dict(
        rate_limiter=RateLimiter(args.rpm, logger=logging.getLogger(__name__)),
        console=console,
        logger=logging.getLogger(__name__),
        model_key=model_option.key,
    )
    if is_claude:
        processor = ClaudePageProcessor(
            build_claude_client(api_key),
            model_option.model,
            request_config,
            PagePolicy(user_prompt=OCR_USER_PROMPT),
            **common_kwargs,
        )
    else:
        processor = GeminiPageProcessor(
            build_gemini_client(api_key, model=model_option.model),
            model_option.model,
            build_generation_config(
                model_option.model,
                thinking_level=llm_config.thinking_level,
                system_instruction=load_system_instruction(),
            ),
            PagePolicy(user_prompt=OCR_USER_PROMPT, media_resolution=OCR_MEDIA_RESOLUTION),
            **common_kwargs,
        )
    console.print("[green]✓[/] Processor initialized")

    console.print()
    console.rule("[bold cyan]📄 Processing PDFs[/]")

    with standard_progress(console) as progress:
        batch = process_pdf_batch(processor, pdf_files, output_dir, console=console, progress=progress)

    if batch.quota_exhausted:
        console.print(Panel(
            "[red bold]API quota exhausted — stopping all processing.[/]\n"
            "Partial results (if any) have been saved.\n"
            "Wait for your quota to reset or upgrade your plan.",
            title="Quota Exhausted",
            border_style="red",
        ))

    success_rate = (batch.processed / len(pdf_files) * 100) if pdf_files else 0
    console.print()
    console.print(count_table([
        ("Total PDFs", str(len(pdf_files))),
        ("[green]Successful[/]", f"[green]{batch.processed}[/]"),
        ("[red]Failed[/]", f"[red]{batch.failed}[/]"),
        ("Total Size", f"{batch.total_size_mb:.2f} MB"),
        ("Processing Time", f"{batch.elapsed_seconds / 60:.1f} minutes"),
        ("Success Rate", f"{success_rate:.1f}%"),
    ], title="📈 Processing Summary"))

    logging.info(
        "Processing complete. %d/%d PDFs processed successfully in %.1f minutes",
        batch.processed, len(pdf_files), batch.elapsed_seconds / 60,
    )

    console.print(Panel(
        f"[green]✓[/] Processed {batch.processed}/{len(pdf_files)} PDFs successfully",
        title="✨ OCR Complete",
        border_style="green",
    ))
    return 0 if batch.failed == 0 else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        console.print("\n[yellow]⚠[/] Process interrupted by user")
        logging.info("Process interrupted by user")
        sys.exit(130)
    except Exception as e:
        console.print(f"\n[red]✗[/] An error occurred: {e}")
        logging.error(f"An error occurred: {e}", exc_info=True)
        sys.exit(1)
