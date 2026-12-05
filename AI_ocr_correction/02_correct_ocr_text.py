"""
OCR Text Correction Pipeline using LLM Provider

This script uses the shared LLM provider to correct and improve OCR text output.
It processes text files containing raw OCR output, applies AI-powered corrections,
and saves the improved versions while handling large texts through chunking.

Any model of ``TEXT_FULL_MODELS`` via --model, among them:
- deepseek-v4-flash-0731 (default): DeepSeek official Flash release via OpenRouter
- gemini-3.8-flash: Gemini Flash, version-pinned
- gemini-4-hydrogen: Gemini 4 fast tier
- gemini-4-neon: Gemini 4 between Hydrogen and Carbon
- gemini-4-carbon: Gemini 4 strongest model, for the hardest pages
- gpt-6-luna: OpenAI GPT-6 Luna - cost-optimized tier
- gpt-6.2-sol: OpenAI GPT-6.2 Sol - large tier
- gpt-6.2-astra: OpenAI GPT-6.2 Astra - most capable tier
- mistral-large-4: Mistral Large 4
"""

import argparse
import re
import sys
import logging
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.llm_provider import (
    DEFAULT_TEXT_MODEL_KEY,
    LEGACY_CLI_MODEL_KEYS,
    TEXT_FULL_MODELS,
    LLMConfig,
    build_llm_client,
    get_model_option,
    summary_from_option,
)
from common.console_utils import standard_progress
from common.llm_registry import PROVIDER_GEMINI, clamp_thinking_level
from common.log_redaction import configure_logging
from common.artifacts import artifact_matches, invalidate_artifact, commit_artifact
from common.checkpoint import sha256_file, sha256_text, atomic_write_text
from common.llm_provider import TruncatedOutputError
from common.rate_limiter import QuotaExhaustedError, is_quota_exhausted
from common.run_context import model_context

# Load environment variables from .env file

# Initialize Rich console
console = Console()

# Allowed models for this pipeline
ALLOWED_MODELS = TEXT_FULL_MODELS
LEGACY_MODELS = LEGACY_CLI_MODEL_KEYS


def get_system_instruction() -> str:
    """
    Load the OCR correction system prompt from markdown file.
    
    Returns:
        str: System instruction for OCR correction
    """
    script_dir = Path(__file__).resolve().parent
    prompt_file = script_dir / "ocr_correction_prompt.md"
    
    try:
        return prompt_file.read_text(encoding="utf-8")
    except FileNotFoundError:
        console.print(f"[red]✗[/] Prompt file not found: {prompt_file}")
        raise


def correct_text_with_llm(client, text: str, system_prompt: str) -> str:
    """
    Use LLM to correct OCR errors and improve text formatting.
    
    Args:
        client: Initialized LLM client from llm_provider
        text: Raw OCR text to be corrected
        system_prompt: System instruction for OCR correction
        
    Returns:
        str: Corrected and improved text
    """
    if not text or not text.strip():
        return text
    
    user_prompt = (
        "Here is the OCR text that needs correction. "
        "Analyze the structure, fix errors, and ensure proper formatting:\n\n"
        f"{text}"
    )
    
    try:
        return client.generate(system_prompt, user_prompt)
    except Exception as e:
        # Do NOT fall back to the original text: the caller would save it to
        # Corrected_TXT/ and step 03 would upload uncorrected text to Omeka.
        if is_quota_exhausted(e):
            raise QuotaExhaustedError(str(e)) from e
        console.print(f"[red]✗[/] Error during API call: {e}")
        if isinstance(e, TruncatedOutputError):
            console.print("  [dim]Rerun with a smaller --max-length; nothing was saved for this file.[/]")
        raise

def split_text(text: str, max_chars: int = 200000) -> list[str]:
    """
    Split long texts into manageable chunks for LLM processing.
    
    This function implements intelligent text splitting that:
    - Respects sentence boundaries where possible
    - Handles extremely long sentences by splitting on word boundaries
    - Ensures chunks stay within character limits
    
    Args:
        text: Input text to be split
        max_chars: Maximum characters per chunk (default: 200000)
        
    Returns:
        List of text chunks ready for processing
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    # If text is shorter than limit, return as single chunk
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current = ""

    # Split on paragraph boundaries, keeping the separators so the original
    # layout survives chunking.
    for part in re.split(r"(\n{2,})", text):
        if len(current) + len(part) <= max_chars:
            current += part
            continue
        if current:
            chunks.append(current)
            current = ""
        # Paragraph longer than the limit: fall back to word-boundary splits
        while len(part) > max_chars:
            cut = part.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            chunks.append(part[:cut])
            part = part[cut:].lstrip(" ")
        current = part

    if current:
        chunks.append(current)

    return chunks


def process_file(
    client,
    input_file_path: Path,
    output_file_path: Path,
    system_prompt: str,
    max_length: int,
) -> tuple[bool, str]:
    """
    Process a single text file through the OCR correction pipeline.
    
    Args:
        client: Initialized LLM client
        input_file_path: Path to input text file
        output_file_path: Path where corrected text will be saved
        system_prompt: System instruction for OCR correction
        max_length: Maximum text length before chunking is required
        
    Returns:
        Tuple of (success: bool, message: str)
    """
    try:
        original_text = input_file_path.read_text(encoding="utf-8")
        
        if not original_text.strip():
            return False, "Empty file"
        
        if len(original_text) > max_length:
            chunks = split_text(original_text, max_length)
            corrected_chunks = [
                correct_text_with_llm(client, chunk, system_prompt)
                for chunk in chunks
            ]
            corrected_text = "\n\n".join(chunk.strip("\n") for chunk in corrected_chunks)
        else:
            corrected_text = correct_text_with_llm(client, original_text, system_prompt)
        
        if not corrected_text.strip():
            return False, "Empty model response"
        atomic_write_text(output_file_path, corrected_text)
        return True, "Success"
        
    except QuotaExhaustedError:
        raise
    except Exception as e:
        return False, str(e)


def process_txt_files(
    client,
    input_dir: Path,
    output_dir: Path,
    system_prompt: str,
    max_length: int = 200000,
    *, context: dict | None = None, force: bool = False,
) -> tuple[int, int]:
    """
    Process all text files in a directory through the OCR correction pipeline.
    
    Args:
        client: Initialized LLM client
        input_dir: Directory containing input text files
        output_dir: Directory where corrected files will be saved
        system_prompt: System instruction for OCR correction
        max_length: Maximum text length before chunking is required
        
    Returns:
        Tuple of (success_count, error_count)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    context = context or {"pipeline": "ocr-correction-v1", "prompt_sha256": sha256_text(system_prompt), "max_length": max_length}
    
    txt_files = sorted(input_dir.glob("*.txt"))
    
    if not txt_files:
        console.print("[yellow]⚠[/] No .txt files found in input directory")
        return 0, 0
    
    success_count = 0
    error_count = 0
    
    with standard_progress(console) as progress:
        task = progress.add_task("Processing files...", total=len(txt_files))
        
        for index, txt_file in enumerate(txt_files):
            output_file = output_dir / txt_file.name
            source_hash = sha256_file(txt_file)
            if not force and artifact_matches(output_file, context, source_hash):
                success_count += 1
                progress.update(task, advance=1)
                continue
            invalidate_artifact(output_file)
            try:
                success, message = process_file(client, txt_file, output_file, system_prompt, max_length)
            except QuotaExhaustedError:
                console.print("[red]Quota exhausted; completed files are safe to resume.[/]")
                return success_count, error_count + len(txt_files) - index
            
            if success:
                commit_artifact(output_file, context=context, source_sha256=source_hash)
                success_count += 1
            else:
                error_count += 1
                console.print(f"[red]✗[/] {txt_file.name}: {message}")
            
            progress.update(task, advance=1, description=f"Processing {txt_file.name}")
    
    return success_count, error_count


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Correct OCR text using AI models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        choices=ALLOWED_MODELS + LEGACY_MODELS,
        default=DEFAULT_TEXT_MODEL_KEY,
        help=f"AI model to use for correction (default: {DEFAULT_TEXT_MODEL_KEY})",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Input directory containing .txt files (default: ./TXT)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for corrected files (default: ./Corrected_TXT)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=200000,
        help="Maximum text length before chunking (default: 200000)",
    )
    parser.add_argument("--force", action="store_true", help="Regenerate even matching corrected files.")
    args = parser.parse_args()
    if args.max_length <= 0:
        parser.error("--max-length must be positive")
    return args


def main():
    """
    Main execution function that orchestrates the OCR correction process.
    
    Sets up directories, initializes the LLM client, and processes all text files
    while providing rich console output for progress and status.
    """
    configure_logging(logging.WARNING)
    args = parse_args()
    
    # Display welcome banner
    console.print(
        Panel(
            "[bold]OCR Text Correction Pipeline[/bold]\n\n"
            "Corrects OCR errors in text files using AI models.\n"
            "Preserves historical authenticity while fixing technical artifacts.",
            title="📝 OCR Correction",
            border_style="cyan",
        )
    )
    
    # Get script directory for default paths
    script_dir = Path(__file__).resolve().parent
    input_dir = args.input_dir or (script_dir / "TXT")
    output_dir = args.output_dir or (script_dir / "Corrected_TXT")
    
    # Get model selection
    try:
        model_option = get_model_option(args.model, allowed_keys=ALLOWED_MODELS)
    except ValueError as e:
        console.print(f"[red]✗[/] {e}")
        sys.exit(1)
    
    # "minimal" means "as little as this model offers": the provider adapter
    # snaps it to the nearest level the chosen model accepts, so no model name
    # is tested here. Temperature is deliberately absent — it is set per model
    # in MODEL_REGISTRY from each vendor's guidance, and forcing it low is a
    # documented cause of looping.
    config = LLMConfig(thinking_level="minimal")
    
    # Display configuration
    console.rule("[bold cyan]Configuration")
    
    config_table = Table(box=box.ROUNDED, show_header=False)
    config_table.add_column("Setting", style="dim")
    config_table.add_column("Value", style="green")
    config_table.add_row("Model", summary_from_option(model_option))
    config_table.add_row("Input Directory", str(input_dir))
    config_table.add_row("Output Directory", str(output_dir))
    config_table.add_row("Max Chunk Length", f"{args.max_length:,} chars")
    if model_option.provider == PROVIDER_GEMINI:
        effective = clamp_thinking_level(model_option.model, config.thinking_level)
        config_table.add_row("Thinking Level", f"{effective} (shallowest this model offers)")
    console.print(config_table)
    console.print()
    
    # Validate input directory
    if not input_dir.exists():
        console.print(f"[red]✗[/] Input directory not found: {input_dir}")
        sys.exit(1)
    
    # Count files
    txt_files = list(input_dir.glob("*.txt"))
    console.print(f"[cyan]📁[/] Found [bold]{len(txt_files)}[/bold] text files to process")
    console.print()
    
    if not txt_files:
        console.print("[yellow]⚠[/] No files to process. Exiting.")
        sys.exit(0)
    
    # Initialize LLM client
    console.print("[cyan]🔌[/] Initializing LLM client...")
    try:
        client = build_llm_client(model_option, config=config)
    except RuntimeError as e:
        console.print(f"[red]✗[/] Failed to initialize client: {e}")
        sys.exit(1)
    
    # Load system prompt
    system_prompt = get_system_instruction()
    console.print(f"[green]✓[/] System prompt loaded ({len(system_prompt):,} chars)")
    console.print()
    
    # Process files
    console.rule("[bold cyan]Processing Files")
    success_count, error_count = process_txt_files(
        client, input_dir, output_dir, system_prompt, args.max_length,
        context={"pipeline": "ocr-correction-v1", **model_context(model_option, config),
                 "prompt_sha256": sha256_text(system_prompt), "max_length": args.max_length,
                 "thinking_level": "minimal"}, force=args.force,
    )
    
    # Display summary
    console.print()
    console.rule("[bold cyan]Summary")
    
    summary_table = Table(box=box.ROUNDED, show_header=False)
    summary_table.add_column("Metric", style="dim")
    summary_table.add_column("Value")
    summary_table.add_row("Total Files", str(len(txt_files)))
    summary_table.add_row("Successful", f"[green]{success_count}[/]")
    summary_table.add_row("Failed", f"[red]{error_count}[/]" if error_count else "[green]0[/]")
    summary_table.add_row("Output Location", str(output_dir))
    console.print(summary_table)
    
    if error_count == 0:
        console.print(
            Panel(
                f"[green]✓ All {success_count} files corrected successfully![/]",
                border_style="green",
            )
        )
    else:
        console.print(
            Panel(
                f"[yellow]⚠ Completed with {error_count} error(s)[/]",
                border_style="yellow",
            )
        )


    return int(error_count > 0)


if __name__ == "__main__":
    sys.exit(main())
