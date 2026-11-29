"""Bilingual (French + English) summary generation using the shared text-model registry.

Each document is read once and rendered twice: ``summary_fr`` and ``summary_en``
report the same facts, each idiomatic in its own language. Step 03 writes them to
``bibo:shortDescription`` as two ``@language``-tagged literals on one property.

Optimized for cost-effective document summarization with low reasoning effort.
"""

import argparse
import os
import sys
import logging
import threading
from dataclasses import replace
from pathlib import Path
from typing import Optional, Tuple
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.llm_provider import (  # noqa: E402
    LEGACY_CLI_MODEL_KEYS,
    TEXT_ECONOMY_MODELS,
    BaseLLMClient,
    LLMConfig,
    build_llm_client,
    get_model_option,
    summary_from_option,
)
from common.checkpoint import (  # noqa: E402
    CheckpointMismatch,
    JsonCheckpoint,
    atomic_write_text,
    sha256_text,
)
from common.log_redaction import configure_logging
from common.artifacts import artifact_matches, commit_artifact, invalidate_artifact
from common.run_context import model_context
from common.console_utils import standard_progress
from common.outcomes import pool_until_quota
from common.rate_limiter import QuotaExhaustedError

# ------------------------------------------------------------------
# Setup
# ------------------------------------------------------------------
console = Console()

# Restricted to the cost-effective tiers — summarization does not need a flagship.
ALLOWED_MODEL_KEYS = TEXT_ECONOMY_MODELS
LEGACY_MODEL_KEYS = LEGACY_CLI_MODEL_KEYS

#: This pipeline pins its own default rather than taking the shared
#: ``DEFAULT_TEXT_MODEL_KEY``. Both are in ``TEXT_ECONOMY_MODELS``; Luna is
#: chosen for throughput — the measured full-corpus sentiment pass ran 2.7 h on
#: Luna against 31.5 h on DeepSeek V4 Flash 0731, which has no middle reasoning
#: level and rounds up to ``high``. Override with ``--model``.
DEFAULT_MODEL_KEY = "gpt-6-luna"

#: Written as ``@language`` on the two Omeka literals in step 03.
FRENCH_DIR = "Summaries_FR_TXT"
ENGLISH_DIR = "Summaries_EN_TXT"

#: Concurrent model calls. Summarization is one independent request per file, so
#: this is pure wall-clock: a serial corpus pass is ~4 s x 12,305 = ~14 hours.
#: Kept modest because the ceiling is the provider's rate limit, not the CPU —
#: raise with --workers if your account's limits allow.
DEFAULT_WORKERS = 6


class BilingualSummary(BaseModel):
    """The two renderings of one reading of a document."""

    summary_fr: str = Field(description="Résumé en français, quelques phrases concises.")
    summary_en: str = Field(description="The same summary in English, idiomatic.")

# ------------------------------------------------------------------
# Prompt Loading
# ------------------------------------------------------------------
def load_prompt_template() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_file = os.path.join(script_dir, 'summary_prompt.md')
    try:
        with open(prompt_file, 'r', encoding='utf-8') as f:
            content = f.read()
        if '{text}' not in content:
            logging.warning("Prompt template missing '{text}' placeholder.")
        return content
    except FileNotFoundError:
        raise FileNotFoundError(f"Prompt template not found: {prompt_file}") from None
    except Exception as e:
        raise RuntimeError(f"Failed to read prompt template {prompt_file}: {e}") from e

def split_prompt_template(template: str) -> str:
    """Return the instruction portion of the template for the system prompt.

    The template ends with a '**Texte:** {text}' block that belongs in the
    user message; sending the whole template as the system prompt duplicated
    every instruction on every request.
    """
    instructions = template.split('{text}')[0]
    instructions = instructions.rstrip()
    for suffix in ('**Texte:**', '---'):
        if instructions.endswith(suffix):
            instructions = instructions[: -len(suffix)].rstrip()
    return instructions


# ------------------------------------------------------------------
# Generation Helper
# ------------------------------------------------------------------
def _clean(summary: str) -> str:
    """Strip the stray markdown emphasis models emit despite the prompt."""
    return summary.strip().replace('*', '')


def generate_summary(
    llm_client: BaseLLMClient, text: str, system_prompt: str
) -> Optional[Tuple[str, str]]:
    """Generate the French and English summaries of *text*.

    Returns ``(french, english)``, or ``None`` when either is missing — a pair
    with one empty half is a failed generation, not a partial success, because
    step 03 would then write a single-language value and mark the item done.
    """
    if not text.strip():
        return None
    user_prompt = f"**Texte:**\n{text}"
    try:
        result = llm_client.generate_structured(system_prompt, user_prompt, BilingualSummary)
    except QuotaExhaustedError:
        raise  # stops the run; summaries already written are kept
    except Exception as exc:
        logging.error(f"Summary generation error: {exc}")
        return None

    french, english = _clean(result.summary_fr), _clean(result.summary_en)
    if not french or not english:
        missing = "French" if not french else "English"
        logging.error(f"Model returned no {missing} summary.")
        return None
    return french, english

# ------------------------------------------------------------------
# File Processing
# ------------------------------------------------------------------
def process_txt_files(
    llm_client: BaseLLMClient,
    input_dir: str,
    french_dir: str,
    english_dir: str,
    system_prompt: str,
    checkpoint: JsonCheckpoint,
    workers: int = 1,
) -> tuple[int, int, int]:
    """Process text files, resuming only exact input/provenance matches.

    Files are independent, so *workers* > 1 simply overlaps the model calls.
    The checkpoint is guarded by a lock: ``mark()`` rewrites the whole manifest,
    and two threads doing that at once would interleave into a corrupt file.
    """
    if not os.path.exists(input_dir):
        checkpoint.entries.clear()
        checkpoint.save()
        console.print(f"[red]✗[/red] Input directory not found: {input_dir}")
        return 0, 1, 0
    os.makedirs(french_dir, exist_ok=True)
    os.makedirs(english_dir, exist_ok=True)
    txt_files = sorted(f for f in os.listdir(input_dir) if f.endswith('.txt'))
    checkpoint.entries = {key: value for key, value in checkpoint.entries.items() if key in txt_files}
    checkpoint.save()
    if not txt_files:
        console.print("[yellow]⚠[/yellow] No .txt files to process.")
        return 0, 0, 0

    console.print(
        f"\n[cyan]📁 Processing {len(txt_files)} files[/cyan]"
        f"{f' [dim]({workers} workers)[/dim]' if workers > 1 else ''}\n"
    )

    checkpoint_lock = threading.Lock()

    def handle(fname: str) -> str:
        """Return 'success', 'error' or 'skipped' for one file."""
        input_path = os.path.join(input_dir, fname)
        french_path = os.path.join(french_dir, fname)
        english_path = os.path.join(english_dir, fname)

        with open(input_path, 'r', encoding='utf-8') as infile:
            original_text = infile.read()
        if not original_text.strip():
            with checkpoint_lock:
                checkpoint.invalidate(fname)
            invalidate_artifact(Path(french_path))
            console.print(f"  [yellow]⚠[/yellow] Skipped (empty): {fname}")
            return "error"

        source_fingerprint = sha256_text(original_text)
        # Both halves must be on disk: a run interrupted between the two writes
        # must regenerate, not resume with a missing translation.
        with checkpoint_lock:
            resumable = checkpoint.matches(fname, source_fingerprint)
        if resumable and artifact_matches(Path(french_path), checkpoint.context, source_fingerprint):
            return "skipped"

        with checkpoint_lock:
            checkpoint.invalidate(fname)
        invalidate_artifact(Path(french_path))

        summary = generate_summary(llm_client, original_text, system_prompt)
        if not summary:
            console.print(f"  [red]✗[/red] No summary: {fname}")
            return "error"

        french, english = summary
        atomic_write_text(Path(french_path), french)
        atomic_write_text(Path(english_path), english)
        commit_artifact(Path(french_path), context=checkpoint.context,
                        source_sha256=source_fingerprint, companions=[Path(english_path)])
        with checkpoint_lock:
            checkpoint.mark(fname, source_fingerprint)
        return "success"

    success_count = 0
    error_count = 0
    skipped_count = 0

    def tally(fname: str, outcome: str) -> None:
        nonlocal success_count, error_count, skipped_count
        if outcome == "success":
            success_count += 1
        elif outcome == "skipped":
            skipped_count += 1
        elif outcome == "error":
            error_count += 1

    # A corpus pass runs for hours, so the remaining-time column earns its place.
    with standard_progress(console, show_eta=True) as progress:
        task = progress.add_task("[cyan]Generating summaries", total=len(txt_files))
        if workers <= 1:
            for fname in txt_files:
                try:
                    tally(fname, handle(fname))
                except QuotaExhaustedError:
                    raise
                except Exception as e:
                    console.print(f"  [red]✗[/red] Error processing {fname}: {e}")
                    error_count += 1
                progress.advance(task)
            return success_count, error_count, skipped_count

        for fname, outcome, e in pool_until_quota(handle, txt_files, workers=workers):
            if e is None:
                tally(fname, outcome)
            else:
                console.print(f"  [red]✗[/red] Error processing {fname}: {e}")
                error_count += 1
            progress.advance(task)

    return success_count, error_count, skipped_count

def main() -> int:
    """Generate the summaries; non-zero when a file failed or nothing was produced."""
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Generate French and English summaries for extracted texts"
    )
    parser.add_argument(
        "--model",
        choices=ALLOWED_MODEL_KEYS + LEGACY_MODEL_KEYS,
        default=DEFAULT_MODEL_KEY,
        help=f"Model key (default: {DEFAULT_MODEL_KEY})",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Replace output/checkpoint even when model or prompt provenance differs",
    )
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS,
        help=f"Concurrent model calls (default: {DEFAULT_WORKERS}; 1 = serial)",
    )
    parser.add_argument(
        "--service-tier", choices=["flex", "priority"], default=None,
        help="OpenAI only: 'flex' runs at about half price with slower, occasionally "
             "refused completions (a retry then succeeds) — right for an overnight corpus "
             "pass; 'priority' is the faster, dearer trade. Default: the project setting.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        input_dir = os.path.join(script_dir, 'TXT')
        french_dir = os.path.join(script_dir, FRENCH_DIR)
        english_dir = os.path.join(script_dir, ENGLISH_DIR)

        system_prompt = split_prompt_template(load_prompt_template())

        # Display header
        console.print(Panel.fit(
            "[bold blue]📝 Bilingual Summary Generation Pipeline[/bold blue]",
            border_style="blue",
            box=box.DOUBLE
        ))
        console.print()

        # Get model selection (restricted to cost-effective models)
        model_option = get_model_option(args.model, allowed_keys=ALLOWED_MODEL_KEYS)

        os.makedirs(french_dir, exist_ok=True)
        os.makedirs(english_dir, exist_ok=True)
        checkpoint_path = Path(french_dir) / ".summary_checkpoint.json"
        existing_outputs = (
            list(Path(french_dir).glob("*.txt")) + list(Path(english_dir).glob("*.txt"))
        )
        if existing_outputs and not checkpoint_path.exists() and not args.force:
            raise CheckpointMismatch(
                f"Existing summaries have no provenance checkpoint: {french_dir}. "
                "Use --force to replace them."
            )
        # What shapes the output, and so what the checkpoint records. No
        # temperature: MODEL_REGISTRY holds each vendor's recommendation.
        generation = LLMConfig(
            reasoning_effort="low",      # OpenAI: quick summarization
            text_verbosity="low",        # OpenAI: concise output
            thinking_level="minimal",    # Gemini: the shallowest level the model offers
        )
        checkpoint = JsonCheckpoint.open(
            checkpoint_path,
            {
                # Bumped from "french-summary-v2": a monolingual checkpoint must
                # not resume a bilingual run, or every item it covers would keep
                # its French file and never get an English one.
                "pipeline": "bilingual-summary-v4",
                **model_context(model_option, generation),
                "prompt_sha256": sha256_text(system_prompt),
            },
            reset=args.force,
        )

        # Transport only — the same summary whichever tier serves it, so these
        # stay out of the checkpoint and a flex run resumes a standard one.
        config = replace(
            generation,
            service_tier=args.service_tier,
            # Flex completions can queue for minutes; give them the room.
            request_timeout_seconds=900.0 if args.service_tier == "flex" else None,
        )

        # Display configuration table
        config_table = Table(title="⚙️  Configuration", box=box.ROUNDED, show_header=False)
        config_table.add_column("Setting", style="cyan")
        config_table.add_column("Value", style="green")
        config_table.add_row("AI Model", summary_from_option(model_option))
        config_table.add_row("Input Directory", input_dir)
        config_table.add_row("Output (French)", french_dir)
        config_table.add_row("Output (English)", english_dir)
        config_table.add_row("Reasoning Effort", config.reasoning_effort or "default")
        config_table.add_row("Text Verbosity", config.text_verbosity or "default")
        config_table.add_row("Thinking Level", config.thinking_level or "default")
        config_table.add_row("Workers", str(args.workers))
        console.print(config_table)

        llm_client = build_llm_client(model_option, config=config)
        success_count, error_count, skipped_count = process_txt_files(
            llm_client, input_dir, french_dir, english_dir, system_prompt, checkpoint,
            workers=args.workers,
        )

        # Display results
        console.print()
        if llm_client.usage.requests:
            console.print(f"[dim]Model usage: {llm_client.usage.summary()}[/]")
        if error_count == 0 and success_count > 0:
            console.print(Panel.fit(
                f"[bold green]✓ Completed successfully![/bold green]\n\n"
                f"[green]📄 {success_count} documents summarized (FR + EN)[/green]\n"
                f"[dim]↷ {skipped_count} resumed from checkpoint[/dim]",
                border_style="green",
                box=box.ROUNDED
            ))
        elif success_count > 0:
            console.print(Panel.fit(
                f"[bold yellow]⚠ Completed with warnings[/bold yellow]\n\n"
                f"[green]✓ {success_count} files summarized[/green]\n"
                f"[dim]↷ {skipped_count} resumed from checkpoint[/dim]\n"
                f"[red]✗ {error_count} files failed[/red]",
                border_style="yellow",
                box=box.ROUNDED
            ))
        elif skipped_count:
            console.print(Panel.fit(
                f"[bold green]✓ Already complete[/bold green]\n\n"
                f"[dim]↷ {skipped_count} files matched the checkpoint[/dim]",
                border_style="green",
                box=box.ROUNDED,
            ))
        else:
            console.print(Panel.fit(
                "[bold red]✗ No files processed[/bold red]",
                border_style="red",
                box=box.ROUNDED
            ))
        return int(error_count > 0 or not (success_count or skipped_count))

    except (FileNotFoundError, ValueError) as err:
        console.print(f"\n[red]✗ Error:[/red] {err}")
        return 1
    except QuotaExhaustedError as exc:
        console.print(f"\n[red]✗ Stopped:[/red] {exc}\nSummaries written so far are kept; "
                      "re-run to resume once the quota or model is back.")
        return 1
    except KeyboardInterrupt:
        console.print("\n[yellow]⚠ Interrupted by user[/yellow]")
        return 130
    except Exception as exc:
        console.print(f"\n[red]✗ Unexpected failure:[/red] {exc}")
        console.print_exception()
        return 1

if __name__ == '__main__':
    sys.exit(main())
