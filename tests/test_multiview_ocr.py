"""AI_ocr_multiview/02: which of an article's readings a second run may reuse."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter

DIRECTORY = Path(__file__).resolve().parent.parent / "AI_ocr_multiview"


@pytest.fixture
def multiview(monkeypatch):
    monkeypatch.syspath_prepend(str(DIRECTORY))  # support_check sits beside the script
    spec = importlib.util.spec_from_file_location("multiview_ocr", DIRECTORY / "02_multiview_ocr.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_page_read_at_another_thinking_level_is_read_again(tmp_path, monkeypatch, multiview):
    """Readings made at `low` stood in for the ones a run at `high` was asked for."""
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    (tmp_path / "PDF").mkdir()
    with (tmp_path / "PDF" / "ABCD1234.pdf").open("wb") as handle:
        writer.write(handle)

    sent = []

    def generate_content(*, model, contents, config):
        level = config.thinking_config.thinking_level.value.lower()
        sent.append((level, contents[-1] == multiview.PAGE_USER_PROMPT))
        part = SimpleNamespace(text="Le texte de la vue.", thought=False)
        candidate = SimpleNamespace(finish_reason="STOP", content=SimpleNamespace(parts=[part]))
        return SimpleNamespace(candidates=[candidate], usage_metadata=None)

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setattr(multiview, "build_gemini_client", lambda *args, **kwargs: client)
    monkeypatch.setattr(multiview, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(multiview, "script_dir", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def run(level):
        sent.clear()
        monkeypatch.setattr(sys, "argv", [
            "02", "--model", "gemini-4-neon", "--approach", "single",
            "--pdf-dir", str(tmp_path / "PDF"), "--thinking-level", level])
        assert multiview.main() == 0
        return list(sent)

    page, merge = True, False
    assert run("low") == [("low", page), ("low", merge)]
    assert run("low") == []
    assert run("high") == [("high", page), ("high", merge)]
