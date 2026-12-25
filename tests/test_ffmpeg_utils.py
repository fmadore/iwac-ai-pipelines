"""Tests for the shared ffmpeg utilities: cleanup, MIME types, export formats."""

import os
import shutil
from pathlib import Path

import pytest

from common import ffmpeg_utils
from common.ffmpeg_utils import FFmpegPaths, cleanup_files, get_mime_type, split_audio


def test_cleanup_removes_file_but_keeps_parent_by_default(tmp_path):
    directory = tmp_path / "segments"
    directory.mkdir()
    segment = directory / "segment.mp3"
    segment.write_bytes(b"audio")

    cleanup_files([segment])

    assert not segment.exists()
    assert directory.is_dir()


def test_cleanup_can_remove_two_levels_of_empty_parents(tmp_path):
    outer = tmp_path / "work"
    inner = outer / "segments"
    inner.mkdir(parents=True)
    segment = inner / "segment.mp3"
    segment.write_bytes(b"audio")

    cleanup_files([segment], remove_parents=True)

    assert not segment.exists()
    assert not inner.exists()
    assert not outer.exists()


def test_cleanup_ignores_missing_files(tmp_path):
    cleanup_files([tmp_path / "missing.mp3"], remove_parents=True)

    assert tmp_path.exists()


def test_mime_type_of_a_container_in_both_tables_depends_on_the_use():
    """``.mp4`` / ``.webm`` sent for their pictures must not go out as audio."""
    assert get_mime_type(Path("clip.mp4")) == "audio/mp4"
    assert get_mime_type(Path("clip.mp4"), video=True) == "video/mp4"
    assert get_mime_type(Path("clip.webm"), video=True) == "video/webm"
    assert get_mime_type(Path("talk.mp3"), video=True) == "audio/mpeg"
    assert get_mime_type(Path("clip.MOV")) == "video/quicktime"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("extension", ["aac", "m4a", "mp3"])
def test_a_recording_is_split_in_its_own_format(tmp_path, extension):
    """ffmpeg has no muxer called "aac": every .aac recording was sent whole."""
    from pydub import AudioSegment

    source = tmp_path / f"sermon.{extension}"
    AudioSegment.silent(duration=61_000).export(
        source, format=ffmpeg_utils.AUDIO_EXPORT_FORMAT_MAP[extension]
    )

    segments = split_audio(source, tmp_path / "segments", segment_minutes=1)

    assert len(segments) == 2
    assert all(path.suffix == f".{extension}" and path.stat().st_size for path in segments)


@pytest.mark.skipif(os.name == "nt", reason="uses a shell script")
def test_a_title_in_another_encoding_does_not_lose_the_duration(tmp_path, monkeypatch):
    """ffprobe repeats a file's tags on stderr as they are, whatever their encoding."""
    ffprobe = tmp_path / "ffprobe"
    ffprobe.write_text("#!/bin/sh\nprintf 'pr\\351che' >&2\necho 12.5\n", encoding="ascii")
    ffprobe.chmod(0o755)
    monkeypatch.setattr(
        ffmpeg_utils, "get_ffmpeg_paths", lambda: FFmpegPaths("ffmpeg", str(ffprobe))
    )

    assert ffmpeg_utils.probe_duration_seconds(tmp_path / "sermon.mp3") == 12.5
