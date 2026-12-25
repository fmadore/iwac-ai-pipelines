"""
Shared Gemini API utilities for multimodal pipelines.

Provides consistent configuration for all scripts that call the Gemini API
directly (OCR extraction, HTR, audio transcription, video processing,
magazine article extraction).

Text-only pipelines should use ``common/llm_provider.py`` instead.

Usage:
    from common.gemini_utils import (
        INLINE_REQUEST_LIMIT_BYTES,
        SAFETY_SETTINGS_NONE,
        build_generation_config,
        delete_uploaded_file,
        extract_text_from_response,
        finish_reason_name,
        get_thinking_level,
        upload_and_wait_active,
    )
"""

import io
import logging
import os
import time
from pathlib import Path
from typing import Optional, Union

from google import genai
from google.genai import types

from common.llm_registry import (
    GEMINI_SAFETY_CATEGORIES,
    MODEL_REGISTRY,
    check_served_model,
    clamp_thinking_level,
    disables_cache_writes,
)

LOGGER = logging.getLogger(__name__)

# The Gemini API caps a request at 20 MB; prompt bytes count toward it, so
# inline media payloads should stay below this margin before falling back to
# the Files API.
INLINE_REQUEST_LIMIT_BYTES = 18 * 1024 * 1024
DEFAULT_MULTIMODAL_REQUEST_TIMEOUT_SECONDS = 600.0

#: Appended to text salvaged from a ``MAX_TOKENS`` response, so a reader can
#: tell a cut from a silence. One string for OCR, HTR, audio and YouTube, so a
#: search of the archive for truncated output finds all of them.
TRUNCATION_MARKER = "\n\n[... TRANSCRIPTION TRUNCATED - OUTPUT EXCEEDED MAX TOKENS ...]"


def has_truncation_marker(text: str) -> bool:
    """Whether ``text`` carries a truncation marker, in either spelling.

    Matches the phrase rather than :data:`TRUNCATION_MARKER` itself, because
    files written before the marker was shared carry an em dash.
    """
    return "TRANSCRIPTION TRUNCATED" in text


def multimodal_timeout_for(model: Optional[str]) -> float:
    """The HTTP deadline for a multimodal request to ``model``.

    ``model`` is a registry key or an API id. The registry's own
    ``request_timeout_seconds`` wins when it is longer than the multimodal
    default: Gemini 4 Carbon needs 900 s on hard pages.
    """
    if model:
        for key, option in MODEL_REGISTRY.items():
            if model in (key, option.model) and option.request_timeout_seconds:
                return max(DEFAULT_MULTIMODAL_REQUEST_TIMEOUT_SECONDS, option.request_timeout_seconds)
    return DEFAULT_MULTIMODAL_REQUEST_TIMEOUT_SECONDS


def use_vertex_ai() -> bool:
    """Whether Gemini calls should route through Google Cloud Vertex AI.

    Controlled by ``GOOGLE_GENAI_USE_VERTEXAI`` (``1`` / ``true`` / ``yes``),
    matching the ``google-genai`` SDK's own convention. Requires
    ``GOOGLE_CLOUD_PROJECT`` (and ``GOOGLE_APPLICATION_CREDENTIALS`` or ADC).
    """
    return os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in ("1", "true", "yes")


def gemini_backend(api_key: Optional[str], *, vertexai: bool) -> dict:
    """``genai.Client`` arguments for one Google service, with the other ruled out.

    ``vertexai=False`` belongs beside the key. Left out, the SDK reads
    ``GOOGLE_GENAI_USE_VERTEXAI`` by itself, so the setting made for OCR sent
    every other pipeline's Developer API key to Vertex AI, which refuses it.
    """
    if not vertexai:
        return {"api_key": api_key, "vertexai": False}
    project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
    if not project:
        raise ValueError(
            "GOOGLE_GENAI_USE_VERTEXAI is set, but GOOGLE_CLOUD_PROJECT is missing"
        )
    location = os.getenv("GOOGLE_CLOUD_LOCATION", "global").strip() or "global"
    return {"vertexai": True, "project": project, "location": location}


def build_gemini_client(
    api_key: Optional[str] = None,
    *,
    model: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
    vertexai: Optional[bool] = None,
) -> genai.Client:
    """Create a direct multimodal client with a finite HTTP deadline.

    Routes through Vertex AI when *vertexai* is True, or when *api_key* is
    omitted and ``GOOGLE_GENAI_USE_VERTEXAI`` is enabled in the environment;
    otherwise authenticates to the Gemini Developer API with *api_key*.

    Pass ``model`` (key or API id) to get that model's deadline
    (:func:`multimodal_timeout_for`); an explicit ``timeout_seconds`` overrides it.

    ``models.generate_content`` is wrapped so every response is checked against
    the model it was asked for (:func:`check_served_model`): the pipelines that
    use this client stamp that model into Omeka.
    """
    if timeout_seconds is None:
        timeout_seconds = multimodal_timeout_for(model)
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    http_options = types.HttpOptions(timeout=max(1, int(timeout_seconds * 1000)))
    use_vertex = vertexai if vertexai is not None else (api_key is None and use_vertex_ai())
    client = genai.Client(**gemini_backend(api_key, vertexai=use_vertex), http_options=http_options)
    generate = client.models.generate_content

    def checked_generate_content(*, model, **kwargs):
        response = generate(model=model, **kwargs)
        check_served_model(model, getattr(response, "model_version", None))
        return response

    client.models.generate_content = checked_generate_content
    return client

# ---------------------------------------------------------------------------
# Reusable safety settings — disable all content filters for document
# processing (archival/research use cases).
# ---------------------------------------------------------------------------

SAFETY_SETTINGS_NONE = [
    types.SafetySetting(category=category, threshold="BLOCK_NONE")
    for category in GEMINI_SAFETY_CATEGORIES
]


def get_thinking_level(model_name: str, override: Optional[str] = None) -> str:
    """Return the appropriate thinking level for a Gemini 3 model.

    The caller states the depth it wants; this snaps it to a rung the model
    actually has. That clamp is not cosmetic — Gemini 3.7 Flash dropped MINIMAL
    and ``gemini-flash-latest`` rolled onto it, so the old unconditional
    ``"minimal"`` became a 400 on every Flash call this module serves.

    The default asks for ``minimal`` — as little as the model offers — and the
    registry's ``supported_thinking_levels`` turns that into ``low`` on the
    models without a MINIMAL rung. Nothing is inferred from the model's name.

    Args:
        model_name: The full model ID (e.g. ``gemini-4-carbon``).
        override: An explicit level to use instead of the default. Still
            clamped — an override names a depth, not a promise the model has it.

    Returns:
        A lowercase thinking-level string accepted by *model_name*.
    """
    return clamp_thinking_level(model_name, override or "minimal")


def build_generation_config(
    model_name: str,
    *,
    thinking_level: Optional[str] = None,
    system_instruction: Optional[str] = None,
    max_output_tokens: int = 65_535,
    response_mime_type: str = "text/plain",
    response_schema=None,
    media_resolution: Optional[str] = None,
) -> types.GenerateContentConfig:
    """Build a ``GenerateContentConfig`` with consistent defaults.

    Handles thinking-level resolution, safety settings, optional system
    instructions, and the ``cacheControl.mode = "OFF"`` opt-out for models
    marked ``disable_cache_writes`` in ``MODEL_REGISTRY`` (Gemini 4, where
    automatic cache writes are billed at 1.25× from 2027-01-12) so that each
    pipeline does not have to repeat this boilerplate.

    There is deliberately no ``temperature``: Google recommends sending none
    for Gemini 3, because a value below the 1.0 default "may lead to unexpected
    behavior, such as looping or degraded performance" — for these pipelines, a
    transcript repeating a paragraph or OCR stalling on one line. Constrain
    output through the system instruction instead.

    Args:
        media_resolution: Optional media resolution name, e.g. ``"HIGH"``
            for handwriting/archival scans where fine detail matters.
    """
    level = get_thinking_level(model_name, thinking_level)
    LOGGER.debug("Gemini config: model=%s thinking_level=%s", model_name, level)

    kwargs: dict = {
        "max_output_tokens": max_output_tokens,
        "response_mime_type": response_mime_type,
        "thinking_config": types.ThinkingConfig(thinking_level=level),
        "safety_settings": SAFETY_SETTINGS_NONE,
    }
    if disables_cache_writes(model_name):
        kwargs["http_options"] = types.HttpOptions(
            extra_body={"cacheControl": {"mode": "OFF"}}
        )
    if system_instruction is not None:
        kwargs["system_instruction"] = system_instruction
    if response_schema is not None:
        kwargs["response_schema"] = response_schema
        kwargs["response_mime_type"] = "application/json"
    if media_resolution is not None:
        kwargs["media_resolution"] = getattr(
            types.MediaResolution, f"MEDIA_RESOLUTION_{media_resolution.upper()}"
        )
    return types.GenerateContentConfig(**kwargs)


def upload_and_wait_active(
    client,
    source: Union[str, Path, bytes, io.IOBase],
    *,
    mime_type: Optional[str] = None,
    max_wait: int = 600,
    poll_interval: float = 5.0,
):
    """Upload a file to the Gemini Files API and wait until it is ACTIVE.

    Centralizes the upload/poll loop that audio, video, HTR, and OCR
    pipelines each used to implement (with different bugs: no timeout,
    no FAILED handling, leaked uploads).

    Args:
        client: A ``genai.Client`` instance.
        source: A file path, raw bytes, or an open binary stream.
        mime_type: Required when *source* is bytes or a stream.
        max_wait: Maximum seconds to wait for processing.
        poll_interval: Seconds between state polls.

    Returns:
        The ACTIVE file object.

    Raises:
        RuntimeError: If the upload fails server-side (FAILED state) or
            enters an unexpected state. The upload is deleted first.
        TimeoutError: If the file is not ACTIVE within *max_wait* seconds.
            The upload is deleted first.
    """
    if max_wait < 0:
        raise ValueError("max_wait must not be negative")
    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")
    uploaded = _upload_file(client, source, mime_type)

    if not uploaded or not uploaded.name:
        raise RuntimeError("Gemini Files API upload returned no file handle")

    waited = 0.0
    current = uploaded
    try:
        while True:
            state = current.state.name if current.state else None
            if state == "ACTIVE":
                return current
            if state == "FAILED":
                raise RuntimeError("Gemini file processing failed (state=FAILED)")
            if state not in (None, "PROCESSING"):
                raise RuntimeError(f"Unexpected Gemini file state: {state}")
            if waited >= max_wait:
                raise TimeoutError(f"Gemini file not ACTIVE after {max_wait}s (state={state})")
            time.sleep(poll_interval)
            waited += poll_interval
            current = client.files.get(name=uploaded.name)
    except BaseException:
        # Ownership passes to the caller only after an ACTIVE handle is returned.
        delete_uploaded_file(client, uploaded)
        raise


def _upload_file(
    client,
    source: Union[str, Path, bytes, io.IOBase],
    mime_type: Optional[str],
):
    """Normalize supported sources into one Gemini Files API upload call."""
    if isinstance(source, bytes):
        if not mime_type:
            raise ValueError("mime_type is required when uploading bytes")
        source = io.BytesIO(source)
    elif isinstance(source, (str, Path)):
        return client.files.upload(
            file=str(source),
            config={"mime_type": mime_type} if mime_type else None,
        )
    elif not mime_type:
        raise ValueError("mime_type is required when uploading a stream")
    return client.files.upload(file=source, config={"mime_type": mime_type})


def delete_uploaded_file(client, uploaded_file) -> None:
    """Best-effort deletion of a Files API upload.

    Never raises: cleanup failure is non-critical (uploads expire after
    48h), but leaked multi-GB uploads waste quota in the meantime.
    """
    name = getattr(uploaded_file, "name", None)
    if not name:
        return
    try:
        client.files.delete(name=name)
    except Exception as exc:
        LOGGER.debug("Could not delete uploaded file %s: %s", name, exc)


def finish_reason_name(finish_reason) -> str:
    """Return the bare finish-reason name, e.g. ``MAX_TOKENS``.

    Tolerates a ``types.FinishReason`` (or ``BlockedReason``) enum, a plain
    string such as ``"FinishReason.RECITATION"``, or ``None`` (``UNKNOWN``).
    Gemini 4's ``CONTINUATION`` is reported as ``MAX_TOKENS``. A Gemini 4
    request writes at most one hop (32K tokens without streaming) and returns
    a continuation token with it; google-genai sends the follow-up requests
    itself (``automatic_continuation``, on by default in every release the
    dependency bounds allow) and returns the merged response. A
    ``CONTINUATION`` that still reaches a caller came without a token, so the
    text is cut off and every caller salvages and marks it as such. Each hop
    is a separate billed request under the same per-request deadline, and
    none goes through the rate limiter.
    """
    if finish_reason is None:
        return "UNKNOWN"
    name = getattr(finish_reason, "name", None)
    if not name:
        text = str(finish_reason)
        name = text.rsplit(".", 1)[-1] if "." in text else text
    return "MAX_TOKENS" if name == "CONTINUATION" else name


def extract_text_from_response(response) -> str:
    """Safely extract text from a Gemini response, skipping thinking traces.

    Works correctly with models that return ``thought=True`` parts in
    their responses.  Returns an empty string when the response is empty
    or invalid.
    """
    if not response.candidates:
        return ""
    candidate = response.candidates[0]
    if not candidate.content or not candidate.content.parts:
        return ""
    text_parts = []
    for part in candidate.content.parts:
        # Skip thinking trace parts
        if getattr(part, "thought", False):
            continue
        if hasattr(part, "text") and part.text:
            text_parts.append(part.text)
    return "".join(text_parts).replace("\xa0", " ").strip()
