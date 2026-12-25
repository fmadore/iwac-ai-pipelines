"""Tests for common.llm_provider model selection and config merging."""

from typing import Optional
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, Field

from common.llm_provider import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_TEXT_MODEL_KEY,
    BlockedOutputError,
    GeminiGenerateContentClient,
    LLMConfig,
    MODEL_REGISTRY,
    OpenAIResponsesClient,
    OpenRouterClient,
    PROVIDER_SELFHOSTED,
    SELFHOSTED_QWEN38_MODEL,
    SelfHostedClient,
    TEXT_ECONOMY_MODELS,
    TEXT_EXTENDED_MODELS,
    TEXT_FULL_MODELS,
    TEXT_OPEN_MODELS,
    clamp_thinking_level,
    get_model_option,
    normalize_model_key,
    prompt_cache_key,
)


def test_alias_normalization():
    # The bare vendor name resolves to the *pinned* current Flash, not to the
    # rolling ``gemini-flash``: whatever a bare alias resolves to can end up
    # stamped in an iwac:*Model annotation, and a rolling id cannot be cited.
    assert normalize_model_key("gemini") == "gemini-3.8-flash"
    assert normalize_model_key("openai") == "gpt-6-luna"
    assert normalize_model_key("mistral") == "mistral-large-4"
    assert normalize_model_key("GEMINI") == "gemini-3.8-flash"
    assert normalize_model_key(None) is None


def test_gpt_56_tier_aliases():
    assert normalize_model_key("luna") == "gpt-6-luna"
    assert normalize_model_key("terra") == "gpt-6.1-terra"
    assert normalize_model_key("sol") == "gpt-6.2-sol"
    assert normalize_model_key("astra") == "gpt-6.2-astra"
    assert normalize_model_key("gpt-6.1") == "gpt-6.1-sol"
    # The bare id routes to Sol, matching OpenAI's own routing.
    assert normalize_model_key("gpt-5.6") == "gpt-5.6-sol"


def test_retired_openai_keys_map_forward():
    # GPT-5/5.1 snapshots shut down 2026-10-23; old keys must keep resolving.
    assert normalize_model_key("gpt-5-mini") == "gpt-6-luna"
    assert normalize_model_key("gpt-5.1") == "gpt-6-sol"
    assert normalize_model_key("gpt-5") == "gpt-6-sol"
    assert get_model_option("gpt-5-mini").model == "gpt-6-luna"


def test_get_model_option_by_key():
    option = get_model_option("gemini-flash")
    assert option is MODEL_REGISTRY["gemini-flash"]


def test_get_model_option_via_alias():
    option = get_model_option("gemini")
    assert option.key == "gemini-3.8-flash"


def test_luna_upgrade_preserves_explicit_historical_model():
    assert get_model_option("luna").model == "gpt-6-luna"
    assert get_model_option("openai:gpt-6-luna").model == "gpt-6-luna"
    assert get_model_option("gpt-5.6-luna").model == "gpt-5.6-luna"
    assert get_model_option("openai:gpt-5.6-luna").model == "gpt-5.6-luna"


def test_allowed_keys_accept_aliases():
    # allowed_keys entries are normalized too: 'gemini' used to be rejected
    # even when the resolved key was allowed.
    option = get_model_option("gemini", allowed_keys=["gemini-3.8-flash", "gpt-6-luna"])
    assert option.key == "gemini-3.8-flash"


def test_disallowed_model_rejected():
    with pytest.raises(ValueError, match="not allowed"):
        get_model_option("mistral-large", allowed_keys=["gemini-flash"])


def test_unknown_model_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        get_model_option("gpt-99")


def test_merged_over_prefers_explicit_values():
    base = LLMConfig(temperature=0.2, reasoning_effort="low")
    override = LLMConfig(temperature=0.7)
    merged = override.merged_over(base)
    assert merged.temperature == 0.7
    assert merged.reasoning_effort == "low"


def test_merged_over_honors_zero_temperature():
    # 0.0 is falsy but explicitly set; it must NOT fall back to the default.
    base = LLMConfig(temperature=0.2)
    merged = LLMConfig(temperature=0.0).merged_over(base)
    assert merged.temperature == 0.0


def test_merged_over_honors_store_false():
    # store=False is falsy but explicitly set; it must NOT fall back to the default.
    merged = LLMConfig(store=False).merged_over(LLMConfig(store=True))
    assert merged.store is False


def test_default_transport_timeout_is_finite(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    constructor = MagicMock()
    monkeypatch.setattr("common.llm_provider.OpenAI", constructor)

    OpenAIResponsesClient(MODEL_REGISTRY["gpt-6-luna"])

    assert constructor.call_args.kwargs["timeout"] == DEFAULT_REQUEST_TIMEOUT_SECONDS
    assert 0 < DEFAULT_REQUEST_TIMEOUT_SECONDS < 600


def test_pipeline_can_own_sdk_retry_budget(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    constructor = MagicMock()
    monkeypatch.setattr("common.llm_provider.OpenAI", constructor)

    OpenRouterClient(
        MODEL_REGISTRY["deepseek-v4-flash-0731"],
        LLMConfig(request_timeout_seconds=30.0, sdk_max_retries=0),
    )

    assert constructor.call_args.kwargs["timeout"] == 30.0
    assert constructor.call_args.kwargs["max_retries"] == 0


def test_registry_and_aliases_are_consistent():
    from common.llm_provider import MODEL_ALIASES

    for alias, target in MODEL_ALIASES.items():
        assert target in MODEL_REGISTRY, f"alias {alias!r} points to unknown key {target!r}"
    for key, option in MODEL_REGISTRY.items():
        assert option.key == key


def test_provider_facade_reexports_the_dependency_free_registry():
    from common import llm_provider, llm_registry

    assert llm_provider.MODEL_REGISTRY is llm_registry.MODEL_REGISTRY
    assert llm_provider.LLMConfig is llm_registry.LLMConfig
    assert llm_provider.get_model_option is llm_registry.get_model_option


# ---------------------------------------------------------------------------
# OpenAI structured output
# ---------------------------------------------------------------------------

class _Sample(BaseModel):
    """Schema with a defaulted field — the case that broke the hand-rolled path."""

    required_field: str
    optional_field: Optional[int] = Field(default=None)


def _openai_message(text, phase=None):
    """One assistant message of a Responses API answer."""
    return MagicMock(type="message", phase=phase,
                     content=[MagicMock(type="output_text", text=text, refusal=None)])


_SAMPLE_JSON = '{"required_field": "ok", "optional_field": null}'


def _openai_client_with_stub(monkeypatch, text=_SAMPLE_JSON, key="gpt-6-luna", **response):
    """Build an OpenAIResponsesClient whose SDK client is a stub."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("common.llm_provider.OpenAI", MagicMock())

    client = OpenAIResponsesClient(MODEL_REGISTRY[key])
    stub = MagicMock()
    stub.responses.create.return_value = MagicMock(
        **{"status": "completed", "output": [_openai_message(text)], **response})
    client._client = stub
    return client, stub


def test_structured_output_sends_the_strict_schema_and_validates_itself(monkeypatch):
    """The schema must be the one ``responses.parse()`` sends, not a hand-built one.

    model_json_schema() emits no additionalProperties:false and drops defaulted
    fields from `required`, both of which OpenAI's strict mode rejects. The
    answer must not be left to ``parse()``: it raises on a cut-off one before
    anything here can see that it was cut.
    """
    client, stub = _openai_client_with_stub(monkeypatch)

    result = client.generate_structured("system", "user", _Sample)

    assert result == _Sample(required_field="ok")
    stub.responses.parse.assert_not_called()
    kwargs = stub.responses.create.call_args.kwargs
    assert kwargs["model"] == "gpt-6-luna"
    sent = kwargs["text"]["format"]
    assert (sent["type"], sent["name"], sent["strict"]) == ("json_schema", "_Sample", True)
    assert sent["schema"]["additionalProperties"] is False
    assert sent["schema"]["required"] == ["required_field", "optional_field"]


def test_openai_commentary_is_not_part_of_the_answer(monkeypatch):
    """``output_text`` joins every message, so a remark about the work ended up
    in front of the corrected text, or broke the JSON."""
    client, _ = _openai_client_with_stub(monkeypatch, output=[
        _openai_message("Let me read the page first.", phase="commentary"),
        _openai_message(_SAMPLE_JSON, phase="final_answer"),
    ])
    assert client.generate("system", "user") == _SAMPLE_JSON
    assert client.generate_structured("system", "user", _Sample).required_field == "ok"


def test_structured_output_does_not_store_by_default(monkeypatch):
    """Full archival documents should not be retained server-side."""
    client, stub = _openai_client_with_stub(monkeypatch)

    client.generate_structured("system", "user", _Sample)

    assert stub.responses.create.call_args.kwargs["store"] is False


def test_structured_output_surfaces_refusal(monkeypatch):
    """A refusal must not be reported as an empty response."""
    refusal_item = MagicMock(type="message", phase=None, content=[MagicMock(type="refusal", refusal="cannot comply")])
    client, _ = _openai_client_with_stub(monkeypatch, output=[refusal_item])

    with pytest.raises(BlockedOutputError, match="cannot comply"):
        client.generate_structured("system", "user", _Sample)


# ---------------------------------------------------------------------------
# OpenRouter
# ---------------------------------------------------------------------------

def _openrouter_client_with_stub(monkeypatch, key="qwen3.5-moe", message=None):
    """Build an OpenRouterClient whose SDK client is a stub."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("common.llm_provider.OpenAI", MagicMock())

    client = OpenRouterClient(MODEL_REGISTRY[key])
    stub = MagicMock()
    response = MagicMock(choices=[MagicMock(message=message)] if message is not None else [])
    stub.chat.completions.create.return_value = response
    stub.chat.completions.parse.return_value = response
    client._client = stub
    return client, stub


def _message(content=None, parsed=None, refusal=None):
    return MagicMock(content=content, parsed=parsed, refusal=refusal)


def test_openrouter_aliases_resolve():
    assert normalize_model_key("qwen") == "qwen3.5-moe"
    assert normalize_model_key("deepseek") == "deepseek-v4-flash-0731"
    assert normalize_model_key("deepseek-pro") == "deepseek-v4-pro"
    # A slug pasted straight off openrouter.ai must resolve too — and to the
    # entry for that exact model. "qwen3.5-moe" moved from 35B-A3B to
    # 122B-A10B on 2026-07-31, so the old slug must land on the small entry
    # rather than silently following the bare "qwen" alias to a bigger model.
    assert normalize_model_key("qwen/qwen3.5-122b-a10b") == "qwen3.5-moe"
    assert normalize_model_key("qwen/qwen3.5-35b-a3b") == "qwen3.5-moe-small"
    assert MODEL_REGISTRY["qwen3.5-moe"].model == "qwen/qwen3.5-122b-a10b"
    assert MODEL_REGISTRY["qwen3.5-moe-small"].model == "qwen/qwen3.5-35b-a3b"
    assert MODEL_REGISTRY["deepseek-v4-flash-0731"].model \
        == "deepseek/deepseek-v4-flash-0731"
    assert MODEL_REGISTRY["deepseek-v4-flash"].model \
        == "deepseek/deepseek-v4-flash"
    assert DEFAULT_TEXT_MODEL_KEY == "deepseek-v4-flash-0731"


def test_openrouter_models_are_offered_by_the_right_tiers():
    # NER runs on the extended tier; the two Flash models must be selectable there.
    assert "qwen3.5-moe" in TEXT_EXTENDED_MODELS
    assert "deepseek-v4-flash-0731" in TEXT_EXTENDED_MODELS
    # Pro is a quality tier: full only, not extended.
    assert "deepseek-v4-pro" in TEXT_FULL_MODELS
    assert "deepseek-v4-pro" not in TEXT_EXTENDED_MODELS
    assert set(TEXT_OPEN_MODELS) <= set(MODEL_REGISTRY)


def test_the_deepseek_preview_is_archive_only():
    """Every DeepSeek Flash run goes to the dated 0731 release.

    The April preview keeps its ``MODEL_REGISTRY`` entry so its slug still
    resolves where it survives in old artifacts, but a tier is what a pipeline
    passes to ``choices=``, so membership in one is what decides whether a run
    can still land on it. Being merely *superseded* in a description had not
    stopped it being selectable.
    """
    for tier in (TEXT_ECONOMY_MODELS, TEXT_OPEN_MODELS,
                 TEXT_EXTENDED_MODELS, TEXT_FULL_MODELS):
        assert "deepseek-v4-flash" not in tier
    assert "deepseek-v4-flash" in MODEL_REGISTRY
    assert "deepseek-v4-flash-0731" in TEXT_OPEN_MODELS


def test_openrouter_requires_its_own_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("common.llm_provider.OpenAI", MagicMock())

    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        OpenRouterClient(MODEL_REGISTRY["qwen3.5-moe"])


def test_openrouter_denies_provider_data_collection(monkeypatch):
    """Whole archival documents must not reach a backend that may retain them."""
    client, stub = _openrouter_client_with_stub(monkeypatch, message=_message(content="ok"))

    client.generate("system", "user")

    provider = stub.chat.completions.create.call_args.kwargs["extra_body"]["provider"]
    assert provider["data_collection"] == "deny"
    # Without require_parameters a request can land on a backend that ignores
    # response_format and answers in prose.
    assert provider["require_parameters"] is True


def test_openrouter_forwards_medium_effort(monkeypatch):
    """medium is accepted by the OpenRouter models and must reach the request.

    Verified live 2026-07-29: both qwen3.5-* and deepseek-v4-* route and return
    reasoning_details at effort=medium. An earlier registry restricted them to
    high/xhigh, which silently downgraded a medium request to no reasoning at
    all — the sentiment panel is standardised on medium, so that mattered.
    """
    client, stub = _openrouter_client_with_stub(monkeypatch, message=_message(content="ok"))

    client.generate("system", "user", config=LLMConfig(reasoning_effort="medium"))

    body = stub.chat.completions.create.call_args.kwargs["extra_body"]
    assert body["reasoning"] == {"effort": "medium"}


def test_openrouter_omits_unsupported_reasoning_effort(monkeypatch):
    """An effort the model does not declare is dropped, not forwarded.

    Forwarding it is worse than dropping it: with require_parameters on it can
    leave the request with no eligible backend at all.
    """
    client, stub = _openrouter_client_with_stub(monkeypatch, message=_message(content="ok"))

    client.generate("system", "user", config=LLMConfig(reasoning_effort="max"))

    assert "reasoning" not in stub.chat.completions.create.call_args.kwargs["extra_body"]


def test_openrouter_sends_supported_reasoning_effort(monkeypatch):
    client, stub = _openrouter_client_with_stub(
        monkeypatch, key="deepseek-v4-flash", message=_message(content="ok")
    )

    client.generate("system", "user", config=LLMConfig(reasoning_effort="xhigh"))

    body = stub.chat.completions.create.call_args.kwargs["extra_body"]
    assert body["reasoning"] == {"effort": "xhigh"}


def test_deepseek_0731_uses_exact_reasoning_levels(monkeypatch):
    client, stub = _openrouter_client_with_stub(
        monkeypatch, key="deepseek-v4-flash-0731", message=_message(content="ok")
    )

    client.generate("system", "user", config=LLMConfig(reasoning_effort="max"))
    assert stub.chat.completions.create.call_args.kwargs["extra_body"]["reasoning"] \
        == {"effort": "max"}

    # The official release has no medium effort. Bulk pipelines clamp to its
    # low default; the sentiment panel explicitly asks for high.
    client.generate("system", "user", config=LLMConfig(reasoning_effort="medium"))
    assert stub.chat.completions.create.call_args.kwargs["extra_body"]["reasoning"] \
        == {"effort": "low"}


def test_openrouter_pro_reasons_by_default_and_clamps(monkeypatch):
    client, stub = _openrouter_client_with_stub(
        monkeypatch, key="deepseek-v4-pro", message=_message(content="ok")
    )

    # 'max' is not accepted by V4 Pro: fall back to the model's own default
    # rather than forwarding a value that would strand the request.
    client.generate("system", "user", config=LLMConfig(reasoning_effort="max"))

    body = stub.chat.completions.create.call_args.kwargs["extra_body"]
    assert body["reasoning"] == {"effort": "high"}


def test_openrouter_structured_sends_the_strict_schema(monkeypatch):
    """The schema must go out exactly as ``parse()`` would have sent it.

    Strict mode rewrites a Pydantic schema — ``additionalProperties: false`` and
    every field in ``required`` — and backends validate against that form, so
    building the payload by hand from ``model_json_schema()`` is not equivalent.
    """
    content = '{"required_field": "ok", "optional_field": 3}'
    client, stub = _openrouter_client_with_stub(monkeypatch, message=_message(content=content))

    result = client.generate_structured("system", "user", _Sample)

    assert result.required_field == "ok"
    sent = stub.chat.completions.create.call_args.kwargs["response_format"]
    assert sent["type"] == "json_schema"
    assert sent["json_schema"]["strict"] is True
    assert sent["json_schema"]["schema"]["additionalProperties"] is False
    assert set(sent["json_schema"]["schema"]["required"]) == {
        "required_field", "optional_field",
    }
    # parse() sent this explicitly; the switch to create() must not drop it.
    assert stub.chat.completions.create.call_args.kwargs["stream"] is False


def test_structured_output_never_delegates_parsing_to_the_sdk(monkeypatch):
    """A regression guard, and the reason the recovery path exists at all.

    ``chat.completions.parse`` validates ``message.content`` itself and raises
    before returning, so fenced JSON became a ``ValidationError`` no caller could
    recover from — while the fallback below looked well covered, because mocking
    ``parse()`` hands back content the real SDK would never have returned. Any
    reintroduction of ``parse()`` here silently kills that recovery again.
    """
    fenced = '```json\n{"required_field": "ok"}\n```'
    for client, stub in (
        _openrouter_client_with_stub(monkeypatch, message=_message(content=fenced)),
        _selfhosted_client_with_stub(monkeypatch, message=_message(content=fenced)),
    ):
        assert client.generate_structured("s", "u", _Sample).required_field == "ok"
        stub.chat.completions.parse.assert_not_called()
        stub.chat.completions.create.assert_called_once()


def test_openrouter_structured_falls_back_to_raw_content(monkeypatch):
    """Open models often return schema-valid JSON as a plain fenced string."""
    fenced = '```json\n{"required_field": "ok", "optional_field": 3}\n```'
    client, _ = _openrouter_client_with_stub(monkeypatch, message=_message(content=fenced))

    result = client.generate_structured("system", "user", _Sample)

    assert result.required_field == "ok"
    assert result.optional_field == 3


def test_openrouter_structured_tolerates_prose_around_json(monkeypatch):
    noisy = 'Here is the result:\n{"required_field": "ok"}\nHope that helps.'
    client, _ = _openrouter_client_with_stub(monkeypatch, message=_message(content=noisy))

    assert client.generate_structured("system", "user", _Sample).required_field == "ok"


def test_openrouter_structured_surfaces_refusal(monkeypatch):
    client, _ = _openrouter_client_with_stub(
        monkeypatch, message=_message(refusal="cannot comply")
    )

    with pytest.raises(BlockedOutputError, match="cannot comply"):
        client.generate_structured("system", "user", _Sample)


def _retried(call):
    """Run ``call`` under the retry policy pipelines use, without sleeping."""
    from common.retry import retry_with_backoff

    return retry_with_backoff(max_retries=3, base_delay=0.0)(call)()


def test_openrouter_text_refusal_is_raised_once_not_saved_empty(monkeypatch):
    client, stub = _openrouter_client_with_stub(
        monkeypatch, message=_message(content=None, refusal="cannot comply")
    )

    with pytest.raises(BlockedOutputError, match="cannot comply"):
        _retried(lambda: client.generate("system", "user"))
    assert stub.chat.completions.create.call_count == 1


def test_openrouter_content_filter_is_blocked_not_truncated(monkeypatch):
    from common.llm_provider import TruncatedOutputError

    client, stub = _openrouter_client_with_stub(
        monkeypatch, message=_message(content="partial", refusal=None)
    )
    stub.chat.completions.create.return_value.choices[0].finish_reason = "content_filter"

    with pytest.raises(BlockedOutputError) as caught:
        client.generate("system", "user")
    assert not isinstance(caught.value, TruncatedOutputError)


def test_openrouter_list_content_keeps_only_text_parts(monkeypatch):
    parts = [
        {"type": "reasoning", "text": "chain of thought"},
        {"type": "text", "text": "answer"},
    ]
    client, _ = _openrouter_client_with_stub(
        monkeypatch, message=_message(content=parts, refusal=None)
    )

    assert client.generate("system", "user") == "answer"


def test_structured_schema_conversion_survives_an_sdk_without_the_helper(monkeypatch):
    """``type_to_response_format_param`` is a private SDK path.

    pyproject allows openai>=1.60 through <3, so the helper may move. The
    fallback must still produce a well-formed json_schema payload rather than
    crash — it only loses the strict rewriting, which a backend may reject
    outright but cannot mistake for a different request.
    """
    monkeypatch.setattr("common.llm_provider.type_to_response_format_param", None)
    content = '{"required_field": "ok"}'
    client, stub = _openrouter_client_with_stub(monkeypatch, message=_message(content=content))

    assert client.generate_structured("s", "u", _Sample).required_field == "ok"

    sent = stub.chat.completions.create.call_args.kwargs["response_format"]
    assert sent["type"] == "json_schema"
    assert sent["json_schema"]["name"] == "_Sample"
    assert "required_field" in sent["json_schema"]["schema"]["properties"]


def test_openrouter_ignores_reasoning_trace_in_content(monkeypatch):
    """Only `content` is the answer; a reasoning trace must not leak into it."""
    client, _ = _openrouter_client_with_stub(monkeypatch, message=_message(content="  answer  "))

    assert client.generate("system", "user") == "answer"


# ---------------------------------------------------------------------------
# Self-hosted endpoint
# ---------------------------------------------------------------------------
#
# An OpenAI-compatible server you run yourself. It reuses the whole OpenRouter
# transport, so the tests below cover only what differs: where the endpoint comes
# from, and what must NOT be sent to it.


def _selfhosted_client_with_stub(monkeypatch, key="qwen3.8-27b-selfhosted",
                                 message=None, api_key="sk-test"):
    monkeypatch.setenv("SELFHOSTED_LLM_BASE_URL", "http://localhost:8000/v1")
    if api_key is None:
        monkeypatch.delenv("SELFHOSTED_LLM_API_KEY", raising=False)
    else:
        monkeypatch.setenv("SELFHOSTED_LLM_API_KEY", api_key)
    monkeypatch.setattr("common.llm_provider.OpenAI", MagicMock())

    client = SelfHostedClient(MODEL_REGISTRY[key])
    stub = MagicMock()
    response = MagicMock(choices=[MagicMock(message=message)] if message is not None else [])
    stub.chat.completions.create.return_value = response
    stub.chat.completions.parse.return_value = response
    client._client = stub
    return client, stub


def test_selfhosted_requires_a_base_url(monkeypatch):
    """No endpoint, no client — and the error must name the variable to set.

    Failing in the constructor is what lets the sentiment pilot report this
    model as *skipped* on a laptop with no tunnel open, instead of dying
    mid-corpus. CI has no endpoint either, which is the same case.
    """
    monkeypatch.delenv("SELFHOSTED_LLM_BASE_URL", raising=False)
    monkeypatch.setattr("common.llm_provider.OpenAI", MagicMock())

    with pytest.raises(RuntimeError, match="SELFHOSTED_LLM_BASE_URL"):
        SelfHostedClient(MODEL_REGISTRY["qwen3.8-27b-selfhosted"])


def test_selfhosted_reads_its_endpoint_from_the_environment(monkeypatch):
    """The URL is deployment state: on a cluster it changes every job."""
    monkeypatch.setenv("SELFHOSTED_LLM_BASE_URL", "http://localhost:8123/v1")
    monkeypatch.setenv("SELFHOSTED_LLM_API_KEY", "sk-secret")
    openai_cls = MagicMock()
    monkeypatch.setattr("common.llm_provider.OpenAI", openai_cls)

    SelfHostedClient(MODEL_REGISTRY["qwen3.8-27b-selfhosted"])

    kwargs = openai_cls.call_args.kwargs
    assert kwargs["base_url"] == "http://localhost:8123/v1"
    assert kwargs["api_key"] == "sk-secret"
    assert kwargs["timeout"] == DEFAULT_REQUEST_TIMEOUT_SECONDS


def test_selfhosted_tolerates_a_server_without_a_key(monkeypatch):
    """vLLM only demands a key when started with --api-key, but the SDK always
    wants one; "EMPTY" is the convention vLLM's own documentation uses."""
    monkeypatch.setenv("SELFHOSTED_LLM_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.delenv("SELFHOSTED_LLM_API_KEY", raising=False)
    openai_cls = MagicMock()
    monkeypatch.setattr("common.llm_provider.OpenAI", openai_cls)

    SelfHostedClient(MODEL_REGISTRY["qwen3.8-27b-selfhosted"])

    assert openai_cls.call_args.kwargs["api_key"] == "EMPTY"


def test_selfhosted_sends_no_routing_prefs_and_no_attribution_headers(monkeypatch):
    """The counterpart to ``test_openrouter_denies_provider_data_collection``.

    That test pins a *contract* with a third party: please do not retain this
    archival article. Here there is no third party to ask — the text reaches a
    machine the operator controls and goes no further, so the guarantee is
    physical rather than contractual. Sending routing preferences anyway would
    be meaningless at best, and a strict server may reject body fields it does
    not recognise.
    """
    client, stub = _selfhosted_client_with_stub(monkeypatch, message=_message(content="ok"))

    client.generate("system", "user")

    kwargs = stub.chat.completions.create.call_args.kwargs
    assert "provider" not in kwargs["extra_body"]
    assert kwargs["extra_headers"] == {}


def test_selfhosted_forwards_reasoning_via_chat_template_kwargs(monkeypatch):
    """vLLM passes template arguments, not an OpenRouter-style reasoning block.

    Qwen3.8 reads ``reasoning_effort`` out of its chat template, so the depth
    has to travel there. Its own default is ``xhigh``; the registry asks for
    ``low`` so an unconfigured bulk run does not reason as hard as it can on
    shared GPU hours.
    """
    client, stub = _selfhosted_client_with_stub(monkeypatch, message=_message(content="ok"))

    client.generate("system", "user", config=LLMConfig(reasoning_effort="medium"))

    body = stub.chat.completions.create.call_args.kwargs["extra_body"]
    assert body == {"chat_template_kwargs": {"reasoning_effort": "medium"}}


def test_selfhosted_drops_an_undeclared_reasoning_level(monkeypatch):
    """Qwen3.8's ladder is low/medium/xhigh — there is no ``high`` rung.

    NER asks the whole pipeline for "medium" and other callers for "high"; an
    effort this model does not declare degrades to its default rather than being
    forwarded into a template that has no branch for it.
    """
    client, stub = _selfhosted_client_with_stub(monkeypatch, message=_message(content="ok"))

    client.generate("system", "user", config=LLMConfig(reasoning_effort="high"))

    body = stub.chat.completions.create.call_args.kwargs["extra_body"]
    assert body == {"chat_template_kwargs": {"reasoning_effort": "low"}}


def test_selfhosted_structured_falls_back_to_raw_content(monkeypatch):
    """The recovery path matters more here, not less: there is no router
    filtering for backends that honour ``response_format``."""
    fenced = '```json\n{"required_field": "ok", "optional_field": 3}\n```'
    client, _ = _selfhosted_client_with_stub(monkeypatch, message=_message(content=fenced))

    result = client.generate_structured("system", "user", _Sample)

    assert result.required_field == "ok"
    assert result.optional_field == 3


def test_selfhosted_errors_name_the_right_route(monkeypatch):
    """A failure on a machine down the hall must not blame OpenRouter."""
    client, _ = _selfhosted_client_with_stub(monkeypatch, message=_message(content=""))

    with pytest.raises(ValueError, match="self-hosted"):
        client.generate_structured("system", "user", _Sample)


def test_qwen38_resolves_by_route():
    """Same weights, two routes, and the two names collide once lowercased.

    ``Qwen/Qwen3.8-27B`` (the Hugging Face id) normalizes to exactly the
    OpenRouter slug ``qwen/qwen3.8-27b``, so the vendor-prefixed form is given
    to the hosted route — as it is for ``google/gemma-4-31b-it`` — and the bare
    names mean the endpoint you run yourself.
    """
    assert normalize_model_key("qwen3.8") == "qwen3.8-27b-selfhosted"
    assert normalize_model_key("qwen3.8-27b") == "qwen3.8-27b-selfhosted"
    assert normalize_model_key("qwen/qwen3.8-27b") == "qwen3.8-27b-openrouter"
    assert normalize_model_key("Qwen/Qwen3.8-27B") == "qwen3.8-27b-openrouter"

    selfhosted = MODEL_REGISTRY["qwen3.8-27b-selfhosted"]
    assert selfhosted.provider == PROVIDER_SELFHOSTED
    # The served name vLLM reports from /v1/models is the repo id it launched
    # with; a different --served-model-name means changing this string too.
    assert selfhosted.model == SELFHOSTED_QWEN38_MODEL == "Qwen/Qwen3.8-27B"
    assert MODEL_REGISTRY["qwen3.8-27b-openrouter"].model == "qwen/qwen3.8-27b"


def test_the_qwen38_openrouter_twin_is_comparison_only():
    """It exists to measure one route against the other, not to be picked.

    At $0.45/$3.20 per 1M it is roughly twice the sentiment panel's output-cost
    band — the reason the experiment went to a GPU cluster at all. Tier
    membership is what makes a model reachable from a pipeline's ``--model``,
    so staying out of every tier is what keeps a full-corpus run off it.
    """
    for tier in (TEXT_ECONOMY_MODELS, TEXT_OPEN_MODELS,
                 TEXT_EXTENDED_MODELS, TEXT_FULL_MODELS):
        assert "qwen3.8-27b-openrouter" not in tier
    assert "qwen3.8-27b-openrouter" in MODEL_REGISTRY
    assert "qwen3.8-27b-selfhosted" in TEXT_OPEN_MODELS


# --- Anthropic ---------------------------------------------------------------


def _anthropic_response(text='{"required_field": "ok"}', stop_reason="end_turn",
                        thinking=True, category=None):
    from types import SimpleNamespace

    content = [SimpleNamespace(type="thinking", thinking="", signature="sig")] if thinking else []
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(
        content=content, stop_reason=stop_reason,
        stop_details=SimpleNamespace(category=category) if category else None,
        usage=SimpleNamespace(input_tokens=100, cache_creation_input_tokens=0,
                              cache_read_input_tokens=20, output_tokens=30,
                              output_tokens_details=SimpleNamespace(thinking_tokens=12)),
    )


def _anthropic_client_with_stub(monkeypatch, response=None, config=None):
    from common.llm_provider import AnthropicClient

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = AnthropicClient(MODEL_REGISTRY["claude-haiku-5-5"], config)
    stub = MagicMock()
    stub.messages.create.return_value = response or _anthropic_response()
    client._client = stub
    return client, stub


def test_haiku_aliases_resolve_to_the_pinned_id():
    assert normalize_model_key("haiku") == "claude-haiku-5-5"
    assert normalize_model_key("claude-haiku-5.5") == "claude-haiku-5-5"
    option = get_model_option("claude-haiku-5-5")
    assert option.model == "claude-haiku-5-5"
    assert option.default_temperature is None
    assert "claude-haiku-5-5" in TEXT_EXTENDED_MODELS


def test_anthropic_requires_its_own_key(monkeypatch):
    from common.llm_provider import AnthropicClient

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        AnthropicClient(MODEL_REGISTRY["claude-haiku-5-5"])


def test_anthropic_structured_sends_the_sdk_schema_and_validates_itself(monkeypatch):
    """``parse()`` would validate before ``stop_reason`` could be read."""
    import anthropic

    client, stub = _anthropic_client_with_stub(monkeypatch)

    result = client.generate_structured("system", "user", _Sample,
                                        config=LLMConfig(reasoning_effort="medium"))

    assert result == _Sample(required_field="ok")
    stub.messages.parse.assert_not_called()
    kwargs = stub.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-haiku-5-5"
    assert kwargs["system"] == [
        {"type": "text", "text": "system", "cache_control": {"type": "ephemeral"}},
    ]
    assert "cache_control" not in kwargs  # top-level would cache the varying item too
    assert kwargs["messages"] == [{"role": "user", "content": "user"}]
    assert kwargs["output_config"]["effort"] == "medium"
    assert kwargs["output_config"]["format"] == {
        "type": "json_schema", "schema": anthropic.transform_schema(_Sample),
    }
    assert kwargs["output_config"]["format"]["schema"]["additionalProperties"] is False
    for absent in ("temperature", "top_p", "top_k", "thinking"):
        assert absent not in kwargs


def test_anthropic_minimal_effort_means_its_lowest_level(monkeypatch):
    client, stub = _anthropic_client_with_stub(monkeypatch)
    client.generate("system", "user", config=LLMConfig(reasoning_effort="minimal"))
    assert stub.messages.create.call_args.kwargs["output_config"] == {"effort": "low"}


def test_anthropic_falls_back_to_the_model_default_effort(monkeypatch):
    client, stub = _anthropic_client_with_stub(monkeypatch)
    client.generate("system", "user")
    assert stub.messages.create.call_args.kwargs["output_config"] == {"effort": "medium"}


def test_anthropic_reads_the_answer_past_thinking_blocks(monkeypatch):
    client, _ = _anthropic_client_with_stub(
        monkeypatch, response=_anthropic_response(text=" Texte complet. "))
    assert client.generate("system", "user") == "Texte complet."
    assert client.usage.input_tokens == 120
    assert client.usage.cached_input_tokens == 20
    assert client.usage.reasoning_tokens == 12


def test_anthropic_surfaces_a_refusal_with_its_category(monkeypatch):
    client, _ = _anthropic_client_with_stub(monkeypatch, response=_anthropic_response(
        text="I can't help with that.", stop_reason="refusal", category="general_harms"))
    with pytest.raises(BlockedOutputError, match="refusal.*general_harms"):
        client.generate_structured("system", "user", _Sample)


def test_anthropic_refusal_is_not_retried(monkeypatch):
    client, stub = _anthropic_client_with_stub(monkeypatch, response=_anthropic_response(
        text="I can't help with that.", stop_reason="refusal"))
    with pytest.raises(BlockedOutputError):
        _retried(lambda: client.generate_structured("system", "user", _Sample))
    assert stub.messages.create.call_count == 1


def test_anthropic_thinking_with_no_answer_is_not_an_empty_result(monkeypatch):
    client, _ = _anthropic_client_with_stub(
        monkeypatch, response=_anthropic_response(text=None))
    with pytest.raises(ValueError, match="No output"):
        client.generate_structured("system", "user", _Sample)


def test_recorded_anthropic_effort_is_the_one_sent():
    from common.run_context import model_context

    option = MODEL_REGISTRY["claude-haiku-5-5"]
    recorded = model_context(option, LLMConfig(reasoning_effort="minimal"))
    assert recorded["configuration"]["reasoning_effort"] == "low"
    assert recorded["provider"] == "anthropic"


# --- Sampling temperature -------------------------------------------------
#
# Temperature is a per-vendor decision recorded in MODEL_REGISTRY, not a knob
# pipelines turn. Google, Alibaba and DeepSeek all warn that lowering it degrades
# their models — Gemini 3 and Qwen name looping/endless repetition specifically.


def test_gemini_models_declare_no_temperature():
    """Google recommends sending no temperature at all for Gemini 3."""
    for key in ("gemini-3.7-flash", "gemini-flash", "gemini-flash-lite",
                "gemini-pro", "gemma-4"):
        assert MODEL_REGISTRY[key].default_temperature is None, key


def test_vendor_temperature_defaults_match_published_guidance():
    # DeepSeek V4 model card: "temperature = 1.0, top_p = 1.0" for every mode.
    assert MODEL_REGISTRY["deepseek-v4-flash"].default_temperature == 1.0
    assert MODEL_REGISTRY["deepseek-v4-flash-0731"].default_temperature == 1.0
    assert MODEL_REGISTRY["deepseek-v4-pro"].default_temperature == 1.0
    # Qwen's published non-thinking recipe.
    assert MODEL_REGISTRY["qwen3.5-moe"].default_temperature == 0.7
    # Qwen3.8 carries the *thinking-mode* recipe instead — 1.0 (with top_p 0.95,
    # top_k 20, both left to the server), which is what generation_config.json
    # ships. The 0.7 above is the same vendor's non-thinking figure, and these
    # models always run thinking-on: inheriting 0.7 from the neighbouring entry
    # would be a quiet misconfiguration, not a rounding.
    for key in ("qwen3.8-27b-selfhosted", "qwen3.8-27b-openrouter"):
        assert MODEL_REGISTRY[key].default_temperature == 1.0, key
    # Mistral is the one vendor recommending a low value (0.05-0.20).
    assert MODEL_REGISTRY["mistral-large"].default_temperature == 0.2
    assert MODEL_REGISTRY["ministral-14b"].default_temperature == 0.2


def _gemini_client(monkeypatch, key="gemini-flash"):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.setattr("common.llm_provider.genai", MagicMock())
    return GeminiGenerateContentClient(MODEL_REGISTRY[key])


def _text_client(monkeypatch):
    return GeminiGenerateContentClient(MODEL_REGISTRY["gemini-3.8-flash"])._client


def _page_client(monkeypatch):
    from common.gemini_utils import build_gemini_client

    return build_gemini_client("test-key")


@pytest.mark.parametrize("build", [_text_client, _page_client])
def test_the_vertex_setting_never_sends_an_api_key_to_vertex(monkeypatch, build):
    """``GOOGLE_GENAI_USE_VERTEXAI`` is set for OCR, in the ``.env`` every pipeline
    reads. The SDK reads it too, and sent the Developer API key to Vertex AI."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "a-project")
    for name in ("GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE"):
        monkeypatch.setenv(name, "1" if build is _page_client else "0")
    client = build(monkeypatch)
    assert not client.vertexai
    assert "generativelanguage" in client._api_client._http_options.base_url


def test_the_text_client_follows_the_vertex_setting(monkeypatch):
    """It looked at the path of a credentials file instead, so a ``gcloud`` login
    was told that GEMINI_API_KEY is not set."""
    monkeypatch.setattr("common.llm_provider.genai", MagicMock())
    for name in ("GEMINI_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_LOCATION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "1")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "a-project")
    GeminiGenerateContentClient(MODEL_REGISTRY["gemini-3.8-flash"])

    from common import llm_provider

    kwargs = llm_provider.genai.Client.call_args.kwargs
    assert (kwargs["vertexai"], kwargs["project"], kwargs["location"]) == (True, "a-project", "global")
    assert "api_key" not in kwargs

    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "0")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiGenerateContentClient(MODEL_REGISTRY["gemini-3.8-flash"])


def test_gemini_generation_config_omits_temperature(monkeypatch):
    """The key must be absent, not set to 1.0.

    Sending the nominal default is not the same request as sending nothing, and
    the recommendation is to send nothing.
    """
    client = _gemini_client(monkeypatch)

    kwargs = client._build_generation_config(client.config)

    assert "temperature" not in kwargs


def test_gemini_still_honors_an_explicit_temperature(monkeypatch):
    """Overriding stays possible — it just is not the default any more."""
    client = _gemini_client(monkeypatch)

    kwargs = client._build_generation_config(LLMConfig(temperature=0.4).merged_over(client.config))

    assert kwargs["temperature"] == 0.4


# --- Thinking levels ------------------------------------------------------
#
# Google's thinking ladder is per-model and changes between releases: Gemini 3.7
# Flash dropped MINIMAL, and ``gemini-flash-latest`` rolled onto it the same day.
# Every pipeline here asked for MINIMAL, so all of them started 400ing at once.
# The registry now states which rungs exist and clamps to the nearest.


def test_gemini_37_flash_has_no_minimal_rung():
    """Verified against the live API on 2026-08-14: LOW is the floor."""
    assert MODEL_REGISTRY["gemini-3.7-flash"].supported_thinking_levels == (
        "low", "medium", "high",
    )
    assert MODEL_REGISTRY["gemini-3.7-flash"].default_thinking_level == "LOW"


def test_rolling_flash_alias_tracks_37s_ladder():
    """``gemini-flash-latest`` follows the newest Flash; 3.7 and 3.8 both lack MINIMAL."""
    option = MODEL_REGISTRY["gemini-flash"]
    assert "minimal" not in option.supported_thinking_levels
    assert option.default_thinking_level == "LOW"


def test_clamp_rounds_minimal_up_to_the_shallowest_rung_that_exists():
    assert clamp_thinking_level("gemini-3.7-flash", "minimal") == "low"
    assert clamp_thinking_level("gemini-flash-latest", "MINIMAL") == "low"
    assert clamp_thinking_level("gemini-pro-latest", "minimal") == "low"


def test_clamp_leaves_supported_levels_alone():
    assert clamp_thinking_level("gemini-3.7-flash", "high") == "high"
    assert clamp_thinking_level("gemini-3.6-flash", "minimal") == "minimal"
    assert clamp_thinking_level("gemini-3.5-flash-lite", "minimal") == "minimal"
    assert clamp_thinking_level("gemini-3.7-flash", None) is None


def test_clamp_reproduces_the_gemma_mapping_it_replaced():
    """Gemma has only MINIMAL and HIGH; ties round up, so MEDIUM -> HIGH.

    This was hand-coded in the Gemini adapter before the ladder became data.
    The panel asks Gemma for "medium" and must land on high, not on a
    non-reasoning mode.
    """
    assert clamp_thinking_level("gemma-4-31b-it", "medium") == "high"
    assert clamp_thinking_level("gemma-4-31b-it", "low") == "minimal"
    assert clamp_thinking_level("gemma-4-31b-it", "high") == "high"


def test_clamp_passes_through_unknown_models_and_levels():
    """Guessing a restriction would silently downgrade an unprobed model."""
    assert clamp_thinking_level("some-future-model", "minimal") == "minimal"
    assert clamp_thinking_level("gemini-3.7-flash", "ludicrous") == "ludicrous"


def test_gemini_client_clamps_before_calling_the_sdk(monkeypatch):
    """The end-to-end guard: a MINIMAL request must not reach 3.7 Flash."""
    client = _gemini_client(monkeypatch, key="gemini-3.7-flash")

    kwargs = client._build_generation_config(
        LLMConfig(thinking_level="minimal").merged_over(client.config)
    )

    assert kwargs["thinking_config"].thinking_level == "LOW"


def test_openrouter_sends_the_vendor_default_temperature(monkeypatch):
    """A pipeline that sets no temperature gets Qwen's 0.7, not a low default."""
    client, stub = _openrouter_client_with_stub(monkeypatch, message=_message(content="ok"))

    client.generate("system", "user")

    assert stub.chat.completions.create.call_args.kwargs["temperature"] == 0.7


# ---------------------------------------------------------------------------
# Mistral reasoning mode
#
# Mistral Small 4 is a hybrid instruct/reasoning model whose API accepts only
# reasoning_effort none|high, and which switches message.content from a string
# to a thinking/text chunk list once reasoning is on. Both facts broke real
# calls before they were handled; these lock in the fixes.
# ---------------------------------------------------------------------------

def test_mistral_content_text_plain_string():
    from common.llm_provider import MistralClient

    assert MistralClient._content_text("hello") == "hello"
    assert MistralClient._content_text(None) == ""


def test_mistral_content_text_drops_thinking_chunk():
    """The thinking chunk is a scratchpad, not the answer — it must not be parsed."""
    from common.llm_provider import MistralClient

    content = [
        {"type": "thinking", "thinking": ["let me reason about this"], "closed": True},
        {"type": "text", "text": '{"polarite": "Neutre"}'},
    ]
    assert MistralClient._content_text(content) == '{"polarite": "Neutre"}'


def test_mistral_content_text_handles_sdk_objects():
    """Chunks arrive as SDK objects on some call paths, plain dicts on others."""
    from common.llm_provider import MistralClient

    class _Chunk:
        def __init__(self, type_, text=None):
            self.type = type_
            self.text = text

    content = [_Chunk("thinking"), _Chunk("text", '{"ok": true}')]
    assert MistralClient._content_text(content) == '{"ok": true}'


def test_mistral_rounds_medium_effort_up_to_high():
    """The panel asks for medium; Mistral has no medium, so it must not 400.

    Rounding up keeps Mistral in the reasoning regime like the rest of the
    panel; rounding down to 'none' would make it the only non-reasoning member.
    """
    from common.llm_provider import MODEL_REGISTRY, LLMConfig, MistralClient

    option = MODEL_REGISTRY["mistral-small"]
    assert option.supported_reasoning_efforts == ("none", "high")

    client = MistralClient.__new__(MistralClient)
    client.option = option
    resolved = client._resolve_reasoning_effort(LLMConfig(reasoning_effort="medium"))
    assert resolved == "high"


def test_mistral_forwards_supported_effort_unchanged():
    from common.llm_provider import MODEL_REGISTRY, LLMConfig, MistralClient

    client = MistralClient.__new__(MistralClient)
    client.option = MODEL_REGISTRY["mistral-small"]
    assert client._resolve_reasoning_effort(LLMConfig(reasoning_effort="high")) == "high"
    assert client._resolve_reasoning_effort(LLMConfig(reasoning_effort="none")) == "none"


def test_mistral_without_reasoning_support_sends_nothing():
    """Ministral 14B declares no efforts, so none is sent at all."""
    from common.llm_provider import MODEL_REGISTRY, LLMConfig, MistralClient

    client = MistralClient.__new__(MistralClient)
    client.option = MODEL_REGISTRY["ministral-14b"]
    assert client._resolve_reasoning_effort(LLMConfig(reasoning_effort="medium")) is None


@pytest.mark.parametrize("effort", ["high", "none"])
def test_mistral_structured_sends_the_strict_schema(effort):
    """``chat.parse()`` cannot read a reasoning reply and raises on a cut-off one,
    so every request goes through ``chat.complete()`` — but with the schema
    ``parse()`` sends, not a bare ``model_json_schema()`` that omits
    ``additionalProperties``."""
    from common.llm_provider import MistralClient

    client = MistralClient.__new__(MistralClient)
    client.option = MODEL_REGISTRY["mistral-small"]
    client.config = LLMConfig(reasoning_effort=effort)
    client.usage = MagicMock()
    stub = MagicMock()
    stub.chat.complete.return_value.choices = [
        MagicMock(message=MagicMock(content='{"required_field": "ok", "optional_field": 1}'))
    ]
    client._client = stub

    result = client.generate_structured("system", "user", _Sample)

    assert result.required_field == "ok"
    sent = stub.chat.complete.call_args.kwargs["response_format"]
    assert sent["json_schema"]["strict"] is True
    assert sent["json_schema"]["schema"]["additionalProperties"] is False
    assert stub.chat.complete.call_args.kwargs["reasoning_effort"] == effort
    stub.chat.parse.assert_not_called()


@pytest.mark.parametrize("key, requested, sent", [
    # Mistral models with no ``none``: it was dropped, so they ran at their default.
    ("mistral-large-4", "none", "low"), ("mistral-large-4", "minimal", "low"),
    ("glm-5.3-mistral", "minimal", "low"), ("glm-5.3-mistral", "medium", "high"),
    ("mistral-small", "minimal", "none"), ("mistral-small", "low", "none"),
    # OpenAI models with a ladder: sent as asked, which is a 400.
    ("gpt-6.2-sol", "none", "low"), ("gpt-6.2-astra", "minimal", "low"),
    ("gpt-6.1-terra", "none", "none"), ("gpt-6.1-terra", "medium", "medium"),
    # No ladder declared: as asked, or nothing at all.
    ("gpt-6-luna", "none", "none"), ("ministral-14b", "medium", None),
])
def test_as_little_as_possible_means_the_lowest_level_there_is(key, requested, sent):
    from common.llm_registry import resolve_reasoning_effort

    assert resolve_reasoning_effort(MODEL_REGISTRY[key], requested) == sent


def test_openai_receives_the_effort_the_checkpoint_records(monkeypatch):
    """The record was snapped to the model's ladder, the request was not."""
    from common.run_context import model_context

    client, stub = _openai_client_with_stub(monkeypatch, key="gpt-6.2-sol")
    config = LLMConfig(reasoning_effort="none")
    client.generate("system", "user", config=config)
    client.generate_structured("system", "user", _Sample, config=config)

    recorded = model_context(client.option, config)["configuration"]["reasoning_effort"]
    assert recorded == "low"
    for call in stub.responses.create.call_args_list:
        assert call.kwargs["reasoning"] == {"effort": recorded}


def test_recorded_reasoning_effort_is_the_one_sent():
    """A checkpoint must name what the provider received.

    Mistral Small 4 has no ``medium``: the client rounds it up to ``high``, so
    the run record has to say ``high`` too, not drop the field.
    """
    from common.run_context import model_context

    option = MODEL_REGISTRY["mistral-small"]
    recorded = model_context(option, LLMConfig(reasoning_effort="medium"))
    assert recorded["configuration"]["reasoning_effort"] == "high"
    recorded = model_context(option, LLMConfig(reasoning_effort="low"))
    assert recorded["configuration"]["reasoning_effort"] == "none"


def test_recorded_configuration_is_unchanged_where_nothing_is_snapped():
    """Existing checkpoints must still match: only a snapped value may change."""
    from common.run_context import model_context

    luna = model_context(MODEL_REGISTRY["gpt-6-luna"], LLMConfig(reasoning_effort="medium"))
    assert luna["configuration"]["reasoning_effort"] == "medium"
    deepseek = model_context(MODEL_REGISTRY["deepseek-v4-flash-0731"], LLMConfig(reasoning_effort="medium"))
    assert deepseek["configuration"]["reasoning_effort"] == "low"  # its default
    # Mistral Large declares no ladder: the request is kept as recorded before.
    large = model_context(MODEL_REGISTRY["mistral-large"], LLMConfig(reasoning_effort="medium"))
    assert large["configuration"]["reasoning_effort"] == "medium"
    assert "request_timeout_seconds" not in large["configuration"]


def test_gemini_sends_no_thinking_level_it_was_not_given(monkeypatch):
    """A rung is never guessed from a model's name."""
    client = _gemini_client(monkeypatch)
    kwargs = client._build_generation_config(LLMConfig())
    assert "thinking_config" not in kwargs


# --- Gemini 3.8 Flash and GPT-6 Sol -----------------------------------------


def test_gemini_38_flash_has_no_minimal_rung():
    """Google's documentation: low/medium/high, MINIMAL is a validation error."""
    option = MODEL_REGISTRY["gemini-3.8-flash"]
    assert option.model == "gemini-3.8-flash"
    assert option.supported_thinking_levels == ("low", "medium", "high")
    assert option.default_temperature is None
    assert clamp_thinking_level("gemini-3.8-flash", "minimal") == "low"


def test_gpt_62_sol_takes_the_sol_slot_and_keeps_older_sols_reachable():
    assert get_model_option("sol").model == "gpt-6.2-sol"
    assert get_model_option("gpt-6.1-sol").model == "gpt-6.1-sol"
    assert get_model_option("terra").model == "gpt-6.1-terra"
    assert get_model_option("gpt-6-sol").model == "gpt-6-sol"
    assert get_model_option("openai:gpt-6-sol").model == "gpt-6-sol"
    assert get_model_option("gpt-5.6-sol").model == "gpt-5.6-sol"
    assert get_model_option("gpt-5.6").model == "gpt-5.6-sol"


def test_models_without_authority_items_stay_out_of_stamping_tiers():
    """No Omeka authority item yet, so it may not sit where a run's model is
    stamped — only in the correction tier, which stamps nothing."""
    from common.iwac_config import AI_MODEL_ITEMS
    from common.llm_registry import DOCUMENT_MODELS

    for key in TEXT_FULL_MODELS:
        if key in AI_MODEL_ITEMS:
            continue
        for tier in (TEXT_ECONOMY_MODELS, TEXT_EXTENDED_MODELS, DOCUMENT_MODELS):
            assert key not in tier
    assert normalize_model_key("gemini-3.8") == "gemini-3.8-flash"


@pytest.mark.parametrize("key", ["gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"])
def test_gemini_4_models_are_registered(key):
    """No MINIMAL rung (Hydrogen and Carbon verified live 2026-11-14). A key
    without an authority item stays in the correction tier, which writes no
    model annotation."""
    from common.iwac_config import AI_MODEL_ITEMS
    from common.llm_registry import DOCUMENT_MODELS

    option = MODEL_REGISTRY[key]
    assert option.model == key
    assert option.default_temperature is None
    assert clamp_thinking_level(key, "minimal") == "low"
    assert key in TEXT_FULL_MODELS
    if key not in AI_MODEL_ITEMS:
        for tier in (TEXT_ECONOMY_MODELS, TEXT_EXTENDED_MODELS, DOCUMENT_MODELS):
            assert key not in tier


def test_gemini_4_replaces_pro_wherever_a_pipeline_offers_gemini():
    from common.iwac_config import AI_MODEL_ITEMS
    from common.llm_registry import DOCUMENT_MODELS, TEXT_OPEN_MODELS

    for tier in (TEXT_ECONOMY_MODELS, TEXT_EXTENDED_MODELS, TEXT_FULL_MODELS,
                 TEXT_OPEN_MODELS, DOCUMENT_MODELS):
        assert "gemini-pro" not in tier
        assert "gemini-3.1-pro" not in tier
    for key in ("gemini-4-hydrogen", "gemini-4-carbon"):
        assert key in DOCUMENT_MODELS
        assert key in AI_MODEL_ITEMS
    # Kept registered: old OCR runs and transcripts still name it.
    assert "gemini-3.1-pro" in AI_MODEL_ITEMS


def test_multimodal_deadline_follows_the_registry():
    from common.gemini_utils import (
        DEFAULT_MULTIMODAL_REQUEST_TIMEOUT_SECONDS,
        multimodal_timeout_for,
    )

    assert multimodal_timeout_for("gemini-4-carbon") == 900.0
    assert multimodal_timeout_for("gemini-4-neon") == 900.0
    assert multimodal_timeout_for("gemini-4-hydrogen") == DEFAULT_MULTIMODAL_REQUEST_TIMEOUT_SECONDS
    assert multimodal_timeout_for(None) == DEFAULT_MULTIMODAL_REQUEST_TIMEOUT_SECONDS


def test_gemini_4_continuation_counts_as_cut_off():
    from common.gemini_utils import finish_reason_name
    from common.llm_provider import TruncatedOutputError, _raise_if_truncated

    assert finish_reason_name("FinishReason.CONTINUATION") == "MAX_TOKENS"
    assert finish_reason_name("STOP") == "STOP"
    with pytest.raises(TruncatedOutputError):
        _raise_if_truncated("gemini", "gemini-4-carbon", "CONTINUATION")


def test_rerouted_gemini_3_7_is_offered_nowhere():
    """Google answers gemini-3.7-flash with 3.8 (model_version, 2026-10-23)."""
    from common.iwac_config import AI_MODEL_ITEMS
    from common.llm_registry import DOCUMENT_MODELS, TEXT_OPEN_MODELS

    for tier in (TEXT_ECONOMY_MODELS, TEXT_EXTENDED_MODELS, TEXT_FULL_MODELS,
                 TEXT_OPEN_MODELS, DOCUMENT_MODELS):
        assert "gemini-3.7-flash" not in tier
    assert normalize_model_key("gemini") == "gemini-3.8-flash"
    assert normalize_model_key("flash") == "gemini-3.8-flash"
    assert AI_MODEL_ITEMS["gemini-3.8-flash"]["item_id"] == 195175


@pytest.mark.parametrize("requested, served", [
    ("gemini-3.8-flash", "gemini-3.8-flash"),
    ("gemini-3.8-flash", "gemini-3.8-flash-001"),
    ("gemini-flash-latest", "gemini-3.8-flash"),   # rolling alias names no version
    ("gemini-3.8-flash", None),                    # nothing reported
])
def test_served_model_accepted(requested, served):
    from common.llm_registry import check_served_model
    check_served_model(requested, served)


def test_served_model_mismatch_stops_the_run():
    from common.llm_registry import check_served_model
    from common.rate_limiter import QuotaExhaustedError, ServedModelMismatchError

    with pytest.raises(ServedModelMismatchError) as caught:
        check_served_model("gemini-3.7-flash", "gemini-3.8-flash")
    # Every pipeline already stops on QuotaExhaustedError and keeps its output.
    assert isinstance(caught.value, QuotaExhaustedError)
    with pytest.raises(ServedModelMismatchError):
        check_served_model("gemini-3.8-flash", "gemini-3.8-flash-lite")


# --- A cut-off answer is an error, never a result ---------------------------

def _bare_client(cls, key):
    """A client with a stub SDK and no constructor side effects."""
    client = cls.__new__(cls)
    client.option = MODEL_REGISTRY[key]
    client.config = LLMConfig()
    client.usage = MagicMock()
    client._client = MagicMock()
    return client


def _cut_off_clients():
    from types import SimpleNamespace

    from google.genai import types as genai_types

    from common.llm_provider import MistralClient

    openai = _bare_client(OpenAIResponsesClient, "gpt-6-luna")
    openai._client.responses.create.return_value = SimpleNamespace(
        status="incomplete",
        incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        output_text="La première moitié", usage=None,
    )
    gemini = _bare_client(GeminiGenerateContentClient, "gemini-3.7-flash")
    gemini._client.models.generate_content.return_value = SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason=genai_types.FinishReason.MAX_TOKENS)],
        text="La première moitié", usage_metadata=None,
    )
    mistral = _bare_client(MistralClient, "mistral-large")
    mistral._client.chat.complete.return_value = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="length",
                                 message=SimpleNamespace(content="La première moitié"))],
        usage=None,
    )
    openrouter = _bare_client(OpenRouterClient, "deepseek-v4-flash-0731")
    openrouter._client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="length",
                                 message=SimpleNamespace(content="La première moitié", refusal=None))],
        usage=None,
    )
    from common.llm_provider import AnthropicClient

    claude = _bare_client(AnthropicClient, "claude-haiku-5-5")
    claude._client.messages.create.return_value = SimpleNamespace(
        stop_reason="max_tokens",
        content=[SimpleNamespace(type="text", text="La première moitié")],
        usage=None,
    )
    return {"openai": openai, "gemini": gemini, "mistral": mistral,
            "openrouter": openrouter, "anthropic": claude}


@pytest.mark.parametrize("route", ["openai", "gemini", "mistral", "openrouter", "anthropic"])
def test_a_cut_off_answer_raises_instead_of_returning_half(route):
    """Returned as text, a truncated correction reads as complete and step 03
    would upload it as the item's full text."""
    from common.llm_provider import TruncatedOutputError

    client = _cut_off_clients()[route]
    with pytest.raises(TruncatedOutputError):
        client.generate("system", "user")
    # Half a JSON document is not a formatting error to ask again about.
    with pytest.raises(TruncatedOutputError):
        client.generate_structured("system", "user", _Sample)


def test_openai_answers_only_when_the_response_is_finished(monkeypatch):
    """Without a reason, half an answer was returned as a whole one, and a
    failed response as an empty string."""
    from common.llm_provider import TruncatedOutputError
    from common.retry import PermanentError

    client, _ = _openai_client_with_stub(
        monkeypatch, text="La première moitié", status="incomplete", incomplete_details=None)
    with pytest.raises(TruncatedOutputError):
        client.generate("system", "user")

    client, _ = _openai_client_with_stub(
        monkeypatch, output=[], status="failed", error=MagicMock(message="server_error"))
    with pytest.raises(RuntimeError, match="server_error") as caught:
        client.generate("system", "user")
    assert not isinstance(caught.value, PermanentError), "worth another try"


@pytest.mark.parametrize("route", ["mistral", "openrouter"])
def test_a_generation_that_broke_partway_is_an_error(route):
    from common.retry import PermanentError

    client = _cut_off_clients()[route]
    send = client._client.chat.complete if route == "mistral" else client._client.chat.completions.create
    send.return_value.choices[0].finish_reason = "error"
    with pytest.raises(RuntimeError, match="failed before finishing") as caught:
        client.generate("system", "user")
    assert not isinstance(caught.value, PermanentError), "worth another try"


def test_a_finished_answer_is_returned():
    from types import SimpleNamespace

    client = _bare_client(OpenRouterClient, "deepseek-v4-flash-0731")
    client._client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop",
                                 message=SimpleNamespace(content=" Texte complet. ", refusal=None))],
        usage=None,
    )
    assert client.generate("system", "user") == "Texte complet."


def test_a_truncated_answer_is_never_retried():
    """The same request is cut at the same place; a retry only pays again."""
    from common.llm_provider import TruncatedOutputError
    from common.retry import retry_with_backoff

    calls = []

    @retry_with_backoff(max_retries=3, base_delay=0.01)
    def call():
        calls.append(1)
        raise TruncatedOutputError("OpenRouter", "deepseek/deepseek-v4-flash-0731", "length")

    with pytest.raises(TruncatedOutputError):
        call()
    assert len(calls) == 1


# --- Gemini 4 Neon; Argon dropped ------------------------------------------


def test_gemini_4_neon_offers_xhigh_but_no_minimal():
    option = get_model_option("neon")
    assert option.model == "gemini-4-neon"
    assert option.supported_thinking_levels == ("low", "medium", "high", "xhigh")
    assert option.default_temperature is None
    assert clamp_thinking_level("gemini-4-neon", "minimal") == "low"


@pytest.mark.parametrize("name", ["gemini-4-argon", "argon", "gemini-argon", "gemini-4"])
def test_argon_names_resolve_to_carbon(name):
    """Google answers Argon with Carbon from 2026-12-15. Resolving there in the
    registry means a run records the model that really answered, instead of
    stamping Argon and failing ``check_served_model`` mid-run."""
    from common.iwac_config import AI_MODEL_ITEMS, RETIRED_AI_MODEL_ITEM_IDS
    from common.llm_registry import DOCUMENT_MODELS, TEXT_OPEN_MODELS

    assert get_model_option(name).model == "gemini-4-carbon"
    assert "gemini-4-argon" not in MODEL_REGISTRY
    assert "gemini-4-argon" not in AI_MODEL_ITEMS
    assert 217962 in RETIRED_AI_MODEL_ITEM_IDS
    for tier in (TEXT_ECONOMY_MODELS, TEXT_EXTENDED_MODELS, TEXT_FULL_MODELS,
                 TEXT_OPEN_MODELS, DOCUMENT_MODELS):
        assert "gemini-4-argon" not in tier


@pytest.mark.parametrize("key", ["gpt-6.2-sol", "gpt-6.2-astra"])
def test_gpt_62_takes_the_full_tier_from_its_predecessors(key):
    from common.iwac_config import AI_MODEL_ITEMS

    option = MODEL_REGISTRY[key]
    assert option.model == key
    assert option.default_temperature is None
    assert "none" not in option.supported_reasoning_efforts
    assert key in TEXT_FULL_MODELS
    assert key not in AI_MODEL_ITEMS
    assert "gpt-6.1-sol" not in TEXT_FULL_MODELS
    assert "gpt-6-astra" not in TEXT_FULL_MODELS
    # Superseded, still reachable: older runs and checkpoints name them.
    assert get_model_option("gpt-6.1-sol").model == "gpt-6.1-sol"
    assert get_model_option("gpt-6-astra").model == "gpt-6-astra"


# --- Request shape ported from Kalamu ---------------------------------------


def test_gemini_text_requests_turn_the_adjustable_filters_off(monkeypatch):
    client = _gemini_client(monkeypatch, key="gemini-3.8-flash")

    kwargs = client._build_generation_config(client.config)

    thresholds = {s["category"]: s["threshold"] for s in kwargs["safety_settings"]}
    assert set(thresholds) == {
        "HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT",
    }
    assert set(thresholds.values()) == {"BLOCK_NONE"}


def _gemini_response(*, finish_reason="STOP", text="ok", block_reason=None, model_version="gemini-3.8-flash"):
    return MagicMock(
        text=text,
        model_version=model_version,
        prompt_feedback=MagicMock(block_reason=block_reason),
        candidates=[MagicMock(finish_reason=finish_reason)],
    )


@pytest.mark.parametrize("response", [
    _gemini_response(text=None, block_reason="PROHIBITED_CONTENT"),
    _gemini_response(text=None, finish_reason="SAFETY"),
    _gemini_response(text="La partie lue avant", finish_reason="RECITATION"),
    _gemini_response(text=None, finish_reason="OTHER"),
])
def test_gemini_text_block_is_an_error_not_an_empty_answer(monkeypatch, response):
    """Before, generate() returned "" and the pipeline saved it as the summary."""
    client = _gemini_client(monkeypatch, key="gemini-3.8-flash")
    client._client = MagicMock()
    client._client.models.generate_content.return_value = response

    with pytest.raises(BlockedOutputError):
        client.generate("system", "user")


def test_gemini_text_answer_passes(monkeypatch):
    client = _gemini_client(monkeypatch, key="gemini-3.8-flash")
    client._client = MagicMock()
    client._client.models.generate_content.return_value = _gemini_response(text=" Résumé ")

    assert client.generate("system", "user") == "Résumé"


def test_openai_caches_only_the_instructions(monkeypatch):
    """Implicit caching writes every article to the cache at 1.25x the input price."""
    client, stub = _openai_client_with_stub(monkeypatch)

    client.generate("instructions", "article")
    client.generate_structured("instructions", "article", _Sample)

    assert stub.responses.create.call_count == 2
    for call in stub.responses.create.call_args_list:
        kwargs = call.kwargs
        assert kwargs["prompt_cache_options"] == {"mode": "explicit"}
        developer, user = kwargs["input"]
        assert developer["role"] == "developer"
        assert developer["content"] == [{
            "type": "input_text", "text": "instructions",
            "prompt_cache_breakpoint": {"mode": "explicit"},
        }]
        assert user == {"role": "user", "content": "article"}


def test_openai_routes_one_system_prompt_to_one_cache(monkeypatch):
    """Without a key a run's requests scatter and each rebuilds the same cache."""
    client, stub = _openai_client_with_stub(monkeypatch)

    client.generate("instructions", "article one")
    client.generate_structured("instructions", "article two", _Sample)
    client.generate("other instructions", "article one")

    first, second, third = (c.kwargs["prompt_cache_key"] for c in stub.responses.create.call_args_list)
    assert first == second
    assert first == prompt_cache_key("instructions")
    assert first != third
    assert len(first) <= 64  # OpenAI's limit on the field
    assert "instructions" not in first


def test_mistral_routes_by_system_prompt_and_records_cache_hits(monkeypatch):
    from common.llm_provider import MistralClient

    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.setattr("common.llm_provider.Mistral", MagicMock())
    client = MistralClient(MODEL_REGISTRY["mistral-large-4"])
    stub = MagicMock()
    usage = MagicMock(prompt_tokens=3_000, completion_tokens=50,
                      prompt_tokens_details=MagicMock(cached_tokens=2_048))
    stub.chat.complete.return_value = MagicMock(
        choices=[MagicMock(finish_reason="stop", message=MagicMock(content="ok"))], usage=usage,
    )
    client._client = stub

    assert client.generate("instructions", "article") == "ok"

    assert stub.chat.complete.call_args.kwargs["prompt_cache_key"] == prompt_cache_key("instructions")
    assert client.usage.cached_input_tokens == 2_048


def test_openrouter_sends_no_cache_key_but_records_cache_writes(monkeypatch):
    """``require_parameters`` routes only to backends supporting every field
    sent, so an OpenAI-only field could leave a request with no backend."""
    client, stub = _openrouter_client_with_stub(monkeypatch, message=_message(content="ok"))
    response = stub.chat.completions.create.return_value
    response.usage = MagicMock(
        prompt_tokens=4_000, completion_tokens=10, cost=0.001,
        prompt_tokens_details=MagicMock(cached_tokens=0, cache_write_tokens=3_900),
        completion_tokens_details=MagicMock(reasoning_tokens=0),
    )

    client.generate("system", "user")

    kwargs = stub.chat.completions.create.call_args.kwargs
    assert "prompt_cache_key" not in kwargs
    assert "prompt_cache_key" not in kwargs["extra_body"]
    assert client.usage.cache_write_tokens == 3_900


def test_openai_plain_refusal_is_an_error_not_an_empty_answer(monkeypatch):
    refusal_item = MagicMock(type="message", phase=None,
                             content=[MagicMock(type="refusal", refusal="I can't help with that.")])
    client, _ = _openai_client_with_stub(monkeypatch, output=[refusal_item])

    with pytest.raises(BlockedOutputError, match="can't help"):
        client.generate("system", "user")


def test_openai_records_cache_writes(monkeypatch):
    usage = MagicMock(
        input_tokens=2_000, output_tokens=100,
        input_tokens_details=MagicMock(cached_tokens=0, cache_write_tokens=1_500),
        output_tokens_details=MagicMock(reasoning_tokens=0),
    )
    client, _ = _openai_client_with_stub(monkeypatch, usage=usage)

    client.generate("system", "user")

    assert client.usage.cache_write_tokens == 1_500
    assert "1,500 written to cache" in client.usage.summary()


def test_gemini_reads_the_sdk_enums_it_is_really_given(monkeypatch):
    from google.genai import types as genai_types

    client = _gemini_client(monkeypatch, key="gemini-3.8-flash")
    client._client = MagicMock()
    client._client.models.generate_content.return_value = _gemini_response(
        block_reason=genai_types.BlockedReason.BLOCKED_REASON_UNSPECIFIED,
        finish_reason=genai_types.FinishReason.STOP,
    )
    assert client.generate("system", "user") == "ok"

    client._client.models.generate_content.return_value = _gemini_response(
        text=None, block_reason=genai_types.BlockedReason.PROHIBITED_CONTENT,
    )
    with pytest.raises(BlockedOutputError, match="prohibited_content"):
        client.generate("system", "user")


def test_slow_gemini_4_models_get_the_deadline_google_advises(monkeypatch):
    """Google: HTTP timeouts of at least 15 minutes for hard prompts."""
    from common.llm_registry import DEFAULT_REQUEST_TIMEOUT_SECONDS

    assert _gemini_client(monkeypatch, key="gemini-4-carbon").config.request_timeout_seconds == 900.0
    assert _gemini_client(monkeypatch, key="gemini-4-neon").config.request_timeout_seconds == 900.0
    assert (_gemini_client(monkeypatch, key="gemini-3.8-flash").config.request_timeout_seconds
            == DEFAULT_REQUEST_TIMEOUT_SECONDS)
    monkeypatch.setattr("common.llm_provider.genai", MagicMock())
    tight = GeminiGenerateContentClient(
        MODEL_REGISTRY["gemini-4-carbon"], LLMConfig(request_timeout_seconds=60.0)
    )
    assert tight.config.request_timeout_seconds == 60.0


@pytest.mark.parametrize("key", ["gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"])
def test_gemini_4_opts_out_of_paid_cache_writes(monkeypatch, key):
    """Gemini 4 bills automatic cache writes at 1.25x from 2027-01-12."""
    from pydantic import BaseModel

    from common.gemini_utils import build_generation_config
    from common.llm_registry import disables_cache_writes

    assert MODEL_REGISTRY[key].disable_cache_writes is True
    assert disables_cache_writes(key) is True
    assert disables_cache_writes(MODEL_REGISTRY[key].model) is True

    # Text client: both plain and structured calls carry cacheControl.mode = "OFF".
    model_id = MODEL_REGISTRY[key].model
    client = _gemini_client(monkeypatch, key=key)
    client._client = MagicMock()
    client._client.models.generate_content.return_value = _gemini_response(
        text="ok", model_version=model_id,
    )
    assert client.generate("system", "user") == "ok"
    cfg = client._client.models.generate_content.call_args.kwargs["config"]
    assert cfg.http_options is not None
    assert cfg.http_options.extra_body == {"cacheControl": {"mode": "OFF"}}

    class _Reply(BaseModel):
        answer: str

    client._client.models.generate_content.return_value = _gemini_response(
        text='{"answer": "ok"}', model_version=model_id,
    )
    assert client.generate_structured("system", "user", _Reply).answer == "ok"
    structured_cfg = client._client.models.generate_content.call_args.kwargs["config"]
    assert structured_cfg.http_options is not None
    assert structured_cfg.http_options.extra_body == {"cacheControl": {"mode": "OFF"}}

    # Multimodal helper: same opt-out on GenerateContentConfig.
    mm_cfg = build_generation_config(MODEL_REGISTRY[key].model, system_instruction="system")
    assert mm_cfg.http_options is not None
    assert mm_cfg.http_options.extra_body == {"cacheControl": {"mode": "OFF"}}


def test_non_gemini_4_models_do_not_send_cache_control_opt_out(monkeypatch):
    from common.gemini_utils import build_generation_config
    from common.llm_registry import disables_cache_writes

    for key, option in MODEL_REGISTRY.items():
        expected = key.startswith("gemini-4-")
        assert option.disable_cache_writes is expected, key
        assert disables_cache_writes(option.model) is expected, option.model

    client = _gemini_client(monkeypatch, key="gemini-3.8-flash")
    client._client = MagicMock()
    client._client.models.generate_content.return_value = _gemini_response(text="ok")
    client.generate("system", "user")
    cfg = client._client.models.generate_content.call_args.kwargs["config"]
    assert cfg.http_options is None

    mm_cfg = build_generation_config("gemini-3.8-flash", system_instruction="system")
    assert mm_cfg.http_options is None


def test_gemini_4_cache_control_serializes_top_level_and_preserves_timeout():
    """Per-request http_options.extra_body must merge cacheControl at top level without losing client timeout."""
    from google import genai
    from google.genai import models as genai_models
    from google.genai import types as genai_types

    from common.gemini_utils import build_generation_config

    sdk_client = genai.Client(
        api_key="test-key",
        http_options=genai_types.HttpOptions(timeout=900_000),
    )
    cfg = build_generation_config("gemini-4-carbon", system_instruction="Transcribe.")
    params = genai_types._GenerateContentParameters(
        model="gemini-4-carbon",
        contents="page",
        config=cfg,
    )
    request_dict = genai_models._GenerateContentParameters_to_mldev(
        sdk_client._api_client, params, None, params
    )
    request_dict.pop("config", None)
    built = sdk_client._api_client._build_request(
        "post",
        "models/gemini-4-carbon:generateContent",
        request_dict,
        params.config.http_options,
    )
    assert built.timeout == 900.0
    assert built.data["cacheControl"] == {"mode": "OFF"}

