"""Dependency-free model catalog and generation configuration.

Provider SDK adapters live in :mod:`common.llm_provider`. Keeping this module
free of those optional imports makes model selection cheap to import and keeps
catalog/provenance changes separate from transport implementation changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional

from common.rate_limiter import ServedModelMismatchError


PROVIDER_OPENAI = "openai"
PROVIDER_GEMINI = "gemini"
PROVIDER_MISTRAL = "mistral"
PROVIDER_OPENROUTER = "openrouter"
#: An OpenAI-compatible endpoint you run yourself — vLLM on a GPU cluster, or
#: llama.cpp / LM Studio / TGI on anything smaller. Named for the *route*, as
#: ``gemma-4-openrouter`` is: the weights may be identical to a hosted entry,
#: but who sees the text is not, and that is what the provenance record has to
#: say. Unlike every other provider here the endpoint is deployment state, not
#: catalog state, so it is resolved from the environment by the adapter and
#: never written down in this file. See ``serving/README.md``.
PROVIDER_SELFHOSTED = "selfhosted"
#: Anthropic's Messages API, through the official ``anthropic`` SDK.
PROVIDER_ANTHROPIC = "anthropic"

OPENAI_SOL_MODEL = "gpt-6.2-sol"
OPENAI_TERRA_MODEL = "gpt-6.1-terra"
OPENAI_LUNA_MODEL = "gpt-6-luna"
DEFAULT_OPENAI_MODEL = OPENAI_LUNA_MODEL
OPENAI_FULL_MODEL = OPENAI_SOL_MODEL
DEFAULT_GEMINI_FLASH = "gemini-flash-latest"
DEFAULT_GEMINI_38_FLASH = "gemini-3.8-flash"
DEFAULT_GEMINI_37_FLASH = "gemini-3.7-flash"
DEFAULT_GEMINI_36_FLASH = "gemini-3.6-flash"
DEFAULT_GEMINI_FLASH_LITE = "gemini-flash-lite-latest"
DEFAULT_GEMINI_35_FLASH_LITE = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_31_FLASH_LITE = "gemini-3.1-flash-lite"
DEFAULT_GEMINI_31_PRO = "gemini-3.1-pro-preview"
DEFAULT_GEMINI_PRO = "gemini-pro-latest"
GEMINI_4_HYDROGEN = "gemini-4-hydrogen"
GEMINI_4_CARBON = "gemini-4-carbon"
GEMINI_4_NEON = "gemini-4-neon"
DEFAULT_GEMMA_4 = "gemma-4-31b-it"
DEFAULT_MISTRAL_LARGE = "mistral-large-2512"
DEFAULT_MINISTRAL_14B = "ministral-14b-2512"
DEFAULT_MISTRAL_SMALL = "mistral-small-2603"
ANTHROPIC_HAIKU_55_MODEL = "claude-haiku-5-5"
ANTHROPIC_SONNET_55_MODEL = "claude-sonnet-5-5"
ANTHROPIC_OPUS_55_MODEL = "claude-opus-5-5"
ANTHROPIC_FABLE_52_MODEL = "claude-fable-5-2"
OPENAI_ASTRA_MODEL = "gpt-6.2-astra"
MISTRAL_LARGE_4_MODEL = "mistral-large-4-0"
MISTRAL_GLM_53_MODEL = "zai-glm-5-3"
MISTRAL_GLM_53_FLASH_MODEL = "zai-glm-5-3-flash"
MISTRAL_DEEPSEEK_V41_FLASH_MODEL = "deepseek-v4-1-flash-1017"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_QWEN_MOE_MODEL = "qwen/qwen3.5-122b-a10b"
OPENROUTER_QWEN_SMALL_MOE_MODEL = "qwen/qwen3.5-35b-a3b"
OPENROUTER_QWEN_DENSE_MODEL = "qwen/qwen3.5-27b"
OPENROUTER_QWEN38_DENSE_MODEL = "qwen/qwen3.8-27b"
OPENROUTER_GEMMA_4_31B_MODEL = "google/gemma-4-31b-it"
OPENROUTER_DEEPSEEK_FLASH_0731_MODEL = "deepseek/deepseek-v4-flash-0731"
OPENROUTER_DEEPSEEK_FLASH_MODEL = "deepseek/deepseek-v4-flash"
OPENROUTER_DEEPSEEK_PRO_MODEL = "deepseek/deepseek-v4-pro"

#: What ``vllm serve Qwen/Qwen3.8-27B`` reports back from ``/v1/models``: the
#: served name defaults to the model path it was launched with, so this is the
#: Hugging Face repo id exactly. Serving under a different ``--served-model-name``
#: means changing this string too.
SELFHOSTED_QWEN38_MODEL = "Qwen/Qwen3.8-27B"

DEFAULT_TEXT_MODEL_KEY = "deepseek-v4-flash-0731"
# Deadline for one transport attempt. It exists to bound a hung socket, not to
# police slow-but-working calls: the longest legitimate text stage here is
# magazine-issue consolidation, which emits a whole table of contents in one
# structured response. 300s sits above that and below the OpenAI SDK's own 600s
# default. Stages wanting a tighter, resumable bound pass
# ``LLMConfig(request_timeout_seconds=...)`` — as the sentiment panel does.
DEFAULT_REQUEST_TIMEOUT_SECONDS = 300.0

OPENROUTER_PROVIDER_PREFS: Dict[str, Any] = {
    "data_collection": "deny",
    "require_parameters": True,
}
#: ``data_collection: "deny"`` keeps archive text on providers that, by
#: OpenRouter's account, do not collect user data — their stated policy, not a
#: contract. OpenRouter's separate ``zdr`` flag routes only to endpoints with a
#: formal zero-data-retention policy, at the price of a much shorter provider
#: list — for DeepSeek it can leave no eligible backend and
#: the request fails with a 503. So it is opt-in: set ``OPENROUTER_ZDR=1`` in
#: the environment for a run that must not be stored anywhere.
OPENROUTER_ZDR_ENV = "OPENROUTER_ZDR"
# App attribution only — neither header changes routing. ``X-OpenRouter-Title``
# is the current name; ``X-Title`` is kept as the documented legacy alias.
OPENROUTER_HEADERS: Dict[str, str] = {
    "HTTP-Referer": "https://github.com/fmadore/iwac-ai-pipelines",
    "X-OpenRouter-Title": "IWAC AI Pipelines",
    "X-Title": "IWAC AI Pipelines",
}


#: Google's adjustable harm categories, all sent at ``BLOCK_NONE`` by every
#: Gemini call here: archival newspapers report violence, religious conflict and
#: hate speech as their subject matter, and a filter tripping on that drops an
#: item. What no setting reaches (``PROHIBITED_CONTENT``, ``RECITATION``…) is
#: reported as a :class:`common.llm_provider.BlockedOutputError` instead.
GEMINI_SAFETY_CATEGORIES = (
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "HARM_CATEGORY_DANGEROUS_CONTENT",
)

#: Google's thinking levels, weakest first. The order is what
#: :func:`clamp_thinking_level` measures distance along, so it is API contract,
#: not decoration.
THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")


@dataclass(frozen=True)
class ModelOption:
    key: str
    provider: str
    model: str
    label: str
    description: str
    default_temperature: Optional[float] = None
    default_reasoning_effort: Optional[str] = "low"
    supported_reasoning_efforts: tuple = ()
    default_text_verbosity: str = "low"
    default_store: bool = False
    default_thinking_level: Optional[str] = None
    #: Which of :data:`THINKING_LEVELS` this model actually accepts. Empty means
    #: unconstrained. Google enforces this per model and rejects the rest with a 400
    #: ``INVALID_ARGUMENT``, so an unstated gap is not a soft preference — it is
    #: a pipeline that cannot make a single call. Verified against the live API,
    #: 2026-08-14.
    supported_thinking_levels: tuple = ()
    #: Transport deadline for one attempt, where the vendor advises more than
    #: :data:`DEFAULT_REQUEST_TIMEOUT_SECONDS`. A pipeline's own
    #: ``LLMConfig(request_timeout_seconds=...)`` still wins.
    request_timeout_seconds: Optional[float] = None
    #: Opt out of automatic prompt-cache writes (``cacheControl: {"mode": "OFF"}``
    #: on Gemini 4, where Google bills automatic cache writes at 1.25× from
    #: 2027-01-12). Pipelines send unique pages, documents or recordings on every
    #: call, so automatic caching would add a 25% input surcharge with little or
    #: no reuse.
    disable_cache_writes: bool = False


@dataclass
class LLMConfig:
    """Provider-neutral generation controls inherited over model defaults."""

    temperature: Optional[float] = None
    reasoning_effort: Optional[str] = None
    text_verbosity: Optional[str] = None
    store: Optional[bool] = None
    thinking_level: Optional[str] = None
    request_timeout_seconds: Optional[float] = None
    sdk_max_retries: Optional[int] = None
    #: OpenAI only: ``"flex"`` runs at roughly batch price on the live API in
    #: exchange for slower, occasionally refused (429) completions — the right
    #: setting for an overnight corpus pass; ``"priority"`` is the opposite
    #: trade. ``None`` sends nothing and the project default applies. Other
    #: providers ignore it.
    service_tier: Optional[str] = None

    def merged_over(self, base: "LLMConfig") -> "LLMConfig":
        """Return a copy where unset fields fall back to ``base``."""
        return LLMConfig(**{
            item.name: (
                getattr(self, item.name)
                if getattr(self, item.name) is not None
                else getattr(base, item.name)
            )
            for item in fields(self)
        })


MODEL_REGISTRY: Dict[str, ModelOption] = {
    # Prices are in/cached-in/out per 1M tokens, short-context tier, verified
    # against developers.openai.com/api/docs/pricing on 2026-08-06. They are
    # DESCRIPTIONS, not something the code computes with — but a stale one is not
    # harmless: the previous "$1/$6" for Luna was 5x the real rate and produced a
    # $50 corpus estimate for a job that costs ~$7. Re-check upstream before
    # quoting any of these; do not infer them from a model's tier name.
    "gpt-6-luna": ModelOption(
        "gpt-6-luna", PROVIDER_OPENAI, OPENAI_LUNA_MODEL,
        "ChatGPT (GPT-6 Luna)",
        "OpenAI Responses API — cost-optimized tier ($0.10/$0.01/$0.50 per 1M; verified 2026-09-22)",
    ),
    # Preserve the exact model for the sentiment panel and historical runs.
    "gpt-5.6-luna": ModelOption(
        "gpt-5.6-luna", PROVIDER_OPENAI, "gpt-5.6-luna",
        "ChatGPT (GPT-5.6 Luna)",
        "OpenAI Responses API — cost-optimized tier ($0.20/$0.02/$1.20 per 1M)",
    ),
    "gpt-5.6-terra": ModelOption(
        "gpt-5.6-terra", PROVIDER_OPENAI, "gpt-5.6-terra",
        "ChatGPT (GPT-5.6 Terra)",
        "OpenAI Responses API — balanced tier ($2/$0.20/$12 per 1M)",
    ),
    # Superseded by GPT-6.1 Sol, which took the generic aliases and the full
    # tier on 2026-11-08; the key stays reachable. Rates from OpenAI's model
    # page via its launch coverage (2026-09-22): input doubles and output rises
    # 1.5x on a request above 272K input tokens.
    "gpt-6-sol": ModelOption(
        "gpt-6-sol", PROVIDER_OPENAI, "gpt-6-sol",
        "ChatGPT (GPT-6 Sol)",
        "OpenAI Responses API — large tier ($2/$0.20/$10 per 1M; 2026-09-22 pricing)",
    ),
    # GPT-6.2 Sol and Astra (released 2026-11-17) supersede GPT-6.1 Sol and
    # GPT-6 Astra: they take the generic aliases and the full tier, and the
    # older keys stay reachable. Efforts low … max, no ``none``; no flex tier
    # on 6.2 or any later OpenAI model. Ids, ladders and rates from launch
    # coverage of OpenAI's model pages, read 2026-12-05 and not yet confirmed
    # by a call from this repo; Sol doubles its input and raises output to $15
    # above 272K input tokens. No authority items yet, so both sit only in
    # TEXT_FULL_MODELS (OCR correction, which writes no model annotation).
    "gpt-6.2-sol": ModelOption(
        "gpt-6.2-sol", PROVIDER_OPENAI, OPENAI_SOL_MODEL,
        "ChatGPT (GPT-6.2 Sol)",
        "OpenAI Responses API — large tier ($2/$0.10/$10 per 1M; 2026-11-17 pricing)",
        supported_reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
    ),
    "gpt-6.2-astra": ModelOption(
        "gpt-6.2-astra", PROVIDER_OPENAI, OPENAI_ASTRA_MODEL,
        "ChatGPT (GPT-6.2 Astra)",
        "OpenAI Responses API — most capable tier ($8/$0.40/$40 per 1M; 2026-11-17 pricing)",
        supported_reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
    ),
    # GPT-6.1 Sol superseded GPT-6 Sol at the same rate, and GPT-6.1 Terra is
    # the mid tier at half that. Efforts low … max (Terra also ``none``).
    # Rates and ladders from OpenAI's model pages as read by Kalamu
    # (``crates/catalog/catalog.json``, 2026-11-07); Kalamu's live run of
    # 2026-11-03 answered cleanly on Terra. Sol gave the full tier to 6.2 Sol
    # on 2026-12-05; Terra has no 6.2 successor and keeps its place.
    "gpt-6.1-sol": ModelOption(
        "gpt-6.1-sol", PROVIDER_OPENAI, "gpt-6.1-sol",
        "ChatGPT (GPT-6.1 Sol)",
        "OpenAI Responses API — large tier ($2/$0.10/$10 per 1M; 2026-11-07 pricing)",
        supported_reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
    ),
    "gpt-6.1-terra": ModelOption(
        "gpt-6.1-terra", PROVIDER_OPENAI, OPENAI_TERRA_MODEL,
        "ChatGPT (GPT-6.1 Terra)",
        "OpenAI Responses API — mid tier ($1/$0.05/$5 per 1M; 2026-11-07 pricing)",
        supported_reasoning_efforts=("none", "low", "medium", "high", "xhigh", "max"),
    ),
    # Superseded by GPT-6.2 Astra on 2026-12-05; reachable by key.
    "gpt-6-astra": ModelOption(
        "gpt-6-astra", PROVIDER_OPENAI, "gpt-6-astra",
        "ChatGPT (GPT-6 Astra)",
        "OpenAI Responses API — previous most capable tier",
    ),
    "gpt-5.6-sol": ModelOption(
        "gpt-5.6-sol", PROVIDER_OPENAI, "gpt-5.6-sol",
        "ChatGPT (GPT-5.6 Sol)",
        "OpenAI Responses API — previous flagship tier ($5/$0.50/$30 per 1M)",
    ),
    # Gemini 3.7 Flash dropped MINIMAL: the level its two predecessors defaulted
    # to is now a 400 on this model, and because ``gemini-flash-latest`` rolled
    # onto 3.7 the same day, the rolling entry below inherited the break. LOW is
    # the floor for both. See ``supported_thinking_levels`` and
    # ``clamp_thinking_level`` — pipelines still ask for MINIMAL meaning "as
    # little as this model allows", and the clamp is what makes that true.
    # Gemini 3.8 Flash (GA 2026-09-02). Verified live 2026-10-23: LOW, MEDIUM
    # and HIGH accepted, MINIMAL a 400; a PDF part takes ``media_resolution`` up
    # to HIGH. Google warns it spends more tokens by design on complex tasks, and
    # its introductory $0.75/$3.75 becomes $1.50/$7.50 per 1M on 2027-01-01.
    # Authority item 195175; the Flash entry of every tier.
    "gemini-3.8-flash": ModelOption(
        "gemini-3.8-flash", PROVIDER_GEMINI, DEFAULT_GEMINI_38_FLASH,
        "Gemini 3.8 Flash",
        "Google Gemini 3.8 Flash — version-pinned; $0.75/$3.75 per 1M until 2026-12-31",
        default_thinking_level="LOW",
        supported_thinking_levels=("low", "medium", "high"),
    ),
    # Deprecated: Google answers every request for this id with Gemini 3.8
    # Flash (``model_version`` says so; verified 2026-10-23), so a run on it is
    # refused by ``check_served_model``. The key stays for the annotations
    # already written with item 111774; no tier offers it.
    "gemini-3.7-flash": ModelOption(
        "gemini-3.7-flash", PROVIDER_GEMINI, DEFAULT_GEMINI_37_FLASH,
        "Gemini 3.7 Flash", "Google Gemini 3.7 Flash — deprecated, served by 3.8",
        default_thinking_level="LOW",
        supported_thinking_levels=("low", "medium", "high"),
    ),
    "gemini-flash": ModelOption(
        "gemini-flash", PROVIDER_GEMINI, DEFAULT_GEMINI_FLASH,
        "Gemini Flash", "Google Gemini Flash — rolling alias for the newest Flash",
        default_thinking_level="LOW",
        supported_thinking_levels=("low", "medium", "high"),
    ),
    "gemini-3.6-flash": ModelOption(
        "gemini-3.6-flash", PROVIDER_GEMINI, DEFAULT_GEMINI_36_FLASH,
        "Gemini 3.6 Flash", "Google Gemini 3.6 Flash — version-pinned Flash",
        default_thinking_level="MINIMAL",
    ),
    "gemini-flash-lite": ModelOption(
        "gemini-flash-lite", PROVIDER_GEMINI, DEFAULT_GEMINI_FLASH_LITE,
        "Gemini Flash-Lite", "Google Gemini Flash-Lite — cheapest rolling alias",
        default_thinking_level="MINIMAL",
    ),
    "gemini-3.5-flash-lite": ModelOption(
        "gemini-3.5-flash-lite", PROVIDER_GEMINI, DEFAULT_GEMINI_35_FLASH_LITE,
        "Gemini 3.5 Flash-Lite", "Google Gemini 3.5 Flash-Lite — version-pinned",
        default_thinking_level="MINIMAL",
    ),
    "gemini-3.1-flash-lite": ModelOption(
        "gemini-3.1-flash-lite", PROVIDER_GEMINI, DEFAULT_GEMINI_31_FLASH_LITE,
        "Gemini 3.1 Flash-Lite", "Google Gemini 3.1 Flash-Lite — version-pinned",
        default_thinking_level="MINIMAL",
    ),
    "gemini-3.1-pro": ModelOption(
        "gemini-3.1-pro", PROVIDER_GEMINI, DEFAULT_GEMINI_31_PRO,
        "Gemini 3.1 Pro", "Google Gemini 3.1 Pro — kept for its runs' provenance, no longer offered",
        default_thinking_level="LOW",
        supported_thinking_levels=("low", "medium", "high"),
    ),
    # Gemini 4. Hydrogen and Carbon verified live 2026-11-14: LOW, MEDIUM and
    # HIGH accepted, MINIMAL a 400, ``model_version`` naming the id asked for;
    # XHIGH (google-genai 3.x) only on Hydrogen. One non-streamed request
    # writes at most a "hop" (64K tokens, 32K on Carbon) and then stops with
    # ``CONTINUATION``; google-genai follows the continuation token itself,
    # and one that arrives without a token is read as MAX_TOKENS
    # (``gemini_utils.finish_reason_name``). Google advises HTTP deadlines of
    # at least 15 minutes for its slow thinkers on hard prompts. Temperature,
    # top_p and top_k are ignored; explicit ``cachedContents`` are refused, and
    # from 2027-01-12 Google bills automatic cache writes at 1.25×, so every
    # Gemini 4 entry sets ``disable_cache_writes=True`` to send
    # ``cacheControl: {"mode": "OFF"}``. Authority items 217961 and 217963.
    # Hydrogen and Carbon replace Pro in OCR, HTR, audio, video and issue
    # extraction. Argon (217962) was dropped on 2026-12-05: Google answers it
    # with Carbon from 2026-12-15, so its keys resolve to Carbon now.
    "gemini-4-hydrogen": ModelOption(
        "gemini-4-hydrogen", PROVIDER_GEMINI, GEMINI_4_HYDROGEN,
        "Gemini 4 Hydrogen",
        "Google Gemini 4 fast tier, after 3.8 Flash — $1.50/$7.50 per 1M",
        default_thinking_level="LOW",
        supported_thinking_levels=("low", "medium", "high", "xhigh"),
        disable_cache_writes=True,
    ),
    # Gemini 4 Neon (GA 2026-11-18), Google's suggested replacement for Argon:
    # between Hydrogen and Carbon in price, default HIGH thinking upstream.
    # Probed live 2026-12-08: MINIMAL a 400; LOW, MEDIUM, HIGH and XHIGH
    # accepted; ``model_version`` names ``gemini-4-neon``. Authority item
    # 242451. No free tier. Carbon's deadline until its latency is measured.
    "gemini-4-neon": ModelOption(
        "gemini-4-neon", PROVIDER_GEMINI, GEMINI_4_NEON,
        "Gemini 4 Neon",
        "Google Gemini 4 Neon — fast reasoning tier, after Hydrogen — $3/$15 per 1M",
        default_thinking_level="LOW",
        supported_thinking_levels=("low", "medium", "high", "xhigh"),
        request_timeout_seconds=900.0,
        disable_cache_writes=True,
    ),
    "gemini-4-carbon": ModelOption(
        "gemini-4-carbon", PROVIDER_GEMINI, GEMINI_4_CARBON,
        "Gemini 4 Carbon",
        "Google Gemini 4 strongest model — $4/$20 per 1M",
        default_thinking_level="LOW",
        supported_thinking_levels=("low", "medium", "high"),
        request_timeout_seconds=900.0,
        disable_cache_writes=True,
    ),
    "gemini-pro": ModelOption(
        "gemini-pro", PROVIDER_GEMINI, DEFAULT_GEMINI_PRO,
        "Gemini Pro", "Google Gemini Pro — rolling alias, no longer offered by any pipeline",
        default_thinking_level="LOW",
        supported_thinking_levels=("low", "medium", "high"),
    ),
    "gemma-4": ModelOption(
        "gemma-4", PROVIDER_GEMINI, DEFAULT_GEMMA_4,
        "Gemma 4 31B", "Google Gemma 4 31B dense open-weights flagship",
        default_thinking_level="HIGH",
        supported_thinking_levels=("minimal", "high"),
    ),
    "mistral-large": ModelOption(
        "mistral-large", PROVIDER_MISTRAL, DEFAULT_MISTRAL_LARGE,
        "Mistral Large 3", "Mistral AI Large 3 — 41B active multimodal MoE",
        default_temperature=0.2,
    ),
    # Mistral Large 4 (GA 2026-11-05; Medium 3.5 deprecated in its favour).
    # No temperature: Mistral's server default applies, as for the models it
    # hosts below.
    "mistral-large-4": ModelOption(
        "mistral-large-4", PROVIDER_MISTRAL, MISTRAL_LARGE_4_MODEL,
        "Mistral Large 4", "Mistral AI Large 4 — flagship, 1M context",
        default_reasoning_effort="low",
        supported_reasoning_efforts=("low", "medium", "high"),
    ),
    # Open weights that Mistral serves on its own servers with the same key:
    # the text goes to Mistral, not to Z.ai or DeepSeek. The route is half of
    # the provenance, hence the ``-mistral`` suffix. All three reject ``none``.
    "glm-5.3-mistral": ModelOption(
        "glm-5.3-mistral", PROVIDER_MISTRAL, MISTRAL_GLM_53_MODEL,
        "Z.ai GLM 5.3 (Mistral)", "Z.ai GLM 5.3 open weights, served by Mistral — text only",
        default_reasoning_effort="low",
        supported_reasoning_efforts=("low", "high", "max"),
    ),
    "glm-5.3-flash-mistral": ModelOption(
        "glm-5.3-flash-mistral", PROVIDER_MISTRAL, MISTRAL_GLM_53_FLASH_MODEL,
        "Z.ai GLM 5.3 Flash (Mistral)", "Z.ai GLM 5.3 Flash open weights, served by Mistral — $0.15/$0.50 per 1M",
        default_reasoning_effort="low",
        supported_reasoning_efforts=("low", "high", "max"),
    ),
    "deepseek-v4.1-flash-mistral": ModelOption(
        "deepseek-v4.1-flash-mistral", PROVIDER_MISTRAL, MISTRAL_DEEPSEEK_V41_FLASH_MODEL,
        "DeepSeek V4.1 Flash (Mistral)",
        "DeepSeek V4.1 Flash open weights, served by Mistral — preview, $0.30/$1.20 per 1M",
        default_reasoning_effort="low",
        supported_reasoning_efforts=("low", "high", "max"),
    ),
    "ministral-14b": ModelOption(
        "ministral-14b", PROVIDER_MISTRAL, DEFAULT_MINISTRAL_14B,
        "Ministral 3 14B", "Mistral Ministral 3 14B — fast and cost-effective",
        default_temperature=0.2,
    ),
    "mistral-small": ModelOption(
        "mistral-small", PROVIDER_MISTRAL, DEFAULT_MISTRAL_SMALL,
        "Mistral Small 4", "Mistral Small 4 (2603) — hybrid reasoning model",
        default_temperature=0.3,
        default_reasoning_effort=None,
        supported_reasoning_efforts=("none", "high"),
    ),
    # Claude Haiku 5.5, per Anthropic's model page and migration guide
    # (2026-10-17): 1M context, 128K output, adaptive thinking on by default,
    # and ``output_config.effort`` as the only depth control — low … max,
    # default medium. Any temperature but the default is a 400, so none is
    # declared. The rate depends on prompt length: $0.10/$0.50 per 1M up to a
    # 100K-token prompt, $0.50/$2.50 above. Anthropic deletes API inputs and
    # outputs within 30 days by default and its commercial terms exclude
    # training on them; there is no routing flag to set, unlike OpenRouter's.
    # Verified live 2026-10-20 (AI_NER/01, 8,045 articles).
    "claude-haiku-5-5": ModelOption(
        "claude-haiku-5-5", PROVIDER_ANTHROPIC, ANTHROPIC_HAIKU_55_MODEL,
        "Claude Haiku 5.5",
        "Anthropic Messages API — $0.10/$0.50 per 1M up to 100K-token prompts, $0.50/$2.50 above",
        default_reasoning_effort="medium",
        supported_reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
    ),
    # Claude Sonnet 5.5: same request surface as Haiku 5.5 — adaptive thinking
    # that cannot be disabled, ``output_config.effort`` low … max with default
    # high, no sampling parameters — at $2/$10 per 1M. Offered for OCR and HTR
    # (``DOCUMENT_MODELS``), which send it single-page PDFs through
    # ``common/claude_page_processor.py``, not through ``AnthropicClient``.
    # Verified live 2026-10-23: 168 pages of a scanned Arabic book.
    "claude-sonnet-5-5": ModelOption(
        "claude-sonnet-5-5", PROVIDER_ANTHROPIC, ANTHROPIC_SONNET_55_MODEL,
        "Claude Sonnet 5.5",
        "Anthropic Messages API — $2/$10 per 1M tokens",
        default_reasoning_effort="high",
        supported_reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
    ),
    # Claude Opus 5.5 and Fable 5.2: the request surface of Sonnet 5.5.
    "claude-opus-5-5": ModelOption(
        "claude-opus-5-5", PROVIDER_ANTHROPIC, ANTHROPIC_OPUS_55_MODEL,
        "Claude Opus 5.5", "Anthropic Messages API — Opus tier ($4/$20 per 1M)",
        default_reasoning_effort="medium",
        supported_reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
    ),
    "claude-fable-5-2": ModelOption(
        "claude-fable-5-2", PROVIDER_ANTHROPIC, ANTHROPIC_FABLE_52_MODEL,
        "Claude Fable 5.2", "Anthropic Messages API — most capable tier ($8/$40 per 1M)",
        default_reasoning_effort="high",
        supported_reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
    ),
    # The same weights as ``gemma-4``, reached through OpenRouter under
    # ``data_collection: deny``. The Gemini route serves Gemma on the free tier,
    # whose content Google states it uses to improve its products — so this is
    # the key for anything that sends archive text; ``gemma-4`` stays in the
    # registry but in no tier. Two thinking levels, MINIMAL and HIGH: a request
    # for "medium" rounds up (see CHANGELOG.md).
    "gemma-4-openrouter": ModelOption(
        "gemma-4-openrouter", PROVIDER_OPENROUTER, OPENROUTER_GEMMA_4_31B_MODEL,
        "Gemma 4 31B (OpenRouter)",
        "Gemma 4 31B dense — Apache-2.0, routed under data_collection: deny",
        default_reasoning_effort="high",
        supported_reasoning_efforts=("minimal", "high"),
    ),
    "qwen3.5-moe": ModelOption(
        "qwen3.5-moe", PROVIDER_OPENROUTER, OPENROUTER_QWEN_MOE_MODEL,
        "Qwen3.5 122B-A10B (OpenRouter)",
        "Qwen3.5 122B-A10B — Apache-2.0, MoE 10B active",
        default_temperature=0.7,
        default_reasoning_effort=None,
        supported_reasoning_efforts=("minimal", "low", "medium", "high", "xhigh"),
    ),
    "qwen3.5-moe-small": ModelOption(
        "qwen3.5-moe-small", PROVIDER_OPENROUTER, OPENROUTER_QWEN_SMALL_MOE_MODEL,
        "Qwen3.5 35B-A3B (OpenRouter)",
        "Qwen3.5 35B-A3B — Apache-2.0, MoE 3B active",
        default_temperature=0.7,
        default_reasoning_effort=None,
        supported_reasoning_efforts=("minimal", "low", "medium", "high", "xhigh"),
    ),
    "qwen3.5-dense": ModelOption(
        "qwen3.5-dense", PROVIDER_OPENROUTER, OPENROUTER_QWEN_DENSE_MODEL,
        "Qwen3.5 27B (OpenRouter)", "Qwen3.5 27B dense — Apache-2.0",
        default_temperature=0.7,
        default_reasoning_effort=None,
        supported_reasoning_efforts=("minimal", "low", "medium", "high", "xhigh"),
    ),
    # Qwen3.8 27B, twice: self-hosted and through OpenRouter. Same weights,
    # different route, and the route is half of what a provenance record
    # claims (as ``gemma-4`` / ``gemma-4-openrouter``). Temperature 1.0 is
    # Qwen's thinking-mode recipe (0.7 is the non-thinking one). The ladder is
    # low / medium / xhigh; the default is ``low``, not the vendor's ``xhigh``,
    # so an unconfigured bulk run on shared GPUs cannot reason as hard as it
    # can by accident. Why this model was piloted: CHANGELOG.md.
    "qwen3.8-27b-selfhosted": ModelOption(
        "qwen3.8-27b-selfhosted", PROVIDER_SELFHOSTED, SELFHOSTED_QWEN38_MODEL,
        "Qwen3.8 27B (self-hosted)",
        "Qwen3.8 27B dense — Apache-2.0, served from your own vLLM endpoint",
        default_temperature=1.0,
        default_reasoning_effort="low",
        supported_reasoning_efforts=("low", "medium", "xhigh"),
    ),
    # The hosted twin, for measuring one route against the other on the same
    # sample. In no tier on purpose: at $0.45/$3.20 per 1M it is roughly twice
    # the sentiment panel's output-cost band, which is what sent the whole
    # experiment to a GPU cluster in the first place. Reachable by its explicit
    # key and slug alias, so a pilot can ask for it and nothing else will.
    "qwen3.8-27b-openrouter": ModelOption(
        "qwen3.8-27b-openrouter", PROVIDER_OPENROUTER, OPENROUTER_QWEN38_DENSE_MODEL,
        "Qwen3.8 27B (OpenRouter)",
        "Qwen3.8 27B dense — Apache-2.0, routed under data_collection: deny",
        default_temperature=1.0,
        default_reasoning_effort="low",
        supported_reasoning_efforts=("low", "medium", "xhigh"),
    ),
    "deepseek-v4-flash-0731": ModelOption(
        "deepseek-v4-flash-0731", PROVIDER_OPENROUTER,
        OPENROUTER_DEEPSEEK_FLASH_0731_MODEL,
        "DeepSeek V4 Flash 0731 (OpenRouter)",
        "DeepSeek V4 Flash 0731 — official 284B/13B-active MoE, 1M context",
        default_temperature=1.0,
        default_reasoning_effort="low",
        supported_reasoning_efforts=("low", "high", "max"),
    ),
    # ARCHIVE ONLY — absent from every tier, so no pipeline offers it and no
    # `--model` accepts it. The entry survives so its OpenRouter slug still
    # resolves when it turns up in an old pilot payload or a git-archaeology
    # session; the sentiment annotations it wrote were deleted from Omeka on
    # 2026-08-07 and were never on the Hub. New runs take the 0731 release.
    "deepseek-v4-flash": ModelOption(
        "deepseek-v4-flash", PROVIDER_OPENROUTER, OPENROUTER_DEEPSEEK_FLASH_MODEL,
        "DeepSeek V4 Flash Preview (OpenRouter)",
        "DeepSeek V4 Flash April preview — archive only, superseded by 0731",
        default_temperature=1.0,
        default_reasoning_effort=None,
        supported_reasoning_efforts=("minimal", "low", "medium", "high", "xhigh"),
    ),
    "deepseek-v4-pro": ModelOption(
        "deepseek-v4-pro", PROVIDER_OPENROUTER, OPENROUTER_DEEPSEEK_PRO_MODEL,
        "DeepSeek V4 Pro (OpenRouter)",
        "DeepSeek V4 Pro — 1.6T/49B active MoE quality tier",
        default_temperature=1.0,
        default_reasoning_effort="high",
        supported_reasoning_efforts=("minimal", "low", "medium", "high", "xhigh"),
    ),
}


MODEL_ALIASES = {
    # A bare alias is what an operator types, and its output gets stamped, so it
    # points at the pinned Flash Google actually serves.
    "gemini": "gemini-3.8-flash",
    "flash": "gemini-3.8-flash",
    "gemini-3.7": "gemini-3.7-flash",
    "gemini-3.8": "gemini-3.8-flash",
    # Argon was dropped on 2026-12-05. Google answers it with Carbon from
    # 2026-12-15, so its names resolve there and a run says so truthfully.
    "gemini-4-argon": "gemini-4-carbon",
    "argon": "gemini-4-carbon",
    "gemini-argon": "gemini-4-carbon",
    "gemini-4": "gemini-4-carbon",
    "neon": "gemini-4-neon",
    "gemini-neon": "gemini-4-neon",
    "flash-lite": "gemini-flash-lite",
    "gemini-flash-lite-latest": "gemini-flash-lite",
    "gemini-flash-lite-3.1": "gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite-preview": "gemini-3.1-flash-lite",
    "openai": "gpt-6-luna",
    "gpt-5.6": "gpt-5.6-sol",
    "sol": "gpt-6.2-sol",
    "terra": "gpt-6.1-terra",
    "gpt-6.2": "gpt-6.2-sol",
    "gpt-6.1": "gpt-6.1-sol",
    "astra": "gpt-6.2-astra",
    "openai:gpt-6.2-sol": "gpt-6.2-sol",
    "openai:gpt-6.2-astra": "gpt-6.2-astra",
    "openai:gpt-6.1-sol": "gpt-6.1-sol",
    "openai:gpt-6.1-terra": "gpt-6.1-terra",
    "openai:gpt-6-astra": "gpt-6-astra",
    "luna": "gpt-6-luna",
    "openai:gpt-5.6": "gpt-5.6-sol",
    "openai:gpt-5.6-sol": "gpt-5.6-sol",
    "openai:gpt-5.6-terra": "gpt-5.6-terra",
    "openai:gpt-6-luna": "gpt-6-luna",
    "openai:gpt-6-sol": "gpt-6-sol",
    "openai:gpt-5.6-luna": "gpt-5.6-luna",
    "gpt-5-mini": "gpt-6-luna",
    "openai:gpt-5-mini": "gpt-6-luna",
    "openai-mini": "gpt-6-luna",
    "gpt-5-nano": "gpt-6-luna",
    "gpt-5.1-mini": "gpt-6-luna",
    "openai:gpt-5.1-mini": "gpt-6-luna",
    "gpt-5.1": "gpt-6-sol",
    "openai:gpt-5.1": "gpt-6-sol",
    "gpt-5": "gpt-6-sol",
    "openai:gpt-5": "gpt-6-sol",
    "openai-5": "gpt-6-sol",
    "openai-5.1": "gpt-6-sol",
    "gemini-flash-latest": "gemini-flash",
    "gemini-3.5-flash": "gemini-flash",
    "gemini-3-flash-preview": "gemini-flash",
    "gemini-3.7-flash-preview": "gemini-3.7-flash",
    "gemini-pro-latest": "gemini-pro",
    "hydrogen": "gemini-4-hydrogen",
    "carbon": "gemini-4-carbon",
    "gemini-3.1-pro-preview": "gemini-3.1-pro",
    "gemini-3-pro-preview": "gemini-pro",
    "gemma": "gemma-4",
    "gemma-4-31b": "gemma-4",
    "gemma-4-31b-it": "gemma-4",
    # The OpenRouter slug names the OpenRouter route; the bare ids above keep
    # resolving to the Gemini one they have always meant.
    "google/gemma-4-31b-it": "gemma-4-openrouter",
    "mistral": "mistral-large-4",
    "mistral-large-4-0": "mistral-large-4",
    "glm": "glm-5.3-mistral",
    "zai-glm-5-3": "glm-5.3-mistral",
    "glm-flash": "glm-5.3-flash-mistral",
    "zai-glm-5-3-flash": "glm-5.3-flash-mistral",
    "deepseek-v4-1-flash-1017": "deepseek-v4.1-flash-mistral",
    "deepseek-v4p1-flash-1017": "deepseek-v4.1-flash-mistral",
    "mistral-large-latest": "mistral-large",
    "mistral-large-2512": "mistral-large",
    "ministral": "ministral-14b",
    "ministral-3": "ministral-14b",
    "ministral-14b-2512": "ministral-14b",
    "mistral-small-latest": "mistral-small",
    "mistral-small-2603": "mistral-small",
    "mistral-small-4": "mistral-small",
    "qwen": "qwen3.5-moe",
    "qwen3.5": "qwen3.5-moe",
    "qwen3.5-122b-a10b": "qwen3.5-moe",
    "qwen/qwen3.5-122b-a10b": "qwen3.5-moe",
    "qwen3.5-35b-a3b": "qwen3.5-moe-small",
    "qwen/qwen3.5-35b-a3b": "qwen3.5-moe-small",
    "qwen3.5-27b": "qwen3.5-dense",
    "qwen/qwen3.5-27b": "qwen3.5-dense",
    # Qwen3.8 27B resolves by route, and the two names collide once lowercased:
    # the Hugging Face repo id ``Qwen/Qwen3.8-27B`` normalizes to exactly the
    # OpenRouter slug ``qwen/qwen3.8-27b``. The vendor-prefixed form therefore
    # means the hosted route, as it does for ``google/gemma-4-31b-it`` above,
    # and the bare names mean the endpoint you run yourself. Ask for the
    # self-hosted entry by a short name, never by pasting the HF id.
    "qwen3.8": "qwen3.8-27b-selfhosted",
    "qwen3.8-27b": "qwen3.8-27b-selfhosted",
    "qwen/qwen3.8-27b": "qwen3.8-27b-openrouter",
    "deepseek": "deepseek-v4-flash-0731",
    "deepseek-flash": "deepseek-v4-flash-0731",
    "deepseek-flash-0731": "deepseek-v4-flash-0731",
    "deepseek/deepseek-v4-flash-0731": "deepseek-v4-flash-0731",
    "deepseek/deepseek-v4-flash": "deepseek-v4-flash",
    "deepseek-pro": "deepseek-v4-pro",
    "deepseek/deepseek-v4-pro": "deepseek-v4-pro",
    "haiku": "claude-haiku-5-5",
    "claude-haiku": "claude-haiku-5-5",
    "claude-haiku-5.5": "claude-haiku-5-5",
    "haiku-5.5": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-5",
    "claude-sonnet": "claude-sonnet-5-5",
    "claude-sonnet-5.5": "claude-sonnet-5-5",
    "sonnet-5.5": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
    "claude-opus-5.5": "claude-opus-5-5",
    "fable": "claude-fable-5-2",
    "claude-fable-5.2": "claude-fable-5-2",
}


# Every tier offers the *pinned* ``gemini-3.8-flash`` rather than the rolling
# ``gemini-flash``. A tier is what a pipeline picks when it does not name a
# model, so it is also what gets stamped into an ``iwac:*Model`` annotation —
# and a rolling alias reports its own version as the string "Gemini Flash
# Latest", which cannot be cited. The rolling entry stays in MODEL_REGISTRY for
# the pipelines that want whatever Flash is current and stamp nothing.
#
# The tiers whose runs are stamped into Omeka (economy: summaries; extended:
# NER and reference indexing; document: OCR) offer only keys with an entry in
# ``iwac_config.AI_MODEL_ITEMS``, and Gemma only on its OpenRouter route: the
# Gemini route is a free tier whose content Google uses, so ``gemma-4`` is in
# no tier at all.
TEXT_ECONOMY_MODELS: List[str] = [
    DEFAULT_TEXT_MODEL_KEY, "gpt-6-luna", "gemini-3.8-flash",
]
TEXT_OPEN_MODELS: List[str] = [
    "qwen3.5-moe", "qwen3.5-moe-small", "qwen3.5-dense",
    "qwen3.8-27b-selfhosted",
    "deepseek-v4-flash-0731", "deepseek-v4-pro",
]
TEXT_EXTENDED_MODELS: List[str] = [
    DEFAULT_TEXT_MODEL_KEY, "gpt-6-luna", "gemini-3.8-flash", "gemma-4-openrouter",
    "mistral-small", "qwen3.5-moe", "claude-haiku-5-5",
]
# The one tier with room for models that have no authority item yet: OCR
# correction, its only user, writes no model annotation of its own.
TEXT_FULL_MODELS: List[str] = [
    DEFAULT_TEXT_MODEL_KEY, "gemini-3.8-flash",
    "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon",
    "gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.2-astra",
    "mistral-large-4", "ministral-14b", "mistral-small",
    "glm-5.3-mistral", "glm-5.3-flash-mistral", "deepseek-v4.1-flash-mistral",
    "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2",
    "qwen3.5-moe", "qwen3.5-dense", "deepseek-v4-pro",
]
# Every Gemini entry is pinned, because this is the tier OCR and HTR pick from
# and their step 03 stamps ``iwac:ocrModel``. Gemini 4 Carbon is the quality
# choice, Hydrogen the fast one and Neon between them; Pro is no longer offered anywhere, though
# ``gemini-3.1-pro`` stays registered for the annotations its runs left.
GEMINI_DOCUMENT_MODELS: List[str] = [
    "gemini-3.8-flash", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon",
]
# What OCR and HTR offer: the Gemini models plus Claude Sonnet 5.5, which reads
# the same single-page PDFs through ``common/claude_page_processor.py``. Step 03
# stamps whichever ran, so every key needs an authority item like the tiers above.
DOCUMENT_MODELS: List[str] = GEMINI_DOCUMENT_MODELS + ["claude-sonnet-5-5"]
LEGACY_CLI_MODEL_KEYS: List[str] = ["gpt-5-mini", "gpt-5.1", "gpt-5", "gpt-5-nano"]


def model_defaults(option: ModelOption) -> LLMConfig:
    """The generation controls a model runs with when a pipeline states none.

    One definition for the clients, which layer the transport deadline on top,
    and for :func:`common.run_context.model_context`, which records the
    configuration in a checkpoint. Two copies would let the record drift from
    what is sent.
    """
    return LLMConfig(
        temperature=option.default_temperature,
        reasoning_effort=option.default_reasoning_effort,
        text_verbosity=option.default_text_verbosity,
        store=option.default_store,
        thinking_level=option.default_thinking_level,
    )


def resolve_reasoning_effort(option: ModelOption, requested: Optional[str]) -> Optional[str]:
    """The reasoning effort a request for ``requested`` actually sends, or None.

    ``LLMConfig`` is shared across providers, so a pipeline tuned for one
    vendor's ladder reaches every other. What happens to an effort the model
    does not declare depends on the route:

    * **Mistral** accepts only the declared set — ``none``/``high`` on Small 4,
      where ``low`` and ``medium`` are hard 400s (verified 2026-07-29). A
      mid-or-higher request rounds up to ``high`` so the model still reasons;
      anything lower becomes the lowest declared level, ``none`` where the
      model has it. A model declaring no ladder is sent none.
    * **OpenRouter and self-hosted** endpoints fall back to the model's own
      default: with ``require_parameters`` on, forwarding an undeclared effort
      can leave the request with no eligible backend.
    * **Anthropic, and OpenAI models that declare a ladder**: ``none`` and
      ``minimal`` become the lowest declared level (the ladder is listed weakest
      first), so a request for as little as possible still gets as little as the
      model offers. Any other undeclared value falls back to the model's default.
    * **Other OpenAI models and Gemini** are returned unchanged. The first take
      the effort as asked; Gemini never receives one (its depth is
      ``thinking_level``).
    """
    supported = option.supported_reasoning_efforts
    if option.provider == PROVIDER_ANTHROPIC or (option.provider == PROVIDER_OPENAI and supported):
        if requested and requested in supported:
            return requested
        if requested in ("none", "minimal") and supported:
            return supported[0]
        return option.default_reasoning_effort
    if option.provider == PROVIDER_MISTRAL:
        if not requested or not supported:
            return None
        if requested in supported:
            return requested
        if requested in ("medium", "xhigh", "max") and "high" in supported:
            return "high"
        return supported[0]
    if option.provider in (PROVIDER_OPENROUTER, PROVIDER_SELFHOSTED):
        if requested and requested in supported:
            return requested
        return option.default_reasoning_effort
    return requested


def supported_thinking_levels_for_model(model_id: str) -> tuple:
    """Levels ``model_id`` accepts, or ``()`` when unconstrained/unknown.

    Keyed on the provider's model id rather than the registry key, because the
    multimodal pipelines never hold a ``ModelOption`` — they pass raw ids such
    as ``gemini-pro-latest`` straight to the SDK. An id absent from the registry
    is reported unconstrained: guessing a restriction would silently downgrade a
    model nobody here has probed.
    """
    for option in MODEL_REGISTRY.values():
        if option.model == model_id and option.supported_thinking_levels:
            return option.supported_thinking_levels
    return ()


def disables_cache_writes(model_id: str) -> bool:
    """Whether ``model_id`` (registry key or API id) opts out of automatic cache writes.

    Gemini 4 bills automatic prompt-cache writes at 1.25× from 2027-01-12 and
    has no per-block prefix breakpoint, so single-turn requests with unique
    pages, documents or recordings opt out via ``cacheControl.mode = "OFF"``.
    """
    for key, option in MODEL_REGISTRY.items():
        if model_id in (key, option.model) and option.disable_cache_writes:
            return True
    return False


def clamp_thinking_level(model_id: str, level: Optional[str]) -> Optional[str]:
    """Snap ``level`` to the nearest level ``model_id`` actually accepts.

    Pipelines ask for a level meaning "roughly this much deliberation", and the
    models disagree about which rungs exist: Gemini 3.7 Flash and every Pro drop
    MINIMAL, Gemma 4 offers only MINIMAL and HIGH. Rejecting the request would
    turn a vendor's ladder change into a dead pipeline — Gemini 3.7 Flash landing
    on ``gemini-flash-latest`` broke OCR, HTR, audio, video and every text tier
    at once, because all of them asked for a MINIMAL that had ceased to exist.

    Ties round *up*: a level the model cannot serve becomes more deliberation,
    never a silent drop to none. Returns lowercase; callers case it as their SDK
    wants.
    """
    if level is None:
        return None
    requested = str(level).strip().lower()
    supported = supported_thinking_levels_for_model(model_id)
    if not supported or requested in supported:
        return requested
    if requested not in THINKING_LEVELS:
        return requested  # unknown name — let the provider report it
    target = THINKING_LEVELS.index(requested)
    return min(
        supported,
        key=lambda name: (abs(THINKING_LEVELS.index(name) - target),
                          -THINKING_LEVELS.index(name)),
    )


def normalize_model_key(model_key: Optional[str]) -> Optional[str]:
    if not model_key:
        return None
    key = model_key.strip().lower()
    return MODEL_ALIASES.get(key, key)


def check_served_model(requested: str, served: Optional[str]) -> None:
    """Refuse a response that a different model wrote than the pinned one asked for.

    Google retired ``gemini-3.7-flash`` by answering it with Gemini 3.8 Flash,
    with no error and only ``model_version`` to tell — while every write step
    went on stamping "Gemini 3.7 Flash". A rolling ``-latest`` alias is exempt
    (it names no version to begin with), as is a response that reports none.
    A numeric revision suffix (``…-001``) is the same model; ``…-lite`` is not.

    Raises:
        ServedModelMismatchError: which every pipeline treats as "stop the run".
    """
    if not served or requested.endswith("-latest"):
        return
    if served == requested or re.fullmatch(re.escape(requested) + r"-\d+", served):
        return
    raise ServedModelMismatchError(
        f"Requested {requested!r} but the provider answered with {served!r}. "
        f"Its output would be stamped with the wrong model: switch to the served model's key."
    )


def get_model_option(
    model_key: Optional[str], allowed_keys: Optional[List[str]] = None
) -> ModelOption:
    normalized = normalize_model_key(model_key)
    normalized_allowed = (
        [normalize_model_key(key) for key in allowed_keys] if allowed_keys else None
    )
    if normalized and normalized in MODEL_REGISTRY:
        if normalized_allowed and normalized not in normalized_allowed:
            raise ValueError(
                f"Model '{model_key}' not allowed. Choose from: {', '.join(allowed_keys)}"
            )
        return MODEL_REGISTRY[normalized]
    if normalized:
        raise ValueError(f"Unsupported model key: {model_key}")
    return prompt_for_model_choice(allowed_keys=normalized_allowed)


def prompt_for_model_choice(allowed_keys: Optional[List[str]] = None) -> ModelOption:
    options = (
        [MODEL_REGISTRY[key] for key in allowed_keys if key in MODEL_REGISTRY]
        if allowed_keys else list(MODEL_REGISTRY.values())
    )
    print("Select AI model:")
    for index, option in enumerate(options, start=1):
        print(f"  {index}) {option.label} - {option.description}")
    while True:
        choice = input("Enter choice number: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return options[int(choice) - 1]
        print("Invalid choice. Please select a valid option.")


def summary_from_option(option: ModelOption) -> str:
    return f"{option.label} ({option.model})"
