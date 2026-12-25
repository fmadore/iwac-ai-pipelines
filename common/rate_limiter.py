"""
Shared rate-limiting and quota-exhaustion utilities, for every provider.

Usage:
    from common.rate_limiter import RateLimiter, QuotaExhaustedError, is_quota_exhausted

    limiter = RateLimiter(requests_per_minute=5)
    limiter.wait()  # call before each API request

    try:
        response = client.models.generate_content(...)
    except APIError as e:
        if is_quota_exhausted(e):
            raise QuotaExhaustedError(str(e))
"""

import logging
import re
import threading
import time
from typing import Optional


#: Google states a wait on a throttle: "Please retry in 23.339472825s". A daily
#: or billing quota does not clear in seconds, so a stated delay this short is
#: positive evidence of the transient case — and it is the *only* evidence the
#: message carries, because the prose is identical either way.
_RETRY_DELAY_RE = re.compile(r"please retry in ([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)

#: What a refusal says when it is about money and its HTTP status is not. Both
#: end every later request the same way until someone tops the account up.
#: 400: Anthropic, on an empty balance or a spending limit the account set.
#: 403: OpenRouter, once the credit limit of the key or workspace is used up.
_MONEY_REFUSALS = {
    400: ("credit balance", "api usage limits"),
    403: ("limit exceeded",),
}

#: Above this, a stated delay is not a throttle to sleep through: a quota that
#: needs an hour is one the run should stop and report rather than sit on.
TRANSIENT_RETRY_DELAY_CEILING_SECONDS = 300.0


def retry_delay_seconds(error: Exception) -> Optional[float]:
    """The wait an API error asked for, in seconds, or ``None`` if it named none.

    Callers should prefer this over their own backoff when it is present: a
    server that says how long it needs knows better than an exponential guess,
    and guessing short turns one throttle into three.
    """
    message = str(getattr(error, "message", "") or "") or str(error)
    match = _RETRY_DELAY_RE.search(message)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


class QuotaExhaustedError(Exception):
    """Raised when the daily or billing API quota is exhausted.

    Signals the pipeline to stop processing immediately — retrying is
    pointless until the quota resets.
    """


class ServedModelMismatchError(QuotaExhaustedError):
    """The provider answered with another model than the pinned one requested.

    Every write step stamps the model a run *asked for*, so a silent reroute
    makes every annotation of that run false. Subclassing QuotaExhaustedError
    is deliberate: every pipeline already stops on it and keeps what it saved,
    which is the right response here too. Raised by
    :func:`common.llm_registry.check_served_model`.
    """


def is_quota_exhausted(error: Exception) -> bool:
    """Detect whether an API error indicates quota exhaustion (not a transient rate limit).

    Returns ``True`` when either:

    - The error is already a :class:`QuotaExhaustedError`.
    - The account is out of money: HTTP status **402 Payment Required**, or a
      400 or 403 worded as one of :data:`_MONEY_REFUSALS`. Never transient,
      never worth a retry.
    - The status is 429 **and** the message indicates a *quota* limit
      (daily, billing) rather than a transient per-minute rate limit.

    OpenAI says which of the two a 429 is in ``error.code``, and that decides:
    its throttle message can end with a link to the account's *billing* page.

    Quota-exhaustion signatures (from Gemini error logs):
    - message contains "exceeded your current quota"
    - message contains "requests_per_model_per_day"

    Those signatures are necessary but not sufficient, because Google words a
    per-minute throttle in exactly the same prose. A stated retry delay is
    checked first and wins: see ``retry_delay_seconds``.

    Note: the ``status`` field alone is deliberately NOT used — Gemini returns
    ``RESOURCE_EXHAUSTED`` for *every* 429, including transient per-minute
    rate limits that should be retried, not treated as daily exhaustion.

    The 402 arm was added 2026-08-01 after an OpenRouter balance ran dry
    partway through a 12,305-article sentiment run. Every remaining call
    returned ``402 Insufficient credits``; because nothing recognised it as
    terminal, each was retried three times with backoff and the run continued
    for hours, producing 823 identical failures and no work. A 402 must stop
    the run on the first occurrence.
    """
    if isinstance(error, QuotaExhaustedError):
        return True
    # Providers disagree on where the status lives: google-genai uses ``code``,
    # the OpenAI SDK (and therefore OpenRouter) uses ``status_code``.
    code = getattr(error, "code", None)
    status = getattr(error, "status_code", None)
    message = str(getattr(error, "message", "") or str(error)).lower()
    if 402 in (code, status) or code == "insufficient_quota":
        return True
    for refusal, wordings in _MONEY_REFUSALS.items():
        if refusal in (code, status) and any(wording in message for wording in wordings):
            return True
    if code != 429 and status != 429:
        return False
    if code == "rate_limit_exceeded":
        return "per day" in message

    # A stated short delay settles it before the prose gets a vote. Google
    # words a per-minute throttle exactly like an exhausted quota — "You
    # exceeded your current quota, please check your plan and billing details"
    # — so the indicators below match a throttle too, and did: a 10,000
    # input-tokens-per-minute cap on gemini-3.5-transcribe stopped an
    # 82-minute transcription dead at its second segment, twice, reported as
    # "API quota exhausted" when the server had asked for 23 seconds.
    delay = retry_delay_seconds(error)
    if delay is not None and delay <= TRANSIENT_RETRY_DELAY_CEILING_SECONDS:
        return False

    quota_indicators = [
        "exceeded your current quota",
        "requests_per_model_per_day",
        "per_day",
        "billing",
        "insufficient credits",   # OpenRouter, when it answers 429 rather than 402
    ]

    return any(indicator in message for indicator in quota_indicators)


def is_mistral_quota_exhausted(error: Exception) -> bool:
    """Detect quota exhaustion for Mistral SDK errors.

    Mistral exceptions carry ``status_code`` rather than ``code``, and their
    transient rate-limit messages contain generic wording like
    "rate limit exceeded" — so on a 429 only unambiguous quota/billing
    indicators are treated as exhaustion. A 402 always is.
    """
    if isinstance(error, QuotaExhaustedError):
        return True
    status_code = getattr(error, "status_code", None) or getattr(error, "code", None)
    if status_code == 402:
        return True
    if status_code != 429:
        return False

    message = str(error).lower()
    quota_indicators = [
        "exceeded your current quota",
        "quota exceeded",
        "per_day",
        "billing",
        "insufficient credits",
    ]
    return any(indicator in message for indicator in quota_indicators)


class RateLimiter:
    """Proactive request throttler.

    When *requests_per_minute* is set, :meth:`wait` sleeps as needed so
    that successive API calls are spaced at least ``60 / rpm`` seconds
    apart.  When *requests_per_minute* is ``None`` (the default), no
    throttling is applied — suitable for paid tiers with generous limits.

    Args:
        requests_per_minute: Maximum requests per minute, or ``None`` to
            disable throttling.
        logger: Optional logger; falls back to the module logger.
    """

    def __init__(
        self,
        requests_per_minute: Optional[int] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.rpm = requests_per_minute
        self.min_interval = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self._last_request_time: float = 0.0
        self._lock = threading.Lock()
        self._logger = logger or logging.getLogger(__name__)

    def wait(self) -> None:
        """Block until enough time has elapsed since the previous request.

        Thread-safe: concurrent callers are serialized so batched/async
        pipelines still respect the configured RPM.
        """
        if self.min_interval <= 0:
            return

        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time
            if elapsed < self.min_interval:
                sleep_time = self.min_interval - elapsed
                self._logger.info("Rate limiter: sleeping %.1fs (RPM=%d)", sleep_time, self.rpm)
                time.sleep(sleep_time)

            self._last_request_time = time.monotonic()
