"""Exit status for batch jobs: an incomplete operation is not success."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Tuple, TypeVar

from common.rate_limiter import QuotaExhaustedError

J = TypeVar("J")


def batch_exit_code(counts: Mapping[str, int], *, stopped: bool = False) -> int:
    """Missing or empty requested artifacts need attention, like failed writes."""
    return int(stopped or any(counts.get(key, 0) for key in (
        "failed", "errors", "not_found", "empty", "incomplete", "cancelled",
    )))


def pool_until_quota(
    fn: Callable[[J], Any], jobs: Iterable[J], *, workers: int, stop_on_error: bool = False,
) -> Iterator[Tuple[J, Any, Optional[BaseException]]]:
    """Run ``fn`` over ``jobs`` on a thread pool, yielding ``(job, result, error)``.

    An ordinary exception is yielded as that job's ``error`` for the caller to
    count. A ``QuotaExhaustedError`` — a dead quota, or the
    ``ServedModelMismatchError`` of a rerouted model — is not one item's
    failure: the jobs not yet started are cancelled, those already running
    finish and are yielded so what they saved is counted, and the error is
    then raised. Ctrl-C, or an exception in the caller's loop, cancels the
    queue too: closing the pool waits for every job still in it, and each one
    is a paid request.

    With ``stop_on_error`` every exception is treated that way — for a job
    whose ``fn`` records ordinary failures itself, so anything that escapes it
    is a bug or a dead backend and must not consume the rest of the queue.
    """
    stop: Optional[BaseException] = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        try:
            for job in jobs:
                futures[pool.submit(fn, job)] = job
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                error = future.exception()
                if isinstance(error, QuotaExhaustedError) or (stop_on_error and error is not None):
                    if stop is None:
                        stop = error
                        for pending in futures:
                            pending.cancel()
                    continue
                yield futures[future], (None if error else future.result()), error
        finally:
            for pending in futures:
                pending.cancel()  # no effect on a job that has started
    if stop is not None:
        raise stop
