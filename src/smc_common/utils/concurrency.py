"""Object-level concurrency for the per-object SMC loop.

Why PROCESSES and not threads
-----------------------------
The sampler draws every proposal from the GLOBAL torch RNG
(``torch.randn`` / ``torch.randn_like`` / ``torch.rand`` in core/sampler.py,
no private ``generator=``), and main.py re-seeds that global generator per
object. Threads would interleave draws between objects: every chain would stay
a valid MCMC sample but the results would stop being reproducible and would no
longer match the serial bitwise baselines. A process pool gives each worker its
own CUDA context AND its own global RNG, so the seeding calls are byte-for-byte
what they are today and the sampling stream is unchanged.

Invariants:
  * Seeds are derived from the object INDEX (base_seed + i), never from
    completion order, so an interrupted-and-resumed run reproduces the serial
    digests.
  * Workers never touch the output directory. The parent is the single writer
    of results.jsonl / checkpoint.json and commits in object-index order, so
    the output files stay byte-comparable between runs.
  * K=1 means "no pool at all" - the serial code path, unchanged.
"""

from __future__ import annotations

import concurrent.futures as _futures
import multiprocessing
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

__all__ = [
    "DNN_BYTES_PER_PARTICLE",
    "INTERP_BYTES_PER_OBS_POINT",
    "WORKER_OVERHEAD_BYTES",
    "OrderedCommitter",
    "enable_strict_determinism",
    "estimate_object_bytes",
    "resolve_concurrency",
    "run_concurrent",
]


def enable_strict_determinism() -> None:
    """Pin kernel selection so concurrent workers stay bit-reproducible.

    Without this, multiple processes sharing one CUDA context (NVIDIA MPS)
    can get different cuBLAS/cuDNN kernel splits, whose reduction order
    differs -> last-bit differences that the temperature bisection then
    amplifies into a different chain. K=4 under MPS is not reproducible
    without this; with it, K=1/K=4/K=6 agree bit for bit.

    Call BEFORE any CUDA work, in EVERY process - the parent AND each spawned
    worker (spawn does not inherit torch flags). `CUBLAS_WORKSPACE_CONFIG` is
    set through os.environ because cuBLAS reads it when the handle is
    created, i.e. before the first GEMM.
    """
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

# --- Empirical memory model ------------------------------------------------
# Peak tensor bytes are approximated as linear in n_particles and in the
# observation count (48 B per particle x observation point). The constants are
# empirical estimates and auto_scale_by_memory can be turned off.
DNN_BYTES_PER_PARTICLE = 1_300
INTERP_BYTES_PER_OBS_POINT = 48
# Fixed per-worker cost: an extra CUDA context plus allocator slack.
WORKER_OVERHEAD_BYTES = 800 * 1024 ** 2


def estimate_object_bytes(n_particles: int, n_obs_points: int) -> int:
    """Peak tensor bytes for ONE object's sampler (empirical, linear model)."""
    return int(
        n_particles
        * (DNN_BYTES_PER_PARTICLE + INTERP_BYTES_PER_OBS_POINT * int(n_obs_points))
    )


def resolve_concurrency(
    max_objects: int,
    n_particles: int,
    n_obs_points: int,
    memory_fraction: float,
    auto_scale: bool,
    free_bytes: Optional[int] = None,
    max_cpus: Optional[int] = None,
) -> int:
    """Resolve K = number of objects sampled concurrently (>= 1).

    K=1 disables concurrency entirely. With auto_scale, K is additionally
    capped by the measured memory budget and by the CPU count, because each
    worker also does CPU-side numpy work (the temperature bisection).
    """
    k = max(1, int(max_objects))
    if not auto_scale:
        return k

    if free_bytes is None:
        try:
            import torch

            free_bytes = (
                torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
            )
        except Exception:  # pragma: no cover - defensive
            free_bytes = 0

    budget = max(0.0, float(free_bytes) * float(memory_fraction)) - WORKER_OVERHEAD_BYTES
    per_object = estimate_object_bytes(n_particles, n_obs_points)
    if per_object > 0:
        k = min(k, int(budget // per_object))
    k = min(k, max_cpus or (multiprocessing.cpu_count() or 1))
    return max(1, k)


class OrderedCommitter:
    """Reorder concurrent completions into object-INDEX order.

    Deterministic output files regardless of which worker finished first. At
    most (K-1) payloads are buffered, because an object can only be emitted
    after every lower index has been.
    """

    __slots__ = ("_pending", "_next")

    def __init__(self, start_index: int = 0) -> None:
        self._pending: Dict[int, Any] = {}
        self._next = start_index

    def push(self, index: int, item: Any) -> None:
        if index < self._next:
            raise ValueError(f"index {index} already committed (next={self._next})")
        self._pending[index] = item

    def drain(self) -> Iterator[Tuple[int, Any]]:
        """Yield every consecutive item that is now ready, advancing the cursor."""
        while self._next in self._pending:
            item = self._pending.pop(self._next)
            self._next += 1
            yield self._next - 1, item

    @property
    def next_index(self) -> int:
        return self._next

    @property
    def buffered(self) -> int:
        return len(self._pending)


def run_concurrent(
    submit_fn: Callable[[int], Any],
    worker_fn: Callable[[Any], Any],
    n_tasks: int,
    max_workers: int,
    should_stop: Optional[Callable[[], bool]] = None,
    window_factor: int = 2,
    mp_context: str = "spawn",
    initializer=None,
    initargs: Tuple[Any, ...] = (),
    start_index: int = 0,
) -> Iterator[Tuple[int, Any]]:
    """Drive `worker_fn` over ``n_tasks`` with bounded in-flight work.

    ``submit_fn(index)`` receives indices ``start_index .. start_index +
    n_tasks - 1`` and returns a picklable task argument. Results are yielded
    ``(index, result)`` in COMPLETION order; the caller reorders with
    OrderedCommitter to keep output files deterministic.

    ``should_stop`` (checked before every submission and after every yield)
    lets SIGINT stop dispatching NEW objects while letting in-flight ones
    finish - the same "save what you have" contract the serial loop has.

    Uses the "spawn" start method on purpose: forking a process that has
    already initialised CUDA is undefined behaviour.
    """
    context = multiprocessing.get_context(mp_context)
    window = max(1, int(max_workers) * int(window_factor))
    executor = _futures.ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=context,
        initializer=initializer,
        initargs=initargs,
    )
    inflight: Dict[_futures.Future, int] = {}
    next_index = int(start_index)
    stop_index = next_index + int(n_tasks)
    try:
        while next_index < stop_index or inflight:
            if should_stop is not None and should_stop():
                # Stop dispatching; drop work that has not started.
                for fut in list(inflight):
                    fut.cancel()
                next_index = stop_index
                break
            while next_index < stop_index and len(inflight) < window:
                inflight[executor.submit(worker_fn, submit_fn(next_index))] = next_index
                next_index += 1
            if not inflight:
                continue
            ready, _ = _futures.wait(
                list(inflight), return_when=_futures.FIRST_COMPLETED
            )
            for fut in ready:
                index = inflight.pop(fut)
                yield index, fut.result()
            if should_stop is not None and should_stop():
                break
    finally:
        # cancel_futures stops queued-but-unstarted tasks; wait=True lets
        # in-flight objects finish so their results are not lost.
        executor.shutdown(wait=True, cancel_futures=True)


def task_index(task: Any) -> int:
    """Tasks are ``(index, payload)`` tuples."""
    if isinstance(task, tuple) and task and isinstance(task[0], int):
        return task[0]
    raise TypeError(
        "run_concurrent expects tasks of the form (index, payload); "
        f"got {type(task).__name__}"
    )


@dataclass
class ConcurrencyReport:
    """Summary of one concurrent run (printed once by the parent)."""
    requested_k: int
    resolved_k: int
    n_objects: int
    n_failures: int = 0