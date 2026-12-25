"""Checkpoint/resume state for the per-object SMC loop.

Why this module exists
----------------------
The sampler's per-object output is a pure function of (object index, config, code
version), and every record is flushed to disk before the next object starts. That
makes ``results.jsonl`` a complete and self-sufficient statement of what has been
done: a complete line for an object IS the proof that the object finished.

Earlier resume logic did not use that fact. It read ``checkpoint.json`` as a
second source of truth (so a checkpoint written before the record was flushed
could hide an object forever), and it resumed from *the first missing index* and
ran to the end (so a single skipped object re-ran and duplicated the whole tail).
Two silent failure modes came out of that: lost objects, and duplicated rows.

The rules implemented here, and the reasons:

  P1  a complete record in results.jsonl  <=>  the object is done
  P2  pending = all ids - written - terminally failed
  P3  no object is ever written twice, so resume correctness does NOT depend on
      bitwise determinism (determinism only affects "two full runs agree")
  P4  write, fsync, then account; never the other way round
  P5  line order is not a contract - object_id is

Nothing in this file imports torch: it is pure I/O and arithmetic, so the resume
behaviour can be unit-tested without a GPU.

Terminal vs retryable failures
------------------------------
``constraint`` and ``nonfinite`` are decided by the data and the seeded sampler:
retrying them reproduces the same outcome, so one attempt is terminal.
``error`` and ``timeout`` may be transient (a driver hiccup, a slow object), so
they are retried a bounded number of times and then parked. Without a bound, a
single permanently failing object would keep the pending set non-empty forever
and the run could never converge.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

__all__ = [
    "DEFAULT_MAX_ATTEMPTS",
    "CorruptResults",
    "ScanReport",
    "ResumePlan",
    "VerifyReport",
    "scan_results",
    "plan_resume",
    "object_ids",
    "ids_digest",
    "obs_digest",
    "build_manifest",
    "compare_manifest",
    "load_checkpoint",
    "save_checkpoint",
    "acquire_lock",
    "estimate_seconds",
    "verify",
    "repair",
]

#: How many attempts each failure kind gets before it is parked as terminal.
DEFAULT_MAX_ATTEMPTS: Dict[str, int] = {
    "constraint": 1,
    "nonfinite": 1,
    "timeout": 1,
    "error": 3,
    "worker_error": 3,
}


class CorruptResults(RuntimeError):
    """A record in the middle of results.jsonl is unparseable.

    A truncated *last* line is normal after SIGKILL or power loss and is repaired
    silently. Anything else means data the run cannot account for, so it stops
    instead of guessing which record to drop.
    """

    def __init__(self, line_no: int, preview: str):
        super().__init__(f"corrupt results record at line {line_no}: {preview!r}")
        self.line_no = line_no
        self.preview = preview


@dataclass
class ScanReport:
    ids: Set[str] = field(default_factory=set)
    n_lines: int = 0
    duplicates: Dict[str, int] = field(default_factory=dict)
    truncated_bytes: int = 0
    repaired_path: Optional[str] = None

    @property
    def n_unique(self) -> int:
        return len(self.ids)


@dataclass
class ResumePlan:
    indices: List[int]
    n_expected: int
    n_done: int
    n_terminal: int
    n_pending: int
    orphans: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class VerifyReport:
    n_expected: int
    n_records: int
    n_unique: int
    duplicates: int
    n_terminal: int
    missing: List[str]
    orphans: List[str]
    ok: bool
    problems: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Observation helpers - the two schemas main.py accepts
# ---------------------------------------------------------------------------
def _obs_field(obs: Any, pos: int, *names: str) -> Any:
    if isinstance(obs, (tuple, list)):
        return obs[pos] if len(obs) > pos else None
    if isinstance(obs, dict):
        for n in names:
            if obs.get(n) is not None:
                return obs[n]
    return None


def object_ids(observations: Sequence[Any]) -> List[str]:
    """The ordered object ids - index here is the sampler's seed index."""
    out = []
    for i, obs in enumerate(observations):
        oid = obs[0] if isinstance(obs, (tuple, list)) and obs else (
            obs.get("object_id") if isinstance(obs, dict) else None)
        # Only a scalar id counts as an id. A dict or an array in position 0 means
        # the schema is not what we think it is, and inventing a name from repr()
        # would silently key the results file on garbage.
        if isinstance(oid, (str, int)) and str(oid) != "":
            out.append(str(oid))
        else:
            out.append(f"obj_{i}")
    return out


def ids_digest(all_ids: Sequence[str]) -> str:
    h = hashlib.sha256()
    for oid in all_ids:
        h.update(oid.encode())
        h.update(b"\n")
    return h.hexdigest()


def obs_digest(observations: Sequence[Any]) -> str:
    """Digest of the *contents* the sampler actually consumes.

    Hashing the 7 GB pickle would cost 10-20 s per start; hashing per-object
    summaries costs well under a second and still catches the case that matters:
    the same Gaia id with a regenerated or refiltered light curve, which changes
    every posterior while leaving the id list identical.
    """
    h = hashlib.sha256()
    for i, obs in enumerate(observations):
        oid = obs[0] if isinstance(obs, (tuple, list)) and obs else obs.get("object_id", f"obj_{i}")
        phases = _obs_field(obs, 2, "phases")
        mags = _obs_field(obs, 3, "mags", "magnitude")
        errs = _obs_field(obs, 4, "errors", "uncertainty")
        n = 0 if phases is None else len(phases)
        sm = 0.0 if mags is None else float(sum(float(x) for x in mags))
        se = 0.0 if errs is None else float(sum(float(x) for x in errs))
        h.update(f"{oid}|{n}|{sm:.6f}|{se:.6f}\n".encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# results.jsonl
# ---------------------------------------------------------------------------
def scan_results(path: str | os.PathLike) -> ScanReport:
    """Read results.jsonl, repairing a truncated tail and refusing a bad middle.

    Rules, in priority order:
      1. incomplete LAST line  -> truncate it, report the byte count
      2. unparseable MIDDLE line -> raise CorruptResults (never drop data silently)
      3. duplicate ids -> count them; the caller decides (normally none)
    """
    rep = ScanReport()
    p = str(path)
    if not os.path.exists(p):
        return rep

    counts: Dict[str, int] = {}
    good_bytes = 0
    line_no = 0
    with open(p, "rb") as fh:
        while True:
            line = fh.readline()
            if not line:
                break
            line_no += 1
            if not line.endswith(b"\n"):
                # partial tail: everything after good_bytes is garbage
                rep.truncated_bytes = os.path.getsize(p) - good_bytes
                break
            try:
                rec = json.loads(line)
                oid = str(rec["object_id"])
            except Exception:
                preview = line[:120].decode("utf-8", "replace")
                if rep.truncated_bytes:  # already known to be a tail problem
                    break
                raise CorruptResults(line_no, preview)
            counts[oid] = counts.get(oid, 0) + 1
            rep.n_lines += 1
            good_bytes += len(line)

    if rep.truncated_bytes:
        os.truncate(p, good_bytes)
        rep.repaired_path = p

    rep.ids = set(counts)
    rep.duplicates = {k: v for k, v in counts.items() if v > 1}
    return rep


def plan_resume(all_ids: Sequence[str],
                scan: ScanReport,
                terminal_failed: Iterable[str]) -> ResumePlan:
    """Indices still to compute: not written, not terminally failed."""
    done = scan.ids
    terminal = set(terminal_failed)
    indices = [i for i, oid in enumerate(all_ids) if oid not in done and oid not in terminal]
    known = set(all_ids)
    orphans = sorted(done - known)
    warnings: List[str] = []
    if scan.truncated_bytes:
        warnings.append(
            f"truncated {scan.truncated_bytes} trailing byte(s) from results.jsonl "
            f"(incomplete last record); the object will be recomputed")
    if scan.duplicates:
        warnings.append(
            f"{len(scan.duplicates)} object(s) appear more than once in results.jsonl; "
            f"run --repair to drop the extra rows (identical by construction)")
    if orphans:
        warnings.append(
            f"{len(orphans)} record(s) do not belong to the current observation list "
            f"(kept, not counted)")
    return ResumePlan(
        indices=indices,
        n_expected=len(all_ids),
        n_done=len(done & known),
        n_terminal=len(terminal & known),
        n_pending=len(indices),
        orphans=orphans,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# checkpoint.json - failure ledger only
# ---------------------------------------------------------------------------
def load_checkpoint(path: str | os.PathLike) -> Tuple[Dict[str, str], Dict[str, int]]:
    """Return (failed_ids -> reason, attempts -> count). Tolerates garbage."""
    p = str(path)
    if not os.path.exists(p):
        return {}, {}
    try:
        with open(p) as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return {}, {}
    failed = {str(k): str(v) for k, v in (data.get("failed_ids") or {}).items()}
    attempts = {str(k): int(v) for k, v in (data.get("attempts") or {}).items()}
    return failed, attempts


def save_checkpoint(path: str | os.PathLike,
                    failed: Dict[str, str],
                    attempts: Dict[str, int],
                    extra: Optional[Dict[str, Any]] = None) -> None:
    p = str(path)
    tmp = p + ".tmp"
    payload = {
        "failed_ids": failed,
        "attempts": attempts,
        "count": len(failed),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if extra:
        payload.update(extra)
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


# ---------------------------------------------------------------------------
# Run identity
# ---------------------------------------------------------------------------
def _sha256_file(path: Optional[str], limit: Optional[int] = None) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        remaining = limit
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            if remaining is not None:
                chunk = chunk[:remaining]
                remaining -= len(chunk)
            h.update(chunk)
            if remaining is not None and remaining <= 0:
                break
    return h.hexdigest()


def config_digest(config: Any) -> str:
    """Semantic hash of the config: everything that changes the numbers.

    Hashing the YAML *file* was wrong for a resume key: the file also carries
    ``output.dir``, so moving a half-finished run to another directory (or
    restoring it from a backup) looked like a different configuration. What
    matters is the sampler, the parameter space, the model and the observation
    source - not where the results are written.
    """
    try:
        d = config.to_dict()
    except Exception:
        return ""
    out = dict(d)
    ocfg = dict(out.get("output") or {})
    ocfg.pop("dir", None)            # where results live is not run identity
    ocfg.pop("plot_enabled", None)   # affects figures only, not the numbers
    out["output"] = ocfg
    blob = json.dumps(out, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def build_manifest(config: Any,
                   all_ids: Sequence[str],
                   observations: Sequence[Any],
                   model_path: Optional[str],
                   config_path: Optional[str],
                   execution: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The identity of a run: everything that must not change across resumes."""
    import platform

    versions = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "torch", "phoebe"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = None

    sampler = getattr(config, "sampler", None)
    semantics = {}
    if sampler is not None:
        for key in ("n_particles", "mh_steps_per_temp", "replicates"):
            semantics[key] = getattr(sampler, key, None)
        temp = getattr(sampler, "temperature", None)
        if temp is not None:
            semantics["target_ess_ratio"] = getattr(temp, "target_ess_ratio", None)
        mh = getattr(sampler, "mh", None)
        if mh is not None:
            semantics["circular_covariance"] = getattr(mh, "circular_covariance", None)
            semantics["mh_policy"] = getattr(mh, "policy", None)
        semantics["amp"] = getattr(sampler, "enable_amp", None)
        semantics["strict_determinism"] = getattr(sampler, "strict_determinism", None)

    suite_path = None
    obs_cfg = getattr(config, "observations", None)
    if obs_cfg is not None:
        suite_path = getattr(obs_cfg, "path", None)
    suite_stat = {}
    if suite_path and os.path.exists(suite_path):
        st = os.stat(suite_path)
        suite_stat = {"path": suite_path, "size": st.st_size, "mtime": int(st.st_mtime)}

    git_sha, git_dirty = _git_state()

    return {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_expected": len(all_ids),
        "ids_sha256": ids_digest(all_ids),
        "obs_sha256": obs_digest(observations),
        "suite": suite_stat,
        "config_sha256": config_digest(config),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "model_sha256": _sha256_file(model_path),
        "versions": versions,
        "sampler_semantics": semantics,
        "execution": execution or {},
        "counts": {"records": 0, "terminal_failed": 0},
    }


def _git_state() -> Tuple[Optional[str], Optional[bool]]:
    """(sha, dirty). Absent git or a shallow checkout yields (None, None)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        import subprocess

        sha = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if sha.returncode != 0:
            return None, None
        status = subprocess.run(["git", "-C", root, "status", "--porcelain"],
                                capture_output=True, text=True, timeout=10)
        return sha.stdout.strip(), bool(status.stdout.strip())
    except Exception:
        return None, None


#: Fields whose change invalidates a resume. ``git_dirty`` and ``counts`` are
#: excluded on purpose: editing documentation must not block a 9-day run.
_STRICT_FIELDS = ("n_expected", "ids_sha256", "obs_sha256", "config_sha256",
                  "model_sha256", "sampler_semantics", "versions", "git_sha")
#: Fields compared but only warned about.
_SOFT_FIELDS = ("suite",)


def compare_manifest(old: Dict[str, Any], new: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Return (hard_differences, soft_differences) as human-readable strings."""
    hard: List[str] = []
    for f in _STRICT_FIELDS:
        if old.get(f) != new.get(f):
            hard.append(_describe(f, old.get(f), new.get(f)))
    soft = [_describe(f, old.get(f), new.get(f)) for f in _SOFT_FIELDS if old.get(f) != new.get(f)]
    return hard, soft


def _describe(field_name: str, a: Any, b: Any) -> str:
    if field_name in ("ids_sha256", "obs_sha256", "config_sha256", "model_sha256"):
        a = (a or "")[:12]
        b = (b or "")[:12]
    if isinstance(a, dict) and isinstance(b, dict):
        keys = sorted(set(a) | set(b))
        diffs = [f"{k}: {a.get(k)!r} -> {b.get(k)!r}" for k in keys if a.get(k) != b.get(k)]
        return f"{field_name}: " + ("; ".join(diffs) if diffs else "equal")
    return f"{field_name}: {a!r} -> {b!r}"


def write_manifest(path: str | os.PathLike, manifest: Dict[str, Any]) -> None:
    p = str(path)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


def load_manifest(path: str | os.PathLike) -> Optional[Dict[str, Any]]:
    p = str(path)
    if not os.path.exists(p):
        return None
    try:
        with open(p) as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None


# ---------------------------------------------------------------------------
# Single-writer lock
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def acquire_lock(path: str | os.PathLike):
    """Exclusive flock for the output directory.

    flock is used rather than a pid file because the kernel drops the lock when
    the process dies: no stale-lock cleanup, and no chance of a pid being reused
    by an unrelated process after a reboot.
    """
    import fcntl

    p = str(path)
    fh = open(p, "a+")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.seek(0)
            holder = fh.read().strip()
            raise SystemExit(
                f"another run holds {p}" + (f" (pid {holder})" if holder else "") +
                "; refusing to start a second writer")
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fh.close()


# ---------------------------------------------------------------------------
# Cost estimate - regression on the observations actually in the plan
# ---------------------------------------------------------------------------
def fit_cost_model(results_path: str | os.PathLike,
                   id_to_nobs: Dict[str, int],
                   min_pairs: int = 20) -> Optional[Tuple[float, float]]:
    """Least-squares fit of total_time ~ a + b * n_obs from existing records.

    A global median would mislead whenever the pending set is not a random
    sample (after a crash it is the tail, which may be systematically slower).
    Returns None when there is not enough history.
    """
    xs: List[float] = []
    ys: List[float] = []
    if not os.path.exists(str(results_path)):
        return None
    with open(str(results_path)) as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            n = id_to_nobs.get(str(rec.get("object_id")))
            t = rec.get("total_time")
            if n and t:
                xs.append(float(n))
                ys.append(float(t))
    if len(xs) < min_pairs:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    return (max(a, 0.0), max(b, 0.0))


def estimate_seconds(indices: Sequence[int],
                     observations: Sequence[Any],
                     cost_model: Optional[Tuple[float, float]] = None,
                     fallback_s_per_object: float = 5.5,
                     replicates: int = 1,
                     overhead_per_object: float = 1.1) -> Tuple[float, bool]:
    """Seconds for this plan. Second value is True when it is a rough guess.

    ``cost_model`` is fitted on the record's ``total_time``, which is the time of
    one replica - the object does ``replicates`` of them. The multiplier is
    explicit here rather than folded into the fit so the fit stays reusable if
    the replicate count changes.
    """
    if cost_model is None:
        # Generic fallback wall-clock per object, replicates included.
        return (len(indices) * fallback_s_per_object, True)
    # ``total_time`` covers sampling only. The overhead term accounts for the
    # JSON record, fsync, cache clear and report line.
    a, b = cost_model
    per_object = 0.0
    for i in indices:
        errs = _obs_field(observations[i], 4, "errors", "uncertainty")
        n = len(errs) if errs is not None else 0
        per_object += a + b * n
    return (per_object * max(1, int(replicates))
            + len(indices) * float(overhead_per_object), False)


# ---------------------------------------------------------------------------
# Verify / repair
# ---------------------------------------------------------------------------
def verify(results_path: str | os.PathLike,
           all_ids: Sequence[str],
           terminal_failed: Iterable[str]) -> VerifyReport:
    scan = scan_results(results_path)
    terminal = set(terminal_failed)
    known = set(all_ids)
    missing = [oid for oid in all_ids if oid not in scan.ids and oid not in terminal]
    orphans = sorted(scan.ids - known)
    problems: List[str] = []
    if scan.duplicates:
        problems.append(f"duplicates: {len(scan.duplicates)}")
    if missing:
        problems.append(f"missing: {len(missing)}")
    if orphans:
        problems.append(f"orphans: {len(orphans)}")
    if scan.truncated_bytes:
        problems.append(f"truncated_tail_bytes: {scan.truncated_bytes}")
    ok = (not scan.duplicates) and (not missing)
    return VerifyReport(
        n_expected=len(all_ids),
        n_records=scan.n_lines,
        n_unique=scan.n_unique,
        duplicates=len(scan.duplicates),
        n_terminal=len(terminal & known),
        missing=missing,
        orphans=orphans,
        ok=ok,
        problems=problems,
    )


def repair(results_path: str | os.PathLike, keep_last: bool = False) -> Dict[str, int]:
    """Rewrite results.jsonl without duplicates and without a partial tail.

    Atomic: the original is copied to ``<path>.bak`` and the replacement is
    written to a temp file and moved into place, so a crash mid-repair cannot
    destroy the only authoritative copy.
    """
    p = str(results_path)
    if not os.path.exists(p):
        return {"kept": 0, "dropped": 0, "truncated": 0}
    scan = scan_results(p)  # truncates a partial tail first
    seen: Dict[str, int] = {}
    keep_lines: List[str] = []
    dropped = 0
    with open(p) as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                oid = str(json.loads(line)["object_id"])
            except Exception:
                continue
            if oid in seen:
                dropped += 1
                if keep_last:
                    keep_lines[seen[oid]] = line
                continue
            seen[oid] = len(keep_lines)
            keep_lines.append(line)

    tmp = p + ".tmp"
    bak = p + ".bak"
    with open(bak, "w") as fh:
        fh.write("")  # placeholder replaced below
    import shutil

    shutil.copyfile(p, bak)
    with open(tmp, "w") as fh:
        fh.writelines(keep_lines)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    return {"kept": len(keep_lines), "dropped": dropped, "truncated": scan.truncated_bytes}
