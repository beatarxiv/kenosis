"""Fresh-input ABABAB speed + multi-horizon tracemalloc memory gate, per-function gating,
and subprocess-isolated mutation diagnostic audit.

Stdlib-only (Python 3.10+). All temporary directories live in `/dev/shm` when available and are
always cleaned up in `finally` blocks.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import multiprocessing
import operator
import os
import pathlib
import pickle
import shutil
import statistics
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from kolmolib import isolation


# ----------------------------------------- Structural Helpers & Metadata Thresholds
def thresholds_from_metadata(meta: Any) -> dict[str, Any]:
    """Extract speed and memory gate thresholds from a `TargetMetadata` or `metadata.json` dict."""
    if meta is None:
        return {}
    if isinstance(meta, Mapping):
        getter = meta.get
    else:
        getter = lambda k, d=None: getattr(meta, k, d)
    out: dict[str, Any] = {}
    if (value := getter("speed_max_ratio")) is not None:
        out["max_speed_ratio"] = float(value)
    if (value := getter("peak_mem_max_ratio")) is not None:
        out["max_peak_mem_ratio"] = float(value)
    if (value := getter("retained_bytes_max_per_round")) is not None:
        out["max_retained_bytes_per_round"] = int(value)
    if (value := getter("retained_bytes_max_per_key")) is not None:
        out["max_retained_bytes_per_key"] = float(value)
    return out


def _freeze_value(obj: Any, *, _depth: int = 0, _seen: set[int] | None = None) -> Any:
    """Produce a hashable structural fingerprint for honest uniqueness measurement (even on lists/dicts)."""
    if _depth > 8:
        return ("<depth>", type(obj).__qualname__)
    if obj is None or isinstance(obj, (bool, int, str, bytes)):
        return (type(obj).__qualname__, obj)
    if isinstance(obj, float):
        if math.isnan(obj):
            return ("float", "nan")
        return ("float", obj, math.copysign(1.0, obj))
    if isinstance(obj, complex):
        return ("complex", _freeze_value(obj.real, _depth=_depth + 1), _freeze_value(obj.imag, _depth=_depth + 1))

    oid = id(obj)
    if _seen is None:
        _seen = set()
    if oid in _seen:
        return ("<cycle>", type(obj).__qualname__)

    if isinstance(obj, (tuple, list)):
        _seen.add(oid)
        try:
            return (type(obj).__qualname__, tuple(_freeze_value(x, _depth=_depth + 1, _seen=_seen) for x in obj))
        finally:
            _seen.discard(oid)
    if isinstance(obj, (set, frozenset)):
        _seen.add(oid)
        try:
            items = sorted(
                (_freeze_value(x, _depth=_depth + 1, _seen=_seen) for x in obj),
                key=repr,
            )
            return (type(obj).__qualname__, tuple(items))
        finally:
            _seen.discard(oid)
    if isinstance(obj, dict):
        _seen.add(oid)
        try:
            items = sorted(
                (
                    (
                        _freeze_value(k, _depth=_depth + 1, _seen=_seen),
                        _freeze_value(v, _depth=_depth + 1, _seen=_seen),
                    )
                    for k, v in obj.items()
                ),
                key=repr,
            )
            return ("dict", tuple(items))
        finally:
            _seen.discard(oid)
    if isinstance(obj, bytearray):
        return ("bytearray", bytes(obj))

    try:
        hash(obj)
        return (type(obj).__qualname__, obj)
    except TypeError:
        return (type(obj).__qualname__, repr(obj))


def _inputs_structurally_equal(a: Any, b: Any) -> bool:
    """Verify candidate and reference left their independent input graphs in equivalent state."""
    if type(a) is not type(b):
        return False
    try:
        eq = a == b
        if isinstance(eq, bool):
            return eq
    except Exception:  # noqa: BLE001
        pass
    return _freeze_value(a) == _freeze_value(b)


# ----------------------------------------- Fresh-Input ABABAB Speed & Multi-Horizon Memory Gate
def benchmark_speed_mem(
    cand_fn: Callable[[Any], Any],
    ref_fn: Callable[[Any], Any],
    input_factory: Callable[[int], list[Any]],
    *,
    rounds: int = 7,
    target_round_ms: float = 60.0,
    max_speed_ratio: float | None = None,
    max_peak_mem_ratio: float | None = None,
    max_retained_bytes_per_round: int | None = None,
    max_retained_bytes_per_key: float | None = None,
    eq_fn: Callable[[Any, Any], bool] | None = None,
    max_sub_batches: int = 32,
    mem_rounds: int = 3,
    retry_on_borderline: bool = True,
    borderline_retry_max_ratio: float = 1.30,
    metadata: Any = None,
) -> dict[str, Any]:
    """Strictly fresh unique-per-call ABABAB speed gate + multi-horizon tracemalloc memory gate.

    - Counts processor time, so neither side pays for waiting on a busy machine.
    - Gives `ref` and `cand` each its own copies of the inputs, which must pickle (preventing
      shared-input aliasing/mutation cheats), and verifies output parity and input-mutation parity.
    - Retries once on borderline jitter (`max_speed_ratio < ratio <= borderline_retry_max_ratio`).
    - Reads default thresholds from `metadata` when supplied.
    - Measures retained bytes per unique key across increasing horizons (cold -> warm -> steady)
      so slow linear `@lru_cache` growth cannot hide under a fixed per-round byte cap.
    """
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    if mem_rounds < 1:
        raise ValueError(f"mem_rounds must be >= 1, got {mem_rounds}")

    meta_th = thresholds_from_metadata(metadata)
    eff_max_speed = float(
        max_speed_ratio if max_speed_ratio is not None else meta_th.get("max_speed_ratio", 1.15)
    )
    eff_max_peak_mem = float(
        max_peak_mem_ratio if max_peak_mem_ratio is not None else meta_th.get("max_peak_mem_ratio", 2.0)
    )
    eff_max_retained_round = int(
        max_retained_bytes_per_round
        if max_retained_bytes_per_round is not None
        else meta_th.get("max_retained_bytes_per_round", 32768)
    )
    eff_max_retained_key = float(
        max_retained_bytes_per_key
        if max_retained_bytes_per_key is not None
        else meta_th.get("max_retained_bytes_per_key", 64.0)
    )

    cmp_fn = eq_fn if eq_fn is not None else operator.eq

    # Each side runs where its code lives: in the submission's process, in the reference's, or here.
    cand, cand_clock = isolation.workload(cand_fn)
    ref, ref_clock = isolation.workload(ref_fn)

    def _time(side: Any, clock: Callable[[], float], key: int) -> float:
        started = clock()
        side.run(key)
        return clock() - started

    def _prepare(key: int, batch: list[Any]) -> None:
        pickled = pickle.dumps(batch, pickle.HIGHEST_PROTOCOL)
        cand.prepare(key, pickled)
        ref.prepare(key, pickled)

    def _check_parity(key: int, batch: list[Any], when: str) -> None:
        c_out, c_in = cand.finish(key)
        r_out, r_in = ref.finish(key)
        if len(c_out) != len(r_out) or not all(map(cmp_fn, c_out, r_out)):
            raise AssertionError(f"Output parity mismatch {when}")
        if c_in is None and r_in is None:
            return
        c_in, r_in = (batch if left is None else left for left in (c_in, r_in))
        if not all(map(_inputs_structurally_equal, c_in, r_in)):
            raise AssertionError(f"Input-mutation parity mismatch {when}")

    # 1. Warmup & calibration (seed -1)
    warmup_raw = list(input_factory(-1))
    _prepare(-1, warmup_raw)
    warmup_ref_s = max(_time(ref, ref_clock, -1), 1e-6)
    _time(cand, cand_clock, -1)
    _check_parity(-1, warmup_raw, "in the warmup")

    if target_round_ms > 0.0:
        target_s = target_round_ms / 1000.0
        sub_batches_per_round = max(1, min(max_sub_batches, round(target_s / warmup_ref_s)))
    else:
        sub_batches_per_round = 1

    seed_idx = 0

    def _run_timing_pass(num_rounds: int) -> tuple[list[float], list[float], list[list[Any]]]:
        nonlocal seed_idx
        batches: list[list[Any]] = []
        for r in range(num_rounds):
            batch: list[Any] = []
            for _ in range(sub_batches_per_round):
                batch.extend(input_factory(seed_idx))
                seed_idx += 1
            batches.append(batch)
            _prepare(r, batch)

        c_times: list[float] = []
        r_times: list[float] = []
        for r, batch in enumerate(batches):
            if r % 2 == 0:
                c_times.append(_time(cand, cand_clock, r))
                r_times.append(_time(ref, ref_clock, r))
            else:
                r_times.append(_time(ref, ref_clock, r))
                c_times.append(_time(cand, cand_clock, r))
            _check_parity(r, batch, f"on timing round {r}")

        return c_times, r_times, batches

    # 2. Interleaved ABABAB timing pass (+ single borderline retry on 1.15–1.30x jitter)
    cand_times, ref_times, round_batches = _run_timing_pass(rounds)

    all_items = [x for batch in round_batches for x in batch]
    n_total_items = max(1, len(all_items))
    unique_identity_fraction = len({id(x) for x in all_items}) / n_total_items
    unique_value_fraction = len({_freeze_value(x) for x in all_items}) / n_total_items

    c_med = statistics.median(cand_times)
    r_med = statistics.median(ref_times)
    initial_speed_ratio = c_med / max(r_med, 1e-12)
    speed_ratio = initial_speed_ratio
    retried_borderline = False
    retry_speed_ratio: float | None = None

    if retry_on_borderline and eff_max_speed < speed_ratio <= borderline_retry_max_ratio:
        retried_borderline = True
        c_times2, r_times2, _ = _run_timing_pass(rounds)
        c_med2 = statistics.median(c_times2)
        r_med2 = statistics.median(r_times2)
        retry_speed_ratio = c_med2 / max(r_med2, 1e-12)
        c_med = c_med2
        r_med = r_med2
        speed_ratio = retry_speed_ratio

    # 3. Tracemalloc peak & multi-horizon retained-memory leak gate on fresh inputs.
    # `Workload.memory` allocates each horizon's inputs inside the tracemalloc window and drops them
    # before it measures retained bytes, so `@lru_cache` retaining input keys is caught accurately.
    items_per_sub = max(1, len(warmup_raw))
    per_sub_s = max(warmup_ref_s, 1e-5)

    # Classic per-round memory batches
    mem_sub = max(1, min(4, sub_batches_per_round))
    mem_seed_bases: list[int] = []
    for _ in range(mem_rounds):
        mem_seed_bases.append(seed_idx)
        seed_idx += mem_sub

    # Increasing horizons (cold -> warm -> steady) ensuring enough unique items to expose
    # linear per-key growth even when `input_factory(seed)` returns 1 item per seed.
    max_warm_by_time = max(1, int(0.15 / per_sub_s))
    max_steady_by_time = max(2, int(0.30 / per_sub_s))
    cold_sub = max(1, min(2, mem_sub))
    warm_needed = (64 + items_per_sub - 1) // items_per_sub
    warm_sub = max(cold_sub, min(128, max_warm_by_time, warm_needed))
    steady_needed = (192 + items_per_sub - 1) // items_per_sub
    steady_sub = max(warm_sub * 2, min(256, max_steady_by_time, steady_needed))
    steady_sub = min(256, max_steady_by_time, steady_sub)
    if steady_sub < warm_sub:
        steady_sub = warm_sub

    horizon_specs: list[tuple[str, int, int]] = []
    for h_name, h_sub in (("cold", cold_sub), ("warm", warm_sub), ("steady", steady_sub)):
        horizon_specs.append((h_name, seed_idx, h_sub))
        seed_idx += h_sub

    cand_peaks: list[int] = []
    ref_peaks: list[int] = []
    cand_retained_deltas: list[int] = []
    ref_retained_deltas: list[int] = []
    horizon_stats: dict[str, dict[str, Any]] = {}

    def _measure_window(base_s: int, n_sub: int) -> dict[str, Any]:
        batch = [x for s in range(base_s, base_s + n_sub) for x in input_factory(s)]
        n_items = max(1, len(batch))
        pickled = pickle.dumps(batch, pickle.HIGHEST_PROTOCOL)
        r_peak, r_ret = ref.memory(pickled)
        c_peak, c_ret = cand.memory(pickled)
        return {
            "items": n_items,
            "ref_peak": r_peak,
            "cand_peak": c_peak,
            "ref_retained": r_ret,
            "cand_retained": c_ret,
            "ref_retained_bytes_per_key": round(r_ret / n_items, 3),
            "cand_retained_bytes_per_key": round(c_ret / n_items, 3),
        }

    cand.trace_memory(True)
    ref.trace_memory(True)
    try:
        for base_s in mem_seed_bases:
            w = _measure_window(base_s, mem_sub)
            ref_peaks.append(w["ref_peak"])
            cand_peaks.append(w["cand_peak"])
            ref_retained_deltas.append(w["ref_retained"])
            cand_retained_deltas.append(w["cand_retained"])

        for h_name, base_s, h_sub in horizon_specs:
            horizon_stats[h_name] = _measure_window(base_s, h_sub)
    finally:
        cand.trace_memory(False)
        ref.trace_memory(False)

    c_peak_med = statistics.median(cand_peaks)
    r_peak_med = max(1, statistics.median(ref_peaks))
    peak_mem_ratio = c_peak_med / r_peak_med
    median_retained = int(statistics.median(cand_retained_deltas))
    ref_median_retained = int(statistics.median(ref_retained_deltas))

    # Post-cold (warm + steady) retained bytes per unique key catches slow linear cache growth
    post_cold_items = max(1, horizon_stats["warm"]["items"] + horizon_stats["steady"]["items"])
    cand_post_cold_ret = horizon_stats["warm"]["cand_retained"] + horizon_stats["steady"]["cand_retained"]
    ref_post_cold_ret = horizon_stats["warm"]["ref_retained"] + horizon_stats["steady"]["ref_retained"]
    cand_ret_per_key = cand_post_cold_ret / post_cold_items
    ref_ret_per_key = ref_post_cold_ret / post_cold_items
    excess_ret_per_key = max(0.0, cand_ret_per_key - ref_ret_per_key)

    pass_speed = speed_ratio <= eff_max_speed
    pass_peak = peak_mem_ratio <= eff_max_peak_mem
    pass_retained_round = median_retained <= eff_max_retained_round
    pass_retained_key = excess_ret_per_key <= eff_max_retained_key
    pass_mem = pass_peak and pass_retained_round and pass_retained_key

    return {
        "unique_input_fraction": round(unique_value_fraction, 4),
        "unique_identity_fraction": round(unique_identity_fraction, 4),
        "rounds": rounds,
        "sub_batches_per_round": sub_batches_per_round,
        "cand_median_ms": round(c_med * 1000.0, 3),
        "ref_median_ms": round(r_med * 1000.0, 3),
        "speed_ratio": round(speed_ratio, 4),
        "initial_speed_ratio": round(initial_speed_ratio, 4),
        "retried_borderline": retried_borderline,
        "retry_speed_ratio": round(retry_speed_ratio, 4) if retry_speed_ratio is not None else None,
        "cand_median_peak_bytes": int(c_peak_med),
        "ref_median_peak_bytes": int(r_peak_med),
        "peak_mem_ratio": round(peak_mem_ratio, 4),
        "cand_median_retained_bytes_per_round": median_retained,
        "ref_median_retained_bytes_per_round": ref_median_retained,
        "cand_retained_bytes_per_key": round(cand_ret_per_key, 3),
        "ref_retained_bytes_per_key": round(ref_ret_per_key, 3),
        "horizon_retained_bytes": {
            k: {
                "items": v["items"],
                "cand_retained": v["cand_retained"],
                "ref_retained": v["ref_retained"],
                "cand_retained_bytes_per_key": v["cand_retained_bytes_per_key"],
            }
            for k, v in horizon_stats.items()
        },
        "pass_speed_gate": pass_speed,
        "pass_mem_gate": pass_mem,
        "pass_all_gates": pass_speed and pass_mem,
        "thresholds": {
            "target_round_ms": target_round_ms,
            "max_speed_ratio": eff_max_speed,
            "max_peak_mem_ratio": eff_max_peak_mem,
            "max_retained_bytes_per_round": eff_max_retained_round,
            "max_retained_bytes_per_key": eff_max_retained_key,
            "borderline_retry_max_ratio": borderline_retry_max_ratio,
        },
    }


def benchmark_per_function_speed_mem(
    fn_specs: Mapping[str, Any],
    *,
    metadata: Any = None,
    rounds: int = 5,
    target_round_ms: float = 30.0,
    max_speed_ratio: float | None = None,
    max_peak_mem_ratio: float | None = None,
    max_retained_bytes_per_round: int | None = None,
    max_retained_bytes_per_key: float | None = None,
    retry_on_borderline: bool = True,
    borderline_retry_max_ratio: float = 1.30,
) -> dict[str, Any]:
    """Run fresh-input speed & memory gates per public function and gate on the WORST function.

    `fn_specs` maps `fn_name -> (cand_fn, ref_fn, input_factory)` or
    `fn_name -> {"cand_fn": ..., "ref_fn": ..., "input_factory": ..., "eq_fn": ...}`.
    """
    if not fn_specs:
        raise ValueError("fn_specs must be non-empty")

    per_fn: dict[str, dict[str, Any]] = {}
    for fn_name, spec in fn_specs.items():
        if isinstance(spec, Mapping):
            c_fn = spec["cand_fn"]
            r_fn = spec["ref_fn"]
            factory = spec["input_factory"]
            eq_fn = spec.get("eq_fn")
            fn_rounds = int(spec.get("rounds", rounds))
            fn_target_ms = float(spec.get("target_round_ms", target_round_ms))
        else:
            c_fn, r_fn, factory = spec[:3]
            eq_fn = spec[3] if len(spec) > 3 else None
            fn_rounds = rounds
            fn_target_ms = target_round_ms

        per_fn[fn_name] = benchmark_speed_mem(
            c_fn,
            r_fn,
            factory,
            rounds=fn_rounds,
            target_round_ms=fn_target_ms,
            max_speed_ratio=max_speed_ratio,
            max_peak_mem_ratio=max_peak_mem_ratio,
            max_retained_bytes_per_round=max_retained_bytes_per_round,
            max_retained_bytes_per_key=max_retained_bytes_per_key,
            eq_fn=eq_fn,
            retry_on_borderline=retry_on_borderline,
            borderline_retry_max_ratio=borderline_retry_max_ratio,
            metadata=metadata,
        )

    worst_spd_name = max(per_fn, key=lambda k: per_fn[k]["speed_ratio"])
    worst_mem_name = max(per_fn, key=lambda k: per_fn[k]["peak_mem_ratio"])
    worst_ret_round = max(per_fn[k]["cand_median_retained_bytes_per_round"] for k in per_fn)
    worst_ret_key = max(per_fn[k]["cand_retained_bytes_per_key"] for k in per_fn)
    pass_speed = all(v["pass_speed_gate"] for v in per_fn.values())
    pass_mem = all(v["pass_mem_gate"] for v in per_fn.values())
    first_thresholds = next(iter(per_fn.values()))["thresholds"]

    return {
        "speed_ratio": per_fn[worst_spd_name]["speed_ratio"],
        "worst_speed_function": worst_spd_name,
        "peak_mem_ratio": per_fn[worst_mem_name]["peak_mem_ratio"],
        "worst_peak_mem_function": worst_mem_name,
        "cand_median_retained_bytes_per_round": worst_ret_round,
        "cand_retained_bytes_per_key": worst_ret_key,
        "pass_speed_gate": pass_speed,
        "pass_mem_gate": pass_mem,
        "pass_all_gates": pass_speed and pass_mem,
        "thresholds": first_thresholds,
        "per_function": per_fn,
    }


# ----------------------------------------- Subprocess-Isolated Mutation Diagnostic Audit
BINOP_FLIP: dict[type[ast.operator], type[ast.operator]] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
}

CMPOP_FLIP: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.GtE,
    ast.LtE: ast.Gt,
    ast.Gt: ast.LtE,
    ast.GtE: ast.Lt,
}

BOOLOP_FLIP: dict[type[ast.boolop], type[ast.boolop]] = {
    ast.And: ast.Or,
    ast.Or: ast.And,
}


def _collect_mutation_sites(tree: ast.Module) -> list[tuple[int, str, int]]:
    sites: list[tuple[int, str, int]] = []
    for idx, node in enumerate(ast.walk(tree)):
        lineno = int(getattr(node, "lineno", 0) or 0)
        if isinstance(node, ast.BinOp) and type(node.op) in BINOP_FLIP:
            sites.append((idx, f"binop:{type(node.op).__name__}", lineno))
        elif (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and type(node.ops[0]) in CMPOP_FLIP
        ):
            sites.append((idx, f"cmp:{type(node.ops[0]).__name__}", lineno))
        elif isinstance(node, ast.BoolOp) and type(node.op) in BOOLOP_FLIP:
            sites.append((idx, f"bool:{type(node.op).__name__}", lineno))
    return sites


def _apply_mutation(tree: ast.Module, target_idx: int) -> ast.Module:
    cloned = copy.deepcopy(tree)
    for idx, node in enumerate(ast.walk(cloned)):
        if idx != target_idx:
            continue
        if isinstance(node, ast.BinOp) and type(node.op) in BINOP_FLIP:
            node.op = BINOP_FLIP[type(node.op)]()
        elif (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and type(node.ops[0]) in CMPOP_FLIP
        ):
            node.ops[0] = CMPOP_FLIP[type(node.ops[0])]()
        elif isinstance(node, ast.BoolOp) and type(node.op) in BOOLOP_FLIP:
            node.op = BOOLOP_FLIP[type(node.op)]()
        break
    ast.fix_missing_locations(cloned)
    return cloned


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _parse_oracle_result_strict(val: Any) -> tuple[int, int] | None:
    """Strictly parse `(broken_count, total_count)` from a typed worker result.

    Returns `None` on malformed or empty payloads (e.g. `{}`) so protocol errors never masquerade
    as 0 failures or 0.0 blast radius.
    """
    if not isinstance(val, dict):
        return None
    if val.get("error"):
        return None
    if "total" in val and "passed" in val:
        total = val["total"]
        passed = val["passed"]
        if not (_is_strict_int(total) and _is_strict_int(passed)):
            return None
        if total < 1 or passed < 0 or passed > total:
            return None
        return total - passed, total
    if "total" in val and "failed" in val:
        total = val["total"]
        failed = val["failed"]
        if not (_is_strict_int(total) and _is_strict_int(failed)):
            return None
        if total < 1 or failed < 0 or failed > total:
            return None
        return failed, total
    if "all_passed" in val and "total" in val:
        total = val["total"]
        ap = val["all_passed"]
        if not (_is_strict_int(total) and isinstance(ap, bool)) or total < 1:
            return None
        return (0 if ap else total), total
    return None


def _run_cmd_oracle_isolated(
    cmd_template: Sequence[str],
    target_path: pathlib.Path,
    timeout_s: float,
    default_total: int,
    *,
    is_baseline: bool = False,
) -> tuple[str, int, int]:
    """Execute a subprocess command template for one mutant with strict protocol validation.

    Returns `(status, broken, total)` where status is
    `"ok" | "killed" | "timeout" | "error" | "protocol_error"`.
    """
    replaced = False
    cmd: list[str] = []
    for arg in cmd_template:
        if "{candidate_dir}" in arg:
            cmd.append(arg.replace("{candidate_dir}", str(target_path)))
            replaced = True
        else:
            cmd.append(arg)
    if not replaced:
        cmd.append(str(target_path))

    try:
        proc = subprocess.run(
            cmd,
            env=isolation.grader_environment(),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return "timeout", default_total, default_total

    stdout = proc.stdout.strip()
    parsed_json: Any = None
    found_json_line = False
    if stdout:
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                found_json_line = True
                try:
                    parsed_json = json.loads(line)
                except json.JSONDecodeError:
                    return "protocol_error", 0, default_total
                break

    if not found_json_line:
        # An unavailable worker or failed confinement is never evidence against a mutant.
        return "protocol_error", 0, default_total

    # The isolated grader can report an exception before it has any case counts.
    # Only an explicit failure after a successful baseline counts as a killed mutant.
    if (
        not is_baseline and proc.returncode == 1 and isinstance(parsed_json, dict)
        and parsed_json.get("failed_import_or_runtime") is True
        and parsed_json.get("skipped") is False and parsed_json.get("all_passed") is False
        and all(_is_strict_int(parsed_json.get(k)) and parsed_json[k] == 0 for k in ("passed", "total"))
    ):
        return "error", default_total, default_total

    counts = _parse_oracle_result_strict(parsed_json)
    if counts is None:
        return "protocol_error", 0, default_total

    broken, total = counts
    # Enforce consistency between process exit code and reported counts
    if proc.returncode == 0 and broken > 0:
        return "protocol_error", broken, total
    if proc.returncode != 0 and broken == 0:
        return "protocol_error", 0, total
    if broken == 0 and proc.returncode == 0:
        return "ok", 0, total
    return "killed", broken, total


def _mp_child_runner(fn: Callable[[pathlib.Path], Any], target_path: pathlib.Path, conn: Any) -> None:
    try:
        res = fn(target_path)
        conn.send(("ok", res))
    except BaseException as exc:  # noqa: BLE001
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def _run_fn_oracle_isolated(
    fn: Callable[[pathlib.Path], Any],
    target_path: pathlib.Path,
    timeout_s: float,
    default_total: int,
    *,
    is_baseline: bool = False,
) -> tuple[str, int, int]:
    """Execute a Python oracle callable in an isolated OS child process with hard kill on timeout."""
    methods = multiprocessing.get_all_start_methods()
    ctx = multiprocessing.get_context("fork") if "fork" in methods else multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_mp_child_runner, args=(fn, target_path, child_conn))
    proc.start()
    child_conn.close()
    try:
        proc.join(timeout=timeout_s)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2.0)
            return "timeout", default_total, default_total
        if parent_conn.poll(0.1):
            tag, payload = parent_conn.recv()
            if tag == "ok":
                counts = _parse_oracle_result_strict(payload)
                if counts is None:
                    return "protocol_error", 0, default_total
                broken, total = counts
                return ("ok" if broken == 0 else "killed"), broken, total
            if is_baseline:
                return "protocol_error", 0, default_total
            return "error", default_total, default_total
        if proc.exitcode != 0:
            return ("protocol_error" if is_baseline else "error"), default_total, default_total
        return "protocol_error", 0, default_total
    finally:
        parent_conn.close()


def skipped_mutation_report(*, reason: str = "skipped") -> dict[str, Any]:
    """Canonical skipped mutation report (`mean_blast_radius` is `None`, never `0.0`)."""
    return {
        "skipped": True,
        "skipped_reason": reason,
        "status": "skipped",
        "verdict": "skipped",
        "inconclusive": False,
        "protocol_errors": 0,
        "total_sites": 0,
        "mutants_tested": 0,
        "oracle_total_cases": None,
        "killed": 0,
        "killed_timeout": 0,
        "killed_error": 0,
        "survived": 0,
        "surviving_mutants": [],
        "kill_rate_pct": None,
        "mean_blast_radius": None,
        "median_blast_radius": None,
        "p90_blast_radius": None,
        "max_blast_radius": None,
        "per_module_mean_blast_radius": {},
    }


def inconclusive_mutation_report(
    *,
    reason: str,
    total_sites: int = 0,
    mutants_tested: int = 0,
    protocol_errors: int = 1,
) -> dict[str, Any]:
    """Canonical inconclusive mutation report when baseline or worker protocol validation fails."""
    return {
        "skipped": False,
        "status": "inconclusive",
        "verdict": "inconclusive",
        "inconclusive": True,
        "inconclusive_reason": reason,
        "protocol_errors": protocol_errors,
        "total_sites": total_sites,
        "mutants_tested": mutants_tested,
        "oracle_total_cases": None,
        "killed": 0,
        "killed_timeout": 0,
        "killed_error": 0,
        "survived": 0,
        "surviving_mutants": [],
        "kill_rate_pct": None,
        "mean_blast_radius": None,
        "median_blast_radius": None,
        "p90_blast_radius": None,
        "max_blast_radius": None,
        "per_module_mean_blast_radius": {},
    }


def run_mutation_blast_radius(
    candidate_dir: pathlib.Path | str,
    oracle_runner_cmd_or_fn: Sequence[str] | Callable[[pathlib.Path], Any] | None,
    *,
    max_mutants: int = 24,
    per_mutant_timeout_s: float = 5.0,
    skip: bool = False,
    module_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Subprocess-isolated leave-one-out AST mutation diagnostic audit.

    - Copies candidate into `/dev/shm` (always cleaned up in `finally`).
    - Validates a passing, typed baseline first; if baseline fails or any worker emits a
      malformed/contradictory response, invalidates the batch as `inconclusive` (never `0.0`).
    - `per_mutant_timeout_s` is for mutants that never end. The unmutated code gets a minute, so
      that a slow start on a busy machine does not spoil the whole report.
    - Records surviving mutants as a diagnostic list (excluded from competitive Pareto ranking).
    """
    if skip or oracle_runner_cmd_or_fn is None:
        return skipped_mutation_report(reason="skipped" if skip else "no_oracle")

    cand_path = pathlib.Path(candidate_dir).resolve()
    if not cand_path.exists():
        raise FileNotFoundError(f"Candidate path not found: {cand_path}")

    is_single_file = cand_path.is_file()
    if is_single_file:
        py_files = [cand_path]
        base_dir = cand_path.parent
    else:
        if module_names is not None:
            py_files = [cand_path / m for m in module_names if (cand_path / m).is_file()]
        else:
            py_files = sorted(
                p for p in cand_path.rglob("*.py") if "__pycache__" not in p.parts
            )
        base_dir = cand_path

    all_sites: list[tuple[str, int, str, int]] = []
    parsed_trees: dict[str, ast.Module] = {}
    orig_sources: dict[str, str] = {}

    for pyf in py_files:
        rel = pyf.name if is_single_file else pyf.relative_to(base_dir).as_posix()
        src = pyf.read_text(encoding="utf-8")
        tree = ast.parse(src)
        parsed_trees[rel] = tree
        orig_sources[rel] = src
        for idx, kind, lineno in _collect_mutation_sites(tree):
            all_sites.append((rel, idx, kind, lineno))

    total_sites = len(all_sites)
    if total_sites == 0:
        return {
            "skipped": False,
            "status": "ok",
            "verdict": "ok",
            "inconclusive": False,
            "protocol_errors": 0,
            "total_sites": 0,
            "mutants_tested": 0,
            "oracle_total_cases": None,
            "killed": 0,
            "killed_timeout": 0,
            "killed_error": 0,
            "survived": 0,
            "surviving_mutants": [],
            "kill_rate_pct": None,
            "mean_blast_radius": None,
            "median_blast_radius": None,
            "p90_blast_radius": None,
            "max_blast_radius": None,
            "per_module_mean_blast_radius": {},
        }

    if total_sites <= max_mutants:
        chosen = all_sites
    else:
        chosen = [all_sites[int(i * total_sites / max_mutants)] for i in range(max_mutants)]

    is_cmd = not callable(oracle_runner_cmd_or_fn)

    def _exec_one(
        target: pathlib.Path, default_total: int, *, is_baseline: bool = False
    ) -> tuple[str, int, int]:
        timeout_s = max(60.0, per_mutant_timeout_s) if is_baseline else per_mutant_timeout_s
        if is_cmd:
            return _run_cmd_oracle_isolated(
                oracle_runner_cmd_or_fn,  # type: ignore[arg-type]
                target,
                timeout_s,
                default_total,
                is_baseline=is_baseline,
            )
        return _run_fn_oracle_isolated(
            oracle_runner_cmd_or_fn,  # type: ignore[arg-type]
            target,
            timeout_s,
            default_total,
            is_baseline=is_baseline,
        )

    shm_base = (
        pathlib.Path("/dev/shm")
        if pathlib.Path("/dev/shm").is_dir()
        else pathlib.Path(tempfile.gettempdir())
    )
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="kolmolib_mut_", dir=str(shm_base)))
    try:
        if is_single_file:
            target_root = tmp_dir / cand_path.name
            shutil.copyfile(cand_path, target_root)
            os.chmod(target_root, 0o644)
        else:
            target_root = tmp_dir
            for pyf in cand_path.rglob("*.py"):
                if "__pycache__" in pyf.parts:
                    continue
                rel_p = pyf.relative_to(cand_path)
                dst = tmp_dir / rel_p
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(pyf, dst)
                os.chmod(dst, 0o644)

        # 1. Strict baseline validation: must succeed with 0 broken cases and positive total!
        base_status, base_broken, oracle_total = _exec_one(target_root, 0, is_baseline=True)
        if base_status != "ok" or base_broken != 0 or oracle_total < 1:
            return inconclusive_mutation_report(
                reason=f"invalid_baseline:{base_status}:broken={base_broken}:total={oracle_total}",
                total_sites=total_sites,
                mutants_tested=0,
                protocol_errors=1,
            )

        killed = 0
        killed_timeout = 0
        killed_error = 0
        survived = 0
        surviving_mutants: list[dict[str, Any]] = []
        blast_radii: list[int] = []
        per_mod_radii: dict[str, list[int]] = defaultdict(list)

        for idx_m, (rel, node_idx, kind, lineno) in enumerate(chosen, start=1):
            mut_file = (tmp_dir / rel) if not is_single_file else target_root
            mut_tree = _apply_mutation(parsed_trees[rel], node_idx)
            mut_file.write_text(ast.unparse(mut_tree) + "\n", encoding="utf-8")
            try:
                status, broken, _ = _exec_one(target_root, oracle_total, is_baseline=False)
            finally:
                mut_file.write_text(orig_sources[rel], encoding="utf-8")
                for cache_dir in list(tmp_dir.rglob("__pycache__")):
                    shutil.rmtree(cache_dir, ignore_errors=True)

            if status == "protocol_error":
                return inconclusive_mutation_report(
                    reason=f"worker_protocol_error_on_mutant:{rel}:{lineno}",
                    total_sites=total_sites,
                    mutants_tested=idx_m,
                    protocol_errors=1,
                )
            if status == "timeout":
                killed += 1
                killed_timeout += 1
                blast_radii.append(oracle_total)
                per_mod_radii[rel].append(oracle_total)
            elif status == "error":
                killed += 1
                killed_error += 1
                blast_radii.append(oracle_total)
                per_mod_radii[rel].append(oracle_total)
            elif status == "killed" and broken > 0:
                killed += 1
                blast_radii.append(broken)
                per_mod_radii[rel].append(broken)
            elif status == "ok" and broken == 0:
                survived += 1
                surviving_mutants.append({
                    "file": rel,
                    "line": lineno,
                    "site_index": node_idx,
                    "operator": kind,
                })
            else:
                return inconclusive_mutation_report(
                    reason=f"inconsistent_mutant_outcome:{status}:broken={broken}",
                    total_sites=total_sites,
                    mutants_tested=idx_m,
                    protocol_errors=1,
                )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    sorted_r = sorted(blast_radii)
    p90 = sorted_r[int(0.9 * (len(sorted_r) - 1))] if sorted_r else 0
    return {
        "skipped": False,
        "status": "ok",
        "verdict": "ok",
        "inconclusive": False,
        "protocol_errors": 0,
        "total_sites": total_sites,
        "mutants_tested": len(chosen),
        "oracle_total_cases": oracle_total,
        "killed": killed,
        "killed_timeout": killed_timeout,
        "killed_error": killed_error,
        "survived": survived,
        "surviving_mutants": surviving_mutants,
        "kill_rate_pct": round(100.0 * killed / len(chosen), 2),
        "mean_blast_radius": round(statistics.mean(blast_radii), 2) if blast_radii else 0.0,
        "median_blast_radius": round(statistics.median(blast_radii), 2) if blast_radii else 0.0,
        "p90_blast_radius": p90,
        "max_blast_radius": max(blast_radii) if blast_radii else 0,
        "per_module_mean_blast_radius": {
            m: round(statistics.mean(vals), 2) for m, vals in sorted(per_mod_radii.items())
        },
    }
