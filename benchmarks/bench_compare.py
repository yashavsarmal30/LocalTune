# SPDX-License-Identifier: Apache-2.0
"""Compare two localtune.bench.v1 JSON reports and flag performance regressions.

Pure Python 3 standard library; no external packages or network calls.
Exit codes: 0 = within regression budget, 1 = regression detected, 2 = invalid input.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple


SCHEMA = "localtune.bench.v1"


class CompareError(ValueError):
    """Raised when input reports are missing required fields or incompatible."""


def _require_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CompareError(f"Expected numeric field '{label}'")
    num = float(value)
    if not math.isfinite(num):
        raise CompareError(f"Non-finite numeric field '{label}'")
    return num


def _load_report(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CompareError(f"Failed to read report file: {path.name}") from exc
    except json.JSONDecodeError as exc:
        raise CompareError(f"Invalid JSON in report file: {path.name}") from exc
    if not isinstance(data, dict):
        raise CompareError("Report root must be a JSON object")
    if data.get("schema") != SCHEMA:
        raise CompareError(f"Unsupported schema '{data.get('schema')}', expected '{SCHEMA}'")
    if data.get("status") != "ok":
        raise CompareError(f"Report status is not 'ok' (got '{data.get('status')}')")
    return data


def _pct_delta(base: float, cand: float) -> Optional[float]:
    if base == 0.0:
        return None if cand == 0.0 else math.inf
    return ((cand - base) / base) * 100.0


def _compare_metric(
    checks: List[Dict[str, Any]],
    name: str,
    base: float,
    cand: float,
    *,
    higher_is_worse: bool,
    max_regression_pct: float,
) -> None:
    if base < 0.0 or cand < 0.0:
        raise CompareError(f"Negative value encountered for metric '{name}'")

    delta_pct = _pct_delta(base, cand)
    if base == 0.0:
        regressed = (cand > 0.0) if higher_is_worse else False
        regression_pct = math.inf if regressed else 0.0
    elif higher_is_worse:
        regression_pct = ((cand - base) / base) * 100.0
        regressed = regression_pct > max_regression_pct
    else:
        regression_pct = ((base - cand) / base) * 100.0
        regressed = regression_pct > max_regression_pct

    checks.append({
        "metric": name,
        "direction": "lower_is_better" if higher_is_worse else "higher_is_better",
        "baseline": base,
        "candidate": cand,
        "delta_pct": None if delta_pct is None or not math.isfinite(delta_pct) else round(delta_pct, 3),
        "regression_pct": None if not math.isfinite(regression_pct) else round(regression_pct, 3),
        "regressed": bool(regressed),
    })


def compare_reports(
    baseline: Dict[str, Any],
    candidate: Dict[str, Any],
    max_regression_pct: float = 15.0,
) -> Tuple[bool, Dict[str, Any]]:
    """Compare two validated localtune.bench.v1 dicts.

    Returns (within_budget, result_dict).
    """
    if not math.isfinite(max_regression_pct) or max_regression_pct < 0.0:
        raise CompareError("--max-regression-pct must be finite and >= 0")

    for label, report in (("baseline", baseline), ("candidate", candidate)):
        if report.get("schema") != SCHEMA:
            raise CompareError(f"{label} schema mismatch: expected '{SCHEMA}'")
        if not isinstance(report.get("setup"), dict):
            raise CompareError(f"{label} missing 'setup' object")
        if not isinstance(report.get("objectives"), dict) or not report["objectives"]:
            raise CompareError(f"{label} missing non-empty 'objectives' object")

    checks: List[Dict[str, Any]] = []

    b_setup = baseline["setup"]
    c_setup = candidate["setup"]
    for key in ("cold_inspect_ms", "cold_load_ms", "lora_init_ms"):
        _compare_metric(
            checks,
            f"setup.{key}",
            _require_number(b_setup.get(key), f"baseline.setup.{key}"),
            _require_number(c_setup.get(key), f"candidate.setup.{key}"),
            higher_is_worse=True,
            max_regression_pct=max_regression_pct,
        )

    _compare_metric(
        checks,
        "peak_rss_bytes",
        _require_number(baseline.get("peak_rss_bytes"), "baseline.peak_rss_bytes"),
        _require_number(candidate.get("peak_rss_bytes"), "candidate.peak_rss_bytes"),
        higher_is_worse=True,
        max_regression_pct=max_regression_pct,
    )

    b_objs = baseline["objectives"]
    c_objs = candidate["objectives"]
    for obj_name in sorted(b_objs.keys()):
        if obj_name not in c_objs:
            raise CompareError(f"candidate missing objective '{obj_name}' present in baseline")
        bo = b_objs[obj_name]
        co = c_objs[obj_name]
        if not isinstance(bo, dict) or not isinstance(co, dict):
            raise CompareError(f"objective '{obj_name}' must be an object")

        for key in ("cold_load_ms", "lora_init_ms", "peak_rss_bytes"):
            _compare_metric(
                checks,
                f"objectives.{obj_name}.{key}",
                _require_number(bo.get(key), f"baseline.objectives.{obj_name}.{key}"),
                _require_number(co.get(key), f"candidate.objectives.{obj_name}.{key}"),
                higher_is_worse=True,
                max_regression_pct=max_regression_pct,
            )

        b_step = bo.get("step_ms")
        c_step = co.get("step_ms")
        if not isinstance(b_step, dict) or not isinstance(c_step, dict):
            raise CompareError(f"objective '{obj_name}' missing 'step_ms' object")
        for key in ("p50", "p95", "mean"):
            _compare_metric(
                checks,
                f"objectives.{obj_name}.step_ms.{key}",
                _require_number(b_step.get(key), f"baseline.objectives.{obj_name}.step_ms.{key}"),
                _require_number(c_step.get(key), f"candidate.objectives.{obj_name}.step_ms.{key}"),
                higher_is_worse=True,
                max_regression_pct=max_regression_pct,
            )

        _compare_metric(
            checks,
            f"objectives.{obj_name}.tokens_per_sec",
            _require_number(bo.get("tokens_per_sec"), f"baseline.objectives.{obj_name}.tokens_per_sec"),
            _require_number(co.get("tokens_per_sec"), f"candidate.objectives.{obj_name}.tokens_per_sec"),
            higher_is_worse=False,
            max_regression_pct=max_regression_pct,
        )

    b_journal = baseline.get("journal")
    c_journal = candidate.get("journal")
    if (
        isinstance(b_journal, dict)
        and isinstance(c_journal, dict)
        and b_journal.get("checked") is True
        and c_journal.get("checked") is True
    ):
        for key in ("write_ms", "verify_load_ms", "erase_ms"):
            _compare_metric(
                checks,
                f"journal.{key}",
                _require_number(b_journal.get(key), f"baseline.journal.{key}"),
                _require_number(c_journal.get(key), f"candidate.journal.{key}"),
                higher_is_worse=True,
                max_regression_pct=max_regression_pct,
            )

    regressions = [item for item in checks if item["regressed"]]
    within_budget = not regressions
    result = {
        "schema": "localtune.bench_compare.v1",
        "max_regression_pct": max_regression_pct,
        "within_budget": within_budget,
        "checked_count": len(checks),
        "regression_count": len(regressions),
        "regressions": regressions,
        "checks": checks,
    }
    return within_budget, result


def _format_text(result: Dict[str, Any]) -> str:
    lines = [
        f"LocalTune benchmark comparison (max regression: {result['max_regression_pct']:.2f}%)",
        f"Checked: {result['checked_count']} metrics, regressions: {result['regression_count']}",
    ]
    for item in result["checks"]:
        status = "REGRESSION" if item["regressed"] else "OK"
        delta = "inf" if item["delta_pct"] is None else f"{item['delta_pct']:+.2f}%"
        lines.append(
            f"  [{status}] {item['metric']}: base={item['baseline']:.4g} "
            f"cand={item['candidate']:.4g} ({delta})"
        )
    return "\n".join(lines) + "\n"


def _make_sample_report(
    *,
    p50: float = 10.0,
    p95: float = 12.0,
    mean: float = 10.5,
    tps: float = 100.0,
    rss: float = 1000000.0,
    cold_load: float = 5.0,
    journal_write: float = 2.0,
    schema: str = SCHEMA,
) -> Dict[str, Any]:
    return {
        "schema": schema,
        "status": "ok",
        "model_label": "synthetic",
        "setup": {
            "cold_inspect_ms": 1.0,
            "cold_load_ms": cold_load,
            "lora_init_ms": 1.0,
        },
        "peak_rss_bytes": rss,
        "objectives": {
            "sft": {
                "cold_load_ms": cold_load,
                "lora_init_ms": 1.0,
                "step_ms": {"min": p50 * 0.9, "p50": p50, "p95": p95, "max": p95 * 1.1, "mean": mean},
                "tokens_per_sec": tps,
                "peak_rss_bytes": rss,
            }
        },
        "journal": {
            "checked": True,
            "ok": True,
            "write_ms": journal_write,
            "verify_load_ms": 1.0,
            "erase_ms": 0.5,
        },
    }


def _run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="localtune_bench_cmp_") as tmp:
        tmp_dir = Path(tmp)
        base_path = tmp_dir / "base.json"
        base_data = _make_sample_report()
        base_path.write_text(json.dumps(base_data), encoding="utf-8", newline="\n")

        # 1. Identical report passes.
        ok, res = compare_reports(base_data, _make_sample_report(), 15.0)
        assert ok and res["regression_count"] == 0

        # 2. Faster candidate passes.
        ok, res = compare_reports(base_data, _make_sample_report(p50=8.0, tps=125.0, rss=900000.0), 15.0)
        assert ok and res["regression_count"] == 0

        # 3. Within-budget +10% passes.
        ok, res = compare_reports(base_data, _make_sample_report(p50=11.0, tps=91.0, rss=1100000.0), 15.0)
        assert ok and res["regression_count"] == 0

        # 4. Step latency regression fails.
        ok, res = compare_reports(base_data, _make_sample_report(p50=12.5), 15.0)
        assert not ok and any(r["metric"] == "objectives.sft.step_ms.p50" for r in res["regressions"])

        # 5. Throughput drop fails.
        ok, res = compare_reports(base_data, _make_sample_report(tps=75.0), 15.0)
        assert not ok and any(r["metric"] == "objectives.sft.tokens_per_sec" for r in res["regressions"])

        # 6. Peak RSS increase fails.
        ok, res = compare_reports(base_data, _make_sample_report(rss=1250000.0), 15.0)
        assert not ok and any(r["metric"] == "peak_rss_bytes" for r in res["regressions"])

        # 7. Cold load regression fails.
        ok, res = compare_reports(base_data, _make_sample_report(cold_load=6.5), 15.0)
        assert not ok and any(r["metric"] == "setup.cold_load_ms" for r in res["regressions"])

        # 8. Journal write regression fails.
        ok, res = compare_reports(base_data, _make_sample_report(journal_write=2.5), 15.0)
        assert not ok and any(r["metric"] == "journal.write_ms" for r in res["regressions"])

        # 9. Zero baseline does not crash with ZeroDivisionError.
        zero_base = _make_sample_report(cold_load=0.0, tps=0.0)
        ok, res = compare_reports(zero_base, _make_sample_report(cold_load=0.0, tps=0.0), 15.0)
        assert ok and res["regression_count"] == 0
        ok, res = compare_reports(zero_base, _make_sample_report(cold_load=1.0, tps=0.0), 15.0)
        assert not ok

        # 10. Schema mismatch raises CompareError.
        bad_schema = _make_sample_report(schema="localtune.bench.v99")
        try:
            compare_reports(base_data, bad_schema, 15.0)
        except CompareError:
            pass
        else:
            raise AssertionError("Schema mismatch was not rejected")

        # 11. Missing objective raises CompareError.
        missing_obj = _make_sample_report()
        missing_obj["objectives"] = {"dpo": missing_obj["objectives"]["sft"]}
        try:
            compare_reports(base_data, missing_obj, 15.0)
        except CompareError:
            pass
        else:
            raise AssertionError("Missing objective was not rejected")

        # 12. File-based CLI path load check.
        cand_path = tmp_dir / "cand.json"
        cand_path.write_text(json.dumps(_make_sample_report(p50=13.0)), encoding="utf-8", newline="\n")
        ok, _ = compare_reports(_load_report(base_path), _load_report(cand_path), 15.0)
        assert not ok

    print("PASS: bench_compare self-test (12/12 checks)")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two localtune.bench.v1 JSON files for regressions."
    )
    parser.add_argument("baseline", nargs="?", type=Path, help="Baseline localtune.bench.v1 JSON file.")
    parser.add_argument("candidate", nargs="?", type=Path, help="Candidate localtune.bench.v1 JSON file.")
    parser.add_argument(
        "--max-regression-pct",
        type=float,
        default=15.0,
        help="Maximum allowed regression percentage before failing (default: 15.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON comparison output instead of text.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit tests and exit.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    if args.baseline is None or args.candidate is None:
        parser.error("baseline and candidate paths are required unless --self-test is set")

    try:
        baseline = _load_report(args.baseline)
        candidate = _load_report(args.candidate)
        within_budget, result = compare_reports(baseline, candidate, args.max_regression_pct)
    except CompareError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
    else:
        sys.stdout.write(_format_text(result))
    return 0 if within_budget else 1


if __name__ == "__main__":
    raise SystemExit(main())
