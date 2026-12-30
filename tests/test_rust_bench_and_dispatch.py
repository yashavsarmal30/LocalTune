# SPDX-License-Identifier: Apache-2.0
"""Offline parity and schema-validation suite for pure-Rust bench, matrix, and dispatch CLI.

Pure Python 3 standard library; no external packages or network access.

Usage:
    test_rust_bench_and_dispatch.py <rust_bin> <fixtures_dir> <examples_dir> <bench_compare_py>
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def require_finite_nonneg(value: Any, label: str) -> float:
    require(is_number(value), f"{label} must be numeric, got {value!r}")
    num = float(value)
    require(math.isfinite(num) and num >= 0.0, f"{label} must be finite and >= 0, got {value!r}")
    return num


def require_nonneg_int(value: Any, label: str) -> int:
    require(not isinstance(value, bool) and isinstance(value, int), f"{label} must be int, got {value!r}")
    require(value >= 0, f"{label} must be >= 0, got {value!r}")
    return value


def run_cli(exe: Path, args: list[str]) -> tuple[int, dict[str, Any], str, str]:
    proc = subprocess.run(
        [str(exe), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    payload: dict[str, Any] = {}
    if proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise AssertionError(
                f"invalid JSON from {exe.name} {args!r} (rc={proc.returncode}): "
                f"{exc}\nstdout={proc.stdout}\nstderr={proc.stderr}"
            ) from exc
        require(isinstance(parsed, dict), f"expected JSON object from {exe.name} {args!r}")
        payload = parsed
    return proc.returncode, payload, proc.stdout, proc.stderr


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    content = "\n".join(json.dumps(row, ensure_ascii=True) for row in rows) + "\n"
    path.write_text(content, encoding="utf-8", newline="\n")


def build_vocab_safe_sft_rows(vocab_path: Path) -> list[dict[str, str]]:
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    letters = [k for k in sorted(vocab.keys()) if len(k) == 1 and k.isascii() and k.isalpha()]
    require(len(letters) >= 12, f"expected >= 12 single-letter vocab tokens, got {len(letters)}")
    return [
        {
            "id": "s1",
            "group": "a",
            "prompt": letters[0] + letters[1],
            "completion": letters[2] + letters[3],
        },
        {
            "id": "s2",
            "group": "b",
            "prompt": letters[4] + letters[5],
            "completion": letters[6] + letters[7],
        },
        {
            "id": "s3",
            "group": "c",
            "prompt": letters[8] + letters[9],
            "completion": letters[10] + letters[11],
        },
    ]


def verify_capabilities(rust_bin: Path) -> None:
    rc, payload, out, err = run_cli(rust_bin, ["capabilities", "--json"])
    require(rc == 0, f"capabilities failed rc={rc} out={out} err={err}")
    require(payload.get("schema") == "localtune.cli.v1", f"unexpected capabilities schema: {payload}")
    require(payload.get("runtime") == "rust-edge", f"unexpected capabilities runtime: {payload}")
    caps = payload.get("capabilities")
    require(isinstance(caps, dict), f"missing capabilities object: {payload}")
    for key in ("benchmark", "memory_matrix", "sft_lora_gpt2_rust", "durable_resume_gpt2_rust"):
        require(caps.get(key) is True, f"capability '{key}' expected True, got {caps.get(key)!r}")


def verify_benchmark_and_compare(
    rust_bin: Path,
    gpt2_dir: Path,
    bench_compare_py: Path,
    work_dir: Path,
) -> None:
    rc, payload, out, err = run_cli(
        rust_bin,
        [
            "benchmark",
            "--model", str(gpt2_dir),
            "--seq-len", "4",
            "--lora-rank", "2",
            "--lora-alpha", "4",
            "--warmup", "1",
            "--iters", "3",
            "--check-journal",
            "--json",
        ],
    )
    require(rc == 0, f"benchmark failed rc={rc} out={out} err={err}")
    require(payload.get("schema") == "localtune.bench.v1", f"unexpected bench schema: {payload}")
    require(payload.get("status") == "ok", f"unexpected bench status: {payload}")
    require(payload.get("backend") == "rust-cpu", f"unexpected bench backend: {payload}")
    require(payload.get("family") == "gpt2", f"unexpected bench family: {payload}")
    disclaimer = payload.get("synthetic_host_disclaimer")
    require(isinstance(disclaimer, str) and bool(disclaimer.strip()), "missing synthetic_host_disclaimer")
    require(str(gpt2_dir) not in out and str(gpt2_dir) not in err, "benchmark leaked raw model path")

    cfg = payload.get("config")
    require(isinstance(cfg, dict), f"missing config object: {payload}")
    require(cfg.get("seq_len") == 4, f"seq_len mismatch: {cfg}")
    require(cfg.get("lora_rank") == 2, f"lora_rank mismatch: {cfg}")
    require(abs(require_finite_nonneg(cfg.get("lora_alpha"), "config.lora_alpha") - 4.0) <= 1e-4, "lora_alpha mismatch")
    require(cfg.get("warmup_iters") == 1, f"warmup_iters mismatch: {cfg}")
    require(cfg.get("measure_iters") == 3, f"measure_iters mismatch: {cfg}")
    require(cfg.get("check_journal") is True, f"check_journal mismatch: {cfg}")

    setup = payload.get("setup")
    require(isinstance(setup, dict), f"missing setup object: {payload}")
    for key in ("cold_inspect_ms", "cold_load_ms", "lora_init_ms"):
        require_finite_nonneg(setup.get(key), f"setup.{key}")
    require_finite_nonneg(payload.get("peak_rss_bytes"), "peak_rss_bytes")

    objectives = payload.get("objectives")
    require(isinstance(objectives, dict) and isinstance(objectives.get("sft"), dict), f"missing objectives.sft: {payload}")
    sft = objectives["sft"]
    require(sft.get("failed_iters") == 0, f"unexpected failed_iters: {sft}")
    require(sft.get("warmup_iters") == 1 and sft.get("measure_iters") == 3, f"iter count mismatch: {sft}")
    require(sft.get("tokens_per_iter") == 4, f"tokens_per_iter mismatch: {sft}")
    require(require_nonneg_int(sft.get("trainable_tensors"), "sft.trainable_tensors") > 0, "trainable_tensors <= 0")
    require(require_nonneg_int(sft.get("trainable_params"), "sft.trainable_params") > 0, "trainable_params <= 0")
    require(is_number(sft.get("final_loss")) and math.isfinite(float(sft["final_loss"])), f"non-finite final_loss: {sft}")
    for key in ("cold_load_ms", "lora_init_ms", "peak_rss_bytes", "tokens_per_sec"):
        require_finite_nonneg(sft.get(key), f"objectives.sft.{key}")

    step_ms = sft.get("step_ms")
    require(isinstance(step_ms, dict), f"missing objectives.sft.step_ms: {sft}")
    vals = {key: require_finite_nonneg(step_ms.get(key), f"objectives.sft.step_ms.{key}") for key in ("min", "p50", "p95", "max", "mean")}
    require(
        vals["min"] <= vals["p50"] <= vals["p95"] <= vals["max"],
        f"step_ms percentiles out of order: {vals}",
    )

    journal = payload.get("journal")
    require(isinstance(journal, dict), f"missing journal object: {payload}")
    require(journal.get("checked") is True and journal.get("ok") is True, f"journal check failed: {journal}")
    require(require_nonneg_int(journal.get("tensor_count"), "journal.tensor_count") > 0, "journal.tensor_count <= 0")
    require(require_nonneg_int(journal.get("state_bytes"), "journal.state_bytes") > 0, "journal.state_bytes <= 0")
    for key in ("write_ms", "verify_load_ms", "erase_ms"):
        require_finite_nonneg(journal.get(key), f"journal.{key}")

    bench_path = work_dir / "rust_bench.json"
    bench_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    cmp_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(bench_compare_py),
            str(bench_path),
            str(bench_path),
            "--max-regression-pct",
            "15.0",
            "--json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    require(
        cmp_proc.returncode == 0,
        f"bench_compare.py self-comparison failed rc={cmp_proc.returncode} out={cmp_proc.stdout} err={cmp_proc.stderr}",
    )
    cmp_payload = json.loads(cmp_proc.stdout)
    require(cmp_payload.get("schema") == "localtune.bench_compare.v1", f"unexpected bench_compare schema: {cmp_payload}")
    require(cmp_payload.get("within_budget") is True, f"bench_compare within_budget != True: {cmp_payload}")
    require(cmp_payload.get("regression_count") == 0, f"bench_compare reported regressions: {cmp_payload}")
    require(require_nonneg_int(cmp_payload.get("checked_count"), "bench_compare.checked_count") >= 10, f"too few metrics checked: {cmp_payload}")


def verify_memory_matrix(rust_bin: Path) -> None:
    valid_objectives = {"sft_lora", "dpo_lora", "kto_lora"}
    for extra_args, expected_streamed in (([], True), (["--dense"], False)):
        rc, payload, out, err = run_cli(rust_bin, ["memory-matrix", *extra_args, "--json"])
        require(rc == 0, f"memory-matrix {extra_args!r} failed rc={rc} out={out} err={err}")
        require(payload.get("schema") == "localtune.memory_matrix.v1", f"unexpected matrix schema: {payload}")
        disclaimer = payload.get("synthetic_model_disclaimer")
        require(isinstance(disclaimer, str) and bool(disclaimer.strip()), "missing synthetic_model_disclaimer")
        require(
            payload.get("streamed") is expected_streamed,
            f"memory-matrix {extra_args!r} streamed expected {expected_streamed}, got {payload.get('streamed')!r}",
        )
        rows = payload.get("rows")
        require(isinstance(rows, list) and len(rows) >= 12, f"memory-matrix {extra_args!r} expected >= 12 rows, got {rows!r}")
        seen_objectives: set[str] = set()
        for idx, row in enumerate(rows):
            require(isinstance(row, dict), f"matrix row {idx} not an object")
            for key in ("tier", "family", "limiting_resource"):
                val = row.get(key)
                require(isinstance(val, str) and bool(val.strip()), f"matrix row {idx} missing '{key}'")
            obj = row.get("objective")
            require(obj in valid_objectives, f"matrix row {idx} invalid objective: {obj!r}")
            seen_objectives.add(obj)
            require(isinstance(row.get("admitted"), bool), f"matrix row {idx} admitted not bool")
            require_nonneg_int(row.get("predicted_peak_bytes"), f"matrix row {idx} predicted_peak_bytes")
            require_nonneg_int(row.get("checkpoint_disk_bytes"), f"matrix row {idx} checkpoint_disk_bytes")
        require(seen_objectives == valid_objectives, f"matrix missing objectives: {seen_objectives!r}")


def verify_low_memory_train_refusal(
    rust_bin: Path,
    gpt2_dir: Path,
    examples_dir: Path,
    work_dir: Path,
) -> None:
    sft_cfg = examples_dir / "sft.json"
    require(sft_cfg.is_file(), f"missing example config: {sft_cfg}")
    sft_data = work_dir / "vocab_safe_sft.jsonl"
    write_jsonl(sft_data, build_vocab_safe_sft_rows(gpt2_dir / "vocab.json"))
    job_dir = work_dir / "refused_low_mem_job"
    require(not job_dir.exists(), f"unexpected pre-existing job dir: {job_dir}")

    rc, payload, out, err = run_cli(
        rust_bin,
        [
            "train",
            "--model", str(gpt2_dir),
            "--config", str(sft_cfg),
            "--data", str(sft_data),
            "--job", str(job_dir),
            "--max-updates", "2",
            "--available-memory-bytes", "1024",
            "--available-disk-bytes", "1073741824",
            "--json",
        ],
    )
    require(rc == 4, f"expected low-memory train refusal rc=4, got {rc} out={out} err={err}")
    require(payload.get("status") == "error" and payload.get("exit_code") == 4, f"unexpected refusal payload: {payload}")
    require(not job_dir.exists(), f"low-memory refusal created job directory: {job_dir}")
    for label, sensitive in (("job_dir", str(job_dir)), ("model_dir", str(gpt2_dir)), ("data_path", str(sft_data))):
        require(
            sensitive not in out and sensitive not in err,
            f"low-memory refusal leaked raw {label}",
        )


def verify_canary_free_errors(rust_bin: Path, work_dir: Path) -> None:
    canary = "SECRET_CANARY_BENCH_987654321"

    # 1. Invalid / missing path carrying a canary token.
    missing_model = work_dir / f"missing_model_{canary}"
    for verb in ("inspect", "benchmark"):
        rc, payload, out, err = run_cli(rust_bin, [verb, "--model", str(missing_model), "--json"])
        require(rc != 0 and payload.get("status") == "error", f"{verb} missing model rc={rc} payload={payload}")
        require(canary not in out and canary not in err, f"{verb} missing model leaked canary")
        require(str(missing_model) not in out and str(missing_model) not in err, f"{verb} missing model leaked raw path")

    # 2. Malformed config.json carrying a canary token.
    bad_model = work_dir / "canary_bench_model"
    bad_model.mkdir(parents=True, exist_ok=True)
    (bad_model / "config.json").write_text(f'{{"model_type":"{canary}"}}\n', encoding="utf-8", newline="\n")
    rc, payload, out, err = run_cli(rust_bin, ["benchmark", "--model", str(bad_model), "--json"])
    require(rc != 0 and payload.get("status") == "error", f"benchmark bad config rc={rc} payload={payload}")
    require(canary not in out and canary not in err, "benchmark bad config leaked canary")
    require(str(bad_model) not in out and str(bad_model) not in err, "benchmark bad config leaked raw path")

    # 3. Invalid flag syntax and invalid numeric option value carrying a canary token.
    rc, payload, out, err = run_cli(rust_bin, ["benchmark", "--bogus-flag", "--json"])
    require(rc == 2 and payload.get("status") == "error", f"benchmark bogus flag rc={rc} payload={payload}")
    combined = (out + "\n" + err).lower()
    require("panicked" not in combined and "traceback" not in combined, "bogus flag leaked panic/traceback")

    rc, payload, out, err = run_cli(rust_bin, ["train", "--available-memory-bytes", canary, "--json"])
    require(rc == 2 and payload.get("status") == "error", f"invalid flag value rc={rc} payload={payload}")
    require(canary not in out and canary not in err, "invalid flag value leaked canary")


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        print(
            "usage: test_rust_bench_and_dispatch.py <rust_bin> <fixtures_dir> <examples_dir> <bench_compare_py>",
            file=sys.stderr,
        )
        return 2
    rust_bin = Path(argv[1])
    fixtures_dir = Path(argv[2])
    examples_dir = Path(argv[3])
    bench_compare_py = Path(argv[4])

    for label, path in (
        ("rust_bin", rust_bin),
        ("fixtures_dir", fixtures_dir),
        ("examples_dir", examples_dir),
        ("bench_compare_py", bench_compare_py),
    ):
        require(path.exists(), f"missing {label}: {path}")

    gpt2_dir = fixtures_dir / "gpt2"
    require(gpt2_dir.is_dir(), f"missing gpt2 fixture directory: {gpt2_dir}")

    verify_capabilities(rust_bin)
    verify_memory_matrix(rust_bin)

    work_dir = Path(tempfile.mkdtemp(prefix="localtune_rust_bench_"))
    try:
        verify_benchmark_and_compare(rust_bin, gpt2_dir, bench_compare_py, work_dir)
        verify_low_memory_train_refusal(rust_bin, gpt2_dir, examples_dir, work_dir)
        verify_canary_free_errors(rust_bin, work_dir)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    print(
        "PASS: test_rust_bench_and_dispatch (capabilities, benchmark localtune.bench.v1 + journal, "
        "bench_compare.py self-check, memory-matrix streamed/dense, low-memory exit 4 refusal, canary-free errors)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
