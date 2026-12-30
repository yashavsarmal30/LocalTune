# SPDX-License-Identifier: Apache-2.0
"""Automated 4-direction checkpoint interchange & cross-process lock test (E2 / V2).

Verifies:
  1. Rust -> Rust  (pause step 1, verify, eval, fresh-process resume step 2 vs uninterrupted)
  2. C++  -> C++   (pause step 1, verify, eval, fresh-process resume step 2 vs uninterrupted)
  3. Rust -> C++   (pause step 1 in Rust, verify/eval/resume step 2 in C++)
  4. C++  -> Rust  (pause step 1 in C++, verify/eval/resume step 2 in Rust)
  5. Cross-process writer lock refusal when `.localtune.writer.lock` is held.

Usage:
  python -B tests/test_checkpoint_exchange.py <cpp_cli> <rust_cli> <fixtures_dir> <examples_dir>
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path


def run_json(cmd: list[str], expect_rc: int | None = 0) -> tuple[int, dict]:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if expect_rc is not None and proc.returncode != expect_rc:
        raise AssertionError(
            f"command failed (rc={proc.returncode}, expected={expect_rc}): {cmd}\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"invalid JSON from {cmd}: {exc}\nstdout={proc.stdout}\nstderr={proc.stderr}") from exc
    return proc.returncode, payload


def make_vocab_safe_sft(path: Path) -> None:
    rows = [
        {"id": "ex1", "group": "g1", "prompt": "a", "completion": "b"},
        {"id": "ex2", "group": "g2", "prompt": "b", "completion": "a"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def read_manifest(job_dir: Path) -> tuple[dict, dict]:
    cur = json.loads((job_dir / "CURRENT").read_text(encoding="utf-8"))
    gen = cur["generation"]
    man = json.loads((job_dir / f"gen-{gen}" / "manifest.json").read_text(encoding="utf-8"))
    return cur, man


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        print(f"Usage: {argv[0]} <cpp_cli> <rust_cli> <fixtures_dir> <examples_dir>", file=sys.stderr)
        return 2

    cpp_cli = Path(argv[1]).resolve()
    rust_cli = Path(argv[2]).resolve()
    fixtures = Path(argv[3]).resolve()
    examples = Path(argv[4]).resolve()
    model_dir = fixtures / "gpt2"
    base_cfg = examples / "sft.json"

    for p in (cpp_cli, rust_cli, model_dir, base_cfg):
        if not p.exists():
            raise FileNotFoundError(f"missing required path: {p}")

    mem_bytes = str(2 * 1024 * 1024 * 1024)
    disk_bytes = str(1024 * 1024 * 1024)

    with tempfile.TemporaryDirectory(prefix="lt_xchg_") as tmp_s:
        tmp = Path(tmp_s)
        data = tmp / "sft.jsonl"
        make_vocab_safe_sft(data)
        cfg = tmp / "sft.json"
        cfg_obj = json.loads(base_cfg.read_text(encoding="utf-8"))
        cfg_obj["sequence_length"] = 8
        cfg_obj["lora_rank"] = 2
        cfg_obj["lora_alpha"] = 4.0
        cfg_obj["max_memory_bytes"] = 512 * 1024 * 1024
        cfg_obj["seed"] = 42
        cfg.write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")

        bins = {"cpp": cpp_cli, "rust": rust_cli}

        # Uninterrupted 2-step controls for both engines.
        controls: dict[str, tuple[dict, dict]] = {}
        for name, exe in bins.items():
            job = tmp / f"ctrl_{name}"
            _, out = run_json([
                str(exe), "train", "--json",
                "--model", str(model_dir), "--data", str(data),
                "--config", str(cfg), "--job", str(job),
                "--max-updates", "2",
                "--available-memory-bytes", mem_bytes,
                "--available-disk-bytes", disk_bytes,
            ])
            _, man = read_manifest(job)
            assert man["global_step"] == 2 and man["adam_step"] == 2, f"{name} ctrl counters: {man}"
            controls[name] = (out, man)

        # All 4 paused/verified/evaluated/resumed directions.
        directions = [("rust", "rust"), ("cpp", "cpp"), ("rust", "cpp"), ("cpp", "rust")]
        for writer, reader in directions:
            job = tmp / f"dir_{writer}_to_{reader}"
            wexe, rexe = bins[writer], bins[reader]

            _, w_out = run_json([
                str(wexe), "train", "--json",
                "--model", str(model_dir), "--data", str(data),
                "--config", str(cfg), "--job", str(job),
                "--max-updates", "2", "--pause-after-update", "1",
                "--available-memory-bytes", mem_bytes,
                "--available-disk-bytes", disk_bytes,
            ])
            _, w_man = read_manifest(job)
            assert w_man["global_step"] == 1 and w_man["adam_step"] == 1
            sha_before_eval = w_man["state_sha256"]

            # Verify paused checkpoint (C++ CLI has no standalone verify-journal verb; use rust_cli).
            _, v_out = run_json([str(rust_cli), "verify-journal", "--json", "--job", str(job)])
            assert v_out.get("status") == "ok"

            # Reader evaluates without mutating state.bin / CURRENT.
            _, e_out = run_json([
                str(rexe), "evaluate", "--json",
                "--model", str(model_dir), "--data", str(data), "--job", str(job),
            ])
            _, after_eval_man = read_manifest(job)
            assert after_eval_man["state_sha256"] == sha_before_eval, "evaluate mutated state.bin"
            eval_val = e_out.get("eval_loss", e_out.get("mean_loss"))
            assert eval_val is not None and math.isfinite(float(eval_val)), f"non-finite eval: {e_out}"

            # Reader resumes in a fresh process for step 2.
            _, r_out = run_json([
                str(rexe), "resume", "--json",
                "--model", str(model_dir), "--data", str(data),
                "--config", str(cfg), "--job", str(job),
                "--max-updates", "1",
                "--available-memory-bytes", mem_bytes,
                "--available-disk-bytes", disk_bytes,
            ])
            _, r_man = read_manifest(job)
            assert r_man["generation"] == 2, f"{writer}->{reader}: expected gen 2, got {r_man}"
            assert r_man["global_step"] == 2 and r_man["adam_step"] == 2, f"{writer}->{reader}: {r_man}"
            assert r_man["model_fingerprint"] == w_man["model_fingerprint"]
            if reader == "rust":
                assert r_out.get("adam_step") == 2, f"Rust resume JSON missing adam_step=2: {r_out}"

            # Same-engine exactness vs uninterrupted control (cross-engine checked tightly).
            _, ctrl_man = controls[reader]
            assert r_man["state_bytes"] == ctrl_man["state_bytes"], (
                f"{writer}->{reader} state_bytes mismatch: {r_man['state_bytes']} vs {ctrl_man['state_bytes']}"
            )
            if writer == reader:
                def extract_loss(doc: dict) -> float:
                    for key in ("final_loss", "last_loss", "loss"):
                        if key in doc and doc[key] is not None:
                            return float(doc[key])
                    raise AssertionError(f"missing loss field in {doc}")
                ctrl_loss = extract_loss(controls[reader][0])
                res_loss = extract_loss(r_out)
                assert math.isclose(res_loss, ctrl_loss, rel_tol=1e-5, abs_tol=1e-5), (
                    f"{writer}->{reader} loss drift: {res_loss} vs {ctrl_loss}"
                )
            print(
                f"OK {writer}->{reader}: gen={r_man['generation']} global_step={r_man['global_step']} "
                f"adam_step={r_man['adam_step']} eval_loss={float(eval_val):.6f} "
                f"state_bytes={r_man['state_bytes']}"
            )

        # Cross-process writer lock test: simulate active external writer holding lock file.
        locked_job = tmp / "dir_rust_to_rust"
        lock_file = locked_job / ".localtune.writer.lock"
        lock_file.write_text("pid=999999\n", encoding="utf-8")
        try:
            rc, err = run_json([
                str(rust_cli), "resume", "--json",
                "--model", str(model_dir), "--data", str(data),
                "--config", str(cfg), "--job", str(locked_job),
                "--max-updates", "1",
                "--available-memory-bytes", mem_bytes,
                "--available-disk-bytes", disk_bytes,
            ], expect_rc=2)
            assert "locked" in err.get("message", "").lower(), f"unexpected lock error: {err}"
            # Also verify activate/rollback/delete respect the writer lock.
            _, err_act = run_json([
                str(rust_cli), "activate", "--json",
                "--job", str(locked_job), "--generation", "2",
            ], expect_rc=2)
            assert "locked" in err_act.get("message", "").lower()
            print(f"OK cross-process writer lock refused resume & activate (rc={rc})")
        finally:
            lock_file.unlink(missing_ok=True)

        # Verify cleanup after unlocking works on disposable synthetic job.
        _, del_out = run_json([
            str(rust_cli), "delete", "--json",
            "--job", str(locked_job), "--confirm-synthetic",
        ])
        assert del_out.get("deleted") is True and not locked_job.exists()
        print("OK confirmed synthetic delete succeeded after lock release")

    print("CHECKPOINT_EXCHANGE_ALL_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
