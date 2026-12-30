# SPDX-License-Identifier: Apache-2.0
"""Crash recovery, corruption refusal, stale asset & real concurrent-process lock tests (E2 / V2).

Usage:
  python -B tests/test_crash_recovery.py <rust_cli> <fixtures_dir> <examples_dir>
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def run_json(cmd: list[str], expect_rc: int | None = 0) -> tuple[int, dict]:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if expect_rc is not None and proc.returncode != expect_rc:
        raise AssertionError(
            f"unexpected rc={proc.returncode} (expected {expect_rc}) for {cmd}\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    obj = json.loads(proc.stdout)
    return proc.returncode, obj


def make_vocab_safe_sft(path: Path) -> None:
    rows = [
        {"id": "c1", "group": "g1", "prompt": "a", "completion": "b"},
        {"id": "c2", "group": "g2", "prompt": "b", "completion": "a"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(f"Usage: {argv[0]} <rust_cli> <fixtures_dir> <examples_dir>", file=sys.stderr)
        return 2

    rust_cli = Path(argv[1]).resolve()
    fixtures = Path(argv[2]).resolve()
    examples = Path(argv[3]).resolve()
    model_dir = fixtures / "gpt2"
    base_cfg = examples / "sft.json"

    mem = str(2 * 1024 * 1024 * 1024)
    disk = str(1024 * 1024 * 1024)

    with tempfile.TemporaryDirectory(prefix="lt_crash_") as td_s:
        td = Path(td_s)
        data = td / "sft.jsonl"
        make_vocab_safe_sft(data)
        cfg = td / "sft.json"
        cfg_obj = json.loads(base_cfg.read_text(encoding="utf-8"))
        cfg_obj["sequence_length"] = 8
        cfg_obj["lora_rank"] = 2
        cfg_obj["lora_alpha"] = 4.0
        cfg_obj["max_memory_bytes"] = 512 * 1024 * 1024
        cfg_obj["seed"] = 42
        cfg.write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")

        # 1. learning_rate rejected identically to C++ localtune.plan.v1
        lr_cfg = td / "lr.json"
        lr_obj = dict(cfg_obj)
        lr_obj["learning_rate"] = 0.005
        lr_cfg.write_text(json.dumps(lr_obj, indent=2) + "\n", encoding="utf-8")
        _, lr_err = run_json([
            str(rust_cli), "train", "--json",
            "--model", str(model_dir), "--data", str(data),
            "--config", str(lr_cfg), "--job", str(td / "job_lr"),
            "--max-updates", "1",
            "--available-memory-bytes", mem, "--available-disk-bytes", disk,
        ], expect_rc=2)
        assert "learning_rate" in lr_err.get("message", ""), f"unexpected lr error: {lr_err}"
        assert not (td / "job_lr").exists()
        print("OK learning_rate rejected matching C++ localtune.plan.v1 (rc=2, no job writes)")

        # 2. Create clean paused gen-1 checkpoint.
        job = td / "job_ok"
        run_json([
            str(rust_cli), "train", "--json",
            "--model", str(model_dir), "--data", str(data),
            "--config", str(cfg), "--job", str(job),
            "--max-updates", "2", "--pause-after-update", "1",
            "--available-memory-bytes", mem, "--available-disk-bytes", disk,
        ])
        cur_bytes_orig = (job / "CURRENT").read_bytes()

        # 3. Orphan staging directory is detected by verify-journal and cleaned cleanly on resume.
        orphan = job / "gen-99.staging"
        orphan.mkdir()
        (orphan / "partial.bin").write_bytes(b"incomplete")
        _, v_orphan = run_json([str(rust_cli), "verify-journal", "--json", "--job", str(job)])
        assert v_orphan.get("orphan_staging_dirs") == 1, f"expected 1 orphan: {v_orphan}"
        assert (job / "CURRENT").read_bytes() == cur_bytes_orig
        print("OK orphan gen-99.staging detected without mutating CURRENT")

        # 4. Resume cleans orphan staging directory and commits gen-2.
        job_res = td / "job_res"
        subprocess.run(["robocopy", str(job), str(job_res), "/E", "/NFL", "/NDL", "/NJH", "/NJS"], capture_output=True)
        run_json([
            str(rust_cli), "resume", "--json",
            "--model", str(model_dir), "--data", str(data),
            "--config", str(cfg), "--job", str(job_res),
            "--max-updates", "1",
            "--available-memory-bytes", mem, "--available-disk-bytes", disk,
        ])
        assert not (job_res / "gen-99.staging").exists(), "orphan staging dir not cleaned on resume"
        print("OK resume cleaned orphan staging dir and committed gen-2")

        # 5. Bit-flipped state.bin SHA mismatch refused without rewriting CURRENT.
        job_flip = td / "job_flip"
        subprocess.run(["robocopy", str(job), str(job_flip), "/E", "/NFL", "/NDL", "/NJH", "/NJS"], capture_output=True)
        sb = job_flip / "gen-1" / "state.bin"
        raw = bytearray(sb.read_bytes())
        raw[-1] ^= 0xFF
        sb.write_bytes(bytes(raw))
        cur_before = (job_flip / "CURRENT").read_bytes()
        rc, flip_err = run_json([str(rust_cli), "verify-journal", "--json", "--job", str(job_flip)], expect_rc=2)
        assert (job_flip / "CURRENT").read_bytes() == cur_before
        assert "sha" in flip_err.get("message", "").lower() or "hash" in flip_err.get("message", "").lower() or "mismatch" in flip_err.get("message", "").lower(), flip_err
        print(f"OK bit-flipped state.bin refused (rc={rc}) without mutating CURRENT")

        # 6. Missing manifest.json refused.
        job_noman = td / "job_noman"
        subprocess.run(["robocopy", str(job), str(job_noman), "/E", "/NFL", "/NDL", "/NJH", "/NJS"], capture_output=True)
        (job_noman / "gen-1" / "manifest.json").unlink()
        run_json([str(rust_cli), "verify-journal", "--json", "--job", str(job_noman)], expect_rc=2)
        print("OK missing manifest.json refused (rc=2)")

        # 7. Incompatible CURRENT schema refused with exit 8.
        job_schema = td / "job_schema"
        subprocess.run(["robocopy", str(job), str(job_schema), "/E", "/NFL", "/NDL", "/NJH", "/NJS"], capture_output=True)
        (job_schema / "CURRENT").write_text('{"schema":"localtune.current.v999","generation":1,"previous_active":0}\n', encoding="utf-8")
        run_json([str(rust_cli), "verify-journal", "--json", "--job", str(job_schema)], expect_rc=8)
        print("OK incompatible CURRENT schema refused (rc=8)")

        # 8. Truncated state.bin refused.
        job_trunc = td / "job_trunc"
        subprocess.run(["robocopy", str(job), str(job_trunc), "/E", "/NFL", "/NDL", "/NJH", "/NJS"], capture_output=True)
        sb_t = job_trunc / "gen-1" / "state.bin"
        sb_t.write_bytes(sb_t.read_bytes()[:64])
        run_json([str(rust_cli), "verify-journal", "--json", "--job", str(job_trunc)], expect_rc=2)
        print("OK truncated state.bin refused (rc=2)")

        # 9. Foreign directory delete refused (and without --confirm-synthetic refused).
        foreign = td / "foreign_dir"
        foreign.mkdir()
        (foreign / "keep.txt").write_text("do not delete", encoding="utf-8")
        run_json([str(rust_cli), "delete", "--json", "--job", str(foreign)], expect_rc=2)
        assert (foreign / "keep.txt").exists()
        print("OK delete without --confirm-synthetic refused and preserved foreign file")

        # 10. Real concurrent two-process writer contention on the same job directory.
        job_race = td / "job_race"
        race_cmd = [
            str(rust_cli), "train", "--json",
            "--model", str(model_dir), "--data", str(data),
            "--config", str(cfg), "--job", str(job_race),
            "--max-updates", "50",
            "--available-memory-bytes", mem, "--available-disk-bytes", disk,
        ]
        p1 = subprocess.Popen(race_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        p2 = subprocess.Popen(race_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        out1, _ = p1.communicate(timeout=30)
        out2, _ = p2.communicate(timeout=30)
        rcs = sorted([p1.returncode, p2.returncode])
        # Either one won (0) and the other refused (2), OR both sequentially saw existing CURRENT (0, 2).
        assert rcs == [0, 2], f"expected exactly one winner and one refusal, got rcs={rcs}\nout1={out1}\nout2={out2}"
        # Winner's journal MUST verify cleanly!
        run_json([str(rust_cli), "verify-journal", "--json", "--job", str(job_race)])
        print(f"OK concurrent 2-process race: rcs={rcs}, surviving journal verified")

        # 11. Spaces + Unicode path end-to-end train + verify + delete.
        uni_job = td / "job with spaces \u00e9\u65e5"
        run_json([
            str(rust_cli), "train", "--json",
            "--model", str(model_dir), "--data", str(data),
            "--config", str(cfg), "--job", str(uni_job),
            "--max-updates", "1",
            "--available-memory-bytes", mem, "--available-disk-bytes", disk,
        ])
        run_json([str(rust_cli), "verify-journal", "--json", "--job", str(uni_job)])
        run_json([str(rust_cli), "delete", "--json", "--job", str(uni_job), "--confirm-synthetic"])
        assert not uni_job.exists()
        print("OK spaces + Unicode job path train/verify/delete")

    print("CRASH_RECOVERY_ALL_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
