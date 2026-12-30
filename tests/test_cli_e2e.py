# SPDX-License-Identifier: Apache-2.0
"""End-to-end CLI verification for LocalTune (offline, synthetic fixtures).

Verifies:
- version, capabilities, inspect (valid, malformed, bogus flag JSON)
- plan admission (exit 0) and no-load budget refusal (exit 4)
- SFT, DPO, and KTO LoRA train -> pause -> exact resume parity (bit-identical state.bin!)
- evaluate, activate, rollback, delete (refuses without --confirm-synthetic, succeeds with it)
- benchmark JSON output
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def run_cli(cli: Path, args: list[str]) -> tuple[int, dict, str, str]:
    proc = subprocess.run(
        [str(cli), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    payload: dict = {}
    if proc.stdout.strip():
        payload = json.loads(proc.stdout)
    return proc.returncode, payload, proc.stdout, proc.stderr


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n",
        encoding="utf-8",
    )


def verify_objective(
    cli: Path,
    gpt2_dir: Path,
    config_path: Path,
    data_path: Path,
    work_dir: Path,
    objective: str,
) -> None:
    # 1. Uninterrupted 2-update run.
    j_full = work_dir / f"{objective}_full"
    rc, full, out, err = run_cli(
        cli,
        [
            "train",
            "--model", str(gpt2_dir),
            "--config", str(config_path),
            "--data", str(data_path),
            "--job", str(j_full),
            "--max-updates", "2",
            "--json",
        ],
    )
    require(rc == 0, f"{objective} full train failed rc={rc} out={out} err={err}")
    require(full["objective"] == objective, f"{objective} objective mismatch")
    require(full["global_step"] == 2 and full["adam_step"] == 2, f"{objective} step mismatch: {full}")
    require(full["state"] == "candidate", f"{objective} expected candidate state: {full}")
    require(math.isfinite(full["last_loss"]), f"{objective} non-finite loss")

    # 2. Interrupted run: pause after update 1, verify manifest lifecycle == "paused".
    j_res = work_dir / f"{objective}_resume"
    rc, paused, out, err = run_cli(
        cli,
        [
            "train",
            "--model", str(gpt2_dir),
            "--config", str(config_path),
            "--data", str(data_path),
            "--job", str(j_res),
            "--max-updates", "2",
            "--pause-after-update", "1",
            "--json",
        ],
    )
    require(rc == 0, f"{objective} paused train failed rc={rc} out={out} err={err}")
    require(paused["state"] == "paused" and paused["global_step"] == 1, f"{objective} pause state mismatch: {paused}")
    p_manifest = json.loads((j_res / "gen-1" / "manifest.json").read_text(encoding="utf-8"))
    require(p_manifest["lifecycle"] == "paused", f"{objective} manifest lifecycle != paused: {p_manifest}")

    # 3. Resume for 1 remaining update; state.bin must be BIT-IDENTICAL to uninterrupted run!
    rc, resumed, out, err = run_cli(
        cli,
        [
            "resume",
            "--model", str(gpt2_dir),
            "--config", str(config_path),
            "--data", str(data_path),
            "--job", str(j_res),
            "--max-updates", "1",
            "--json",
        ],
    )
    require(rc == 0, f"{objective} resume failed rc={rc} out={out} err={err}")
    require(resumed["resumed"] is True and resumed["generation"] == 2, f"{objective} resume metadata mismatch: {resumed}")
    require(resumed["global_step"] == 2 and resumed["adam_step"] == 2, f"{objective} resume step mismatch: {resumed}")
    require(resumed["sampler_cursor"] == full["sampler_cursor"], f"{objective} cursor mismatch")
    require(
        abs(resumed["last_loss"] - full["last_loss"]) <= 1e-6,
        f"{objective} loss mismatch full={full['last_loss']} resumed={resumed['last_loss']}",
    )
    h_full = sha256_file(j_full / "gen-1" / "state.bin")
    h_res = sha256_file(j_res / "gen-2" / "state.bin")
    require(h_full == h_res, f"{objective} state.bin hash mismatch full={h_full} resumed={h_res}")

    # 4. Activate gen 2 (records previous_active=1), then rollback to gen 1.
    rc, act, out, err = run_cli(
        cli, ["activate", "--job", str(j_res), "--generation", "2", "--json"]
    )
    require(rc == 0 and act["generation"] == 2 and act["previous_active"] == 1,
            f"{objective} activate failed rc={rc} out={out} err={err}")

    rc, rb, out, err = run_cli(cli, ["rollback", "--job", str(j_res), "--json"])
    require(rc == 0 and rb["generation"] == 1, f"{objective} rollback failed rc={rc} out={out} err={err}")

    # 5. Delete guard: must refuse without --confirm-synthetic, succeed with it.
    rc, del_ref, _, _ = run_cli(cli, ["delete", "--job", str(j_res), "--json"])
    require(rc == 2 and del_ref.get("status") == "error" and j_res.exists(),
            f"{objective} delete guard failed rc={rc}")
    rc, del_ok, out, err = run_cli(
        cli, ["delete", "--job", str(j_res), "--confirm-synthetic", "--json"]
    )
    require(rc == 0 and del_ok.get("deleted") is True and not j_res.exists(),
            f"{objective} delete failed rc={rc} out={out} err={err}")

    # Cleanup full job only after optional SFT evaluate check below.
    if objective != "sft_lora":
        rc, _, _, _ = run_cli(
            cli, ["delete", "--job", str(j_full), "--confirm-synthetic", "--json"]
        )
        require(rc == 0, f"{objective} full cleanup failed")


def main(argv: list[str]) -> int:
    if len(argv) < 5:
        print("usage: test_cli_e2e.py <cli> <gpt2_fixture> <bad_index_fixture> <examples_dir>", file=sys.stderr)
        return 2
    cli = Path(argv[1])
    gpt2_dir = Path(argv[2])
    bad_dir = Path(argv[3])
    examples_dir = Path(argv[4])

    # Help, version, capabilities, inspect checks.
    rc, hlp, _, _ = run_cli(cli, ["help", "--json"])
    require(rc == 0 and "inspect-data" in hlp.get("verbs", []), f"help failed rc={rc}")

    rc, ver, _, _ = run_cli(cli, ["version", "--json"])
    require(rc == 0 and ver["abi_version"] == 1, f"version failed rc={rc}")

    rc, caps, _, _ = run_cli(cli, ["capabilities", "--json"])
    require(rc == 0 and caps["capabilities"]["inspect"] is True, f"capabilities failed rc={rc}")

    rc, insp, _, _ = run_cli(cli, ["inspect", "--model", str(gpt2_dir), "--json"])
    require(rc == 0 and insp["family"] == "gpt2", f"inspect failed rc={rc}")

    rc, bad, _, _ = run_cli(cli, ["inspect", "--model", str(bad_dir), "--json"])
    require(rc in (2, 5) and bad["status"] == "error", f"bad inspect rc={rc}")
    require(str(bad_dir) not in json.dumps(bad), "bad inspect leaked raw path")

    rc, bogus, _, _ = run_cli(cli, ["inspect", "--bogus-flag", "--json"])
    require(rc == 2 and bogus["status"] == "error", f"bogus flag rc={rc}")

    # Plan admission (exit 0) and budget refusal (exit 4).
    sft_cfg = examples_dir / "sft.json"
    dpo_cfg = examples_dir / "dpo.json"
    kto_cfg = examples_dir / "kto.json"

    rc, plan_ok, out, err = run_cli(
        cli, ["plan", "--model", str(gpt2_dir), "--config", str(sft_cfg), "--json"]
    )
    require(rc == 0 and plan_ok["admitted"] is True, f"plan failed rc={rc} out={out} err={err}")

    rc, plan_ref, out, err = run_cli(
        cli,
        [
            "plan",
            "--model", str(gpt2_dir),
            "--config", str(sft_cfg),
            "--available-memory-bytes", "1024",
            "--json",
        ],
    )
    require(rc == 4 and plan_ref["admitted"] is False and plan_ref["limiting_resource"],
            f"plan refusal failed rc={rc} out={out} err={err}")

    work = Path(tempfile.mkdtemp(prefix="localtune_cli_e2e_"))
    try:
        # Synthetic datasets using only tokens present in the 64-token GPT-2 fixture vocab.
        sft_data = work / "sft.jsonl"
        dpo_data = work / "dpo.jsonl"
        kto_data = work / "kto.jsonl"
        write_jsonl(sft_data, [
            {"id": "s1", "group": "a", "prompt": "AB", "completion": "CD"},
            {"id": "s2", "group": "b", "prompt": "EF", "completion": "GH"},
            {"id": "s3", "group": "c", "prompt": "IJ", "completion": "KL"},
        ])
        write_jsonl(dpo_data, [
            {"id": "d1", "group": "d", "prompt": "AB", "chosen": "CD", "rejected": "EF"},
            {"id": "d2", "group": "e", "prompt": "GH", "chosen": "IJ", "rejected": "KL"},
        ])
        write_jsonl(kto_data, [
            {"id": "k1", "group": "g", "prompt": "AB", "completion": "CD", "desirable": True},
            {"id": "k2", "group": "h", "prompt": "EF", "completion": "GH", "desirable": False},
            {"id": "k3", "group": "i", "prompt": "IJ", "completion": "KL", "desirable": True},
        ])

        # inspect-data validation (valid SFT/DPO/KTO + malformed canary-free rejection).
        for obj, dpath, expected_rows in (
            ("sft", sft_data, 3),
            ("dpo", dpo_data, 2),
            ("kto", kto_data, 3),
        ):
            rc, id_ok, out, err = run_cli(
                cli, ["inspect-data", "--data", str(dpath), "--objective", obj, "--json"]
            )
            require(
                rc == 0 and id_ok.get("rows") == expected_rows and id_ok.get("utf8_valid") is True,
                f"inspect-data {obj} failed rc={rc} out={out} err={err}",
            )

        bad_dup = work / "bad_dup.jsonl"
        canary = "SECRET_CANARY_TOKEN_98765"
        bad_dup.write_text(
            f'{{"id":"x","id":"y","group":"g","prompt":"{canary}","completion":"ok"}}\n',
            encoding="utf-8",
        )
        rc, id_dup, out, _ = run_cli(
            cli, ["inspect-data", "--data", str(bad_dup), "--objective", "sft", "--json"]
        )
        require(rc == 2 and id_dup.get("status") == "error", f"inspect-data dup failed rc={rc}")
        require(canary not in out and str(bad_dup) not in out, "inspect-data leaked canary/path")

        bad_utf8 = work / "bad_utf8.jsonl"
        bad_utf8.write_bytes(b'{"id":"x","group":"g","prompt":"\xff","completion":"ok"}\n')
        rc, id_u8, _, _ = run_cli(
            cli, ["inspect-data", "--data", str(bad_utf8), "--objective", "sft", "--json"]
        )
        require(rc == 2 and id_u8.get("status") == "error", f"inspect-data bad utf8 rc={rc}")

        bad_nested = work / "bad_nested.jsonl"
        bad_nested.write_text(
            '{"id":"x","group":"g","prompt":{"nested":1},"completion":"ok"}\n',
            encoding="utf-8",
        )
        rc, id_nest, _, _ = run_cli(
            cli, ["inspect-data", "--data", str(bad_nested), "--objective", "sft", "--json"]
        )
        require(rc == 2 and id_nest.get("status") == "error", f"inspect-data nested rc={rc}")

        # Budget refusal on train must happen before creating job generation.
        j_refused = work / "refused_job"
        rc, tref, _, _ = run_cli(
            cli,
            [
                "train",
                "--model", str(gpt2_dir),
                "--config", str(sft_cfg),
                "--data", str(sft_data),
                "--job", str(j_refused),
                "--available-memory-bytes", "1024",
                "--json",
            ],
        )
        require(rc == 4 and tref["status"] == "error" and not (j_refused / "gen-1").exists(),
                f"train budget refusal failed rc={rc}")

        # Full SFT/DPO/KTO pause/exact-resume/activate/rollback/delete checks.
        verify_objective(cli, gpt2_dir, sft_cfg, sft_data, work, "sft_lora")
        verify_objective(cli, gpt2_dir, dpo_cfg, dpo_data, work, "dpo_lora")
        verify_objective(cli, gpt2_dir, kto_cfg, kto_data, work, "kto_lora")

        # Evaluate SFT full job then delete.
        j_sft = work / "sft_lora_full"
        rc, ev, out, err = run_cli(
            cli,
            [
                "evaluate",
                "--model", str(gpt2_dir),
                "--data", str(sft_data),
                "--job", str(j_sft),
                "--split", "validation",
                "--json",
            ],
        )
        require(rc == 0 and ev["examples"] == 3 and math.isfinite(ev["mean_loss"]),
                f"evaluate failed rc={rc} out={out} err={err}")
        rc, _, _, _ = run_cli(
            cli, ["delete", "--job", str(j_sft), "--confirm-synthetic", "--json"]
        )
        require(rc == 0, "sft full cleanup failed")

        # Benchmark JSON output.
        rc, bm, out, err = run_cli(
            cli, ["benchmark", "--model", str(gpt2_dir), "--config", str(sft_cfg), "--json"]
        )
        require(rc == 0 and bm["cold_load_ms"] >= 0.0 and bm["single_step_ms"] >= 0.0,
                f"benchmark failed rc={rc} out={out} err={err}")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print("PASS: test_cli_e2e (help, version, capabilities, inspect, inspect-data, plan, SFT/DPO/KTO resume parity, evaluate, activate, rollback, delete, benchmark)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
