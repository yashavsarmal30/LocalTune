# SPDX-License-Identifier: Apache-2.0
"""Automated C++ vs Rust differential parity suite for LocalTune.

Pure Python 3 standard library; no external packages or network access.

Usage:
    test_rust_parity.py <cpp_bin> <rust_bin> <fixtures_dir> <examples_dir>
"""

from __future__ import annotations

import hashlib
import json
import locale
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


FIXTURE_KINDS = ("gpt2", "tied-qwen", "bad-index", "missing-shard", "bad-shape", "bad-dtype")
VALID_FIXTURES = ("gpt2", "tied-qwen")
INVALID_EXPECTED_RC = {
    "bad-index": 2,
    "missing-shard": 5,
    "bad-shape": 2,
    "bad-dtype": 2,
}
SHARED_INSPECT_FIELDS = (
    "model_type",
    "family",
    "tie_word_embeddings",
    "has_tokenizer_json",
    "has_vocab_merges",
    "has_sharded_index",
    "has_single_safetensors",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
    "max_position_embeddings",
    "shard_count",
    "tensor_count",
    "total_tensor_bytes",
    "estimated_fp32_bytes",
    "dtypes",
)
SHARED_DATA_FIELDS = (
    "objective",
    "file_bytes",
    "total_lines",
    "rows",
    "empty_lines",
    "unique_ids",
    "unique_groups",
    "max_line_bytes",
    "utf8_valid",
)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def run_cli(cli: Path, args: list[str]) -> tuple[int, dict, str, str]:
    proc = subprocess.run(
        [str(cli), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    payload: dict = {}
    if proc.stdout.strip():
        payload = json.loads(proc.stdout)
    return proc.returncode, payload, proc.stdout, proc.stderr


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_model_fingerprint(info: dict) -> str:
    src = (
        f"{info['model_type']}|{info['hidden_size']}|{info['num_hidden_layers']}"
        f"|{info['vocab_size']}|{info['tensor_count']}|{info['total_tensor_bytes']}"
    )
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n",
        encoding="utf-8",
    )


def build_vocab_safe_sft_rows(vocab_path: Path) -> list[dict]:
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


def can_encode_for_narrow_argv(text: str) -> bool:
    if os.name != "nt":
        return True
    try:
        import ctypes
        acp = ctypes.windll.kernel32.GetACP()
        text.encode(f"cp{acp}")
        return True
    except (OSError, AttributeError, LookupError, UnicodeEncodeError):
        return False


def verify_inspect_parity(cpp_bin: Path, rust_bin: Path, fixtures_dir: Path) -> dict[str, dict]:
    rust_valid: dict[str, dict] = {}
    for kind in FIXTURE_KINDS:
        fdir = fixtures_dir / kind
        require(fdir.is_dir(), f"missing fixture directory: {fdir}")
        c_rc, c_json, c_out, c_err = run_cli(cpp_bin, ["inspect", "--model", str(fdir), "--json"])
        r_rc, r_json, r_out, r_err = run_cli(rust_bin, ["inspect", "--model", str(fdir), "--json"])
        require(
            c_rc == r_rc,
            f"inspect({kind}) exit code mismatch cpp={c_rc} rust={r_rc} c_err={c_err} r_err={r_err}",
        )
        if kind in VALID_FIXTURES:
            require(c_rc == 0, f"inspect({kind}) expected rc=0 got {c_rc}")
            for field in SHARED_INSPECT_FIELDS:
                require(
                    c_json.get(field) == r_json.get(field),
                    f"inspect({kind}) field '{field}' mismatch cpp={c_json.get(field)!r} rust={r_json.get(field)!r}",
                )
            exp_fp = expected_model_fingerprint(c_json)
            require(
                r_json.get("fingerprint") == exp_fp,
                f"inspect({kind}) fingerprint mismatch expected={exp_fp} rust={r_json.get('fingerprint')!r}",
            )
            rust_valid[kind] = r_json
        else:
            exp_rc = INVALID_EXPECTED_RC[kind]
            require(c_rc == exp_rc, f"inspect({kind}) expected rc={exp_rc} got {c_rc}")
            require(c_json.get("status") == "error", f"inspect({kind}) cpp status != error")
            require(r_json.get("status") == "error", f"inspect({kind}) rust status != error")
            for label, blob in (("cpp_out", c_out), ("cpp_err", c_err), ("rust_out", r_out), ("rust_err", r_err)):
                require(str(fdir) not in blob, f"inspect({kind}) {label} leaked raw path")
    return rust_valid


def verify_inspect_data_parity(cpp_bin: Path, rust_bin: Path, examples_dir: Path) -> None:
    for obj in ("sft", "dpo", "kto"):
        dpath = examples_dir / "data" / f"{obj}.jsonl"
        require(dpath.is_file(), f"missing example dataset: {dpath}")
        args = ["inspect-data", "--data", str(dpath), "--objective", obj, "--json"]
        c_rc, c_json, _, c_err = run_cli(cpp_bin, args)
        r_rc, r_json, _, r_err = run_cli(rust_bin, args)
        require(
            c_rc == 0 and r_rc == 0,
            f"inspect-data({obj}) failed cpp={c_rc} rust={r_rc} c_err={c_err} r_err={r_err}",
        )
        for field in SHARED_DATA_FIELDS:
            require(
                c_json.get(field) == r_json.get(field),
                f"inspect-data({obj}) field '{field}' mismatch cpp={c_json.get(field)!r} rust={r_json.get(field)!r}",
            )


def verify_plan_parity(cpp_bin: Path, rust_bin: Path, gpt2_dir: Path, examples_dir: Path) -> None:
    sft_cfg = examples_dir / "sft.json"
    require(sft_cfg.is_file(), f"missing example config: {sft_cfg}")

    admit_args = [
        "plan",
        "--model", str(gpt2_dir),
        "--config", str(sft_cfg),
        "--available-memory-bytes", "2147483648",
        "--available-disk-bytes", "1073741824",
        "--json",
    ]
    c_rc, c_ok, _, c_err = run_cli(cpp_bin, admit_args)
    r_rc, r_ok, _, r_err = run_cli(rust_bin, admit_args)
    require(
        c_rc == 0 and r_rc == 0,
        f"plan admit failed cpp={c_rc} rust={r_rc} c_err={c_err} r_err={r_err}",
    )
    require(c_ok.get("admitted") is True and r_ok.get("admitted") is True, "plan admit flag mismatch")
    require(c_ok.get("objective") == r_ok.get("objective"), "plan admit objective mismatch")
    require(c_ok.get("family") == r_ok.get("family"), "plan admit family mismatch")

    refuse_args = [
        "plan",
        "--model", str(gpt2_dir),
        "--config", str(sft_cfg),
        "--available-memory-bytes", "1024",
        "--available-disk-bytes", "1073741824",
        "--json",
    ]
    c_rc, c_ref, _, c_err = run_cli(cpp_bin, refuse_args)
    r_rc, r_ref, _, r_err = run_cli(rust_bin, refuse_args)
    require(
        c_rc == 4 and r_rc == 4,
        f"plan refuse mismatch cpp={c_rc} rust={r_rc} c_err={c_err} r_err={r_err}",
    )
    require(c_ref.get("admitted") is False and r_ref.get("admitted") is False, "plan refuse flag mismatch")
    require(bool(c_ref.get("limiting_resource")) and bool(r_ref.get("limiting_resource")), "missing limiting_resource")


def verify_cross_tool_journal(
    cpp_bin: Path,
    rust_bin: Path,
    gpt2_dir: Path,
    examples_dir: Path,
    rust_gpt2_info: dict,
    work_dir: Path,
) -> None:
    sft_cfg = examples_dir / "sft.json"
    sft_data = work_dir / "vocab_safe_sft.jsonl"
    write_jsonl(sft_data, build_vocab_safe_sft_rows(gpt2_dir / "vocab.json"))
    job_dir = work_dir / "paused_job"

    c_rc, paused, c_out, c_err = run_cli(
        cpp_bin,
        [
            "train",
            "--model", str(gpt2_dir),
            "--config", str(sft_cfg),
            "--data", str(sft_data),
            "--job", str(job_dir),
            "--max-updates", "2",
            "--pause-after-update", "1",
            "--available-memory-bytes", "2147483648",
            "--available-disk-bytes", "1073741824",
            "--json",
        ],
    )
    require(c_rc == 0, f"cpp paused train failed rc={c_rc} out={c_out} err={c_err}")
    require(paused.get("state") == "paused" and paused.get("global_step") == 1, f"unexpected pause payload: {paused}")

    manifest_path = job_dir / "gen-1" / "manifest.json"
    state_path = job_dir / "gen-1" / "state.bin"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(state_path)
    actual_bytes = state_path.stat().st_size

    require(
        manifest.get("model_fingerprint") == rust_gpt2_info.get("fingerprint"),
        f"model_fingerprint mismatch manifest={manifest.get('model_fingerprint')!r} rust={rust_gpt2_info.get('fingerprint')!r}",
    )
    require(manifest.get("lifecycle") == "paused", f"expected manifest lifecycle 'paused', got {manifest.get('lifecycle')!r}")

    r_rc, vj, r_out, r_err = run_cli(rust_bin, ["verify-journal", "--job", str(job_dir), "--json"])
    require(r_rc == 0, f"rust verify-journal failed rc={r_rc} out={r_out} err={r_err}")
    require(vj.get("current_generation") == 1, f"verify-journal gen mismatch: {vj}")
    require(vj.get("previous_active_generation") == 0, f"verify-journal prev mismatch: {vj}")
    require(vj.get("objective") == "sft_lora", f"verify-journal objective mismatch: {vj}")
    require(vj.get("lifecycle") == "paused", f"verify-journal lifecycle mismatch: {vj}")
    require(vj.get("global_step") == 1 and vj.get("adam_step") == 1, f"verify-journal steps mismatch: {vj}")
    require(vj.get("state_bytes") == actual_bytes, f"verify-journal bytes mismatch: {vj}")
    require(
        vj.get("state_sha256") == actual_sha == manifest.get("state_sha256"),
        f"verify-journal sha256 mismatch rust={vj.get('state_sha256')} actual={actual_sha}",
    )
    require(vj.get("orphan_staging_dirs") == 0, f"unexpected orphan staging dirs: {vj}")


def verify_unicode_long_paths_and_canaries(
    cpp_bin: Path,
    rust_bin: Path,
    gpt2_dir: Path,
    work_dir: Path,
) -> None:
    # 1. Long ASCII nested path (safe within standard Windows path length limits).
    long_parent = work_dir / ("segment_" + "a" * 24) / ("segment_" + "b" * 24) / ("segment_" + "c" * 24)
    long_model = long_parent / "gpt2_model"
    shutil.copytree(gpt2_dir, long_model)
    c_rc, c_long, _, c_err = run_cli(cpp_bin, ["inspect", "--model", str(long_model), "--json"])
    r_rc, r_long, _, r_err = run_cli(rust_bin, ["inspect", "--model", str(long_model), "--json"])
    require(c_rc == 0 and r_rc == 0, f"long path inspect failed cpp={c_rc} rust={r_rc} c_err={c_err} r_err={r_err}")
    require(
        r_long.get("fingerprint") == expected_model_fingerprint(c_long),
        "long path inspect fingerprint mismatch",
    )

    # 2. Unicode path (always verified on Rust; also verified on C++ when narrow argv supports it).
    uni_model = work_dir / "café_日本語_модель"
    shutil.copytree(gpt2_dir, uni_model)
    r_rc, r_uni, _, r_err = run_cli(rust_bin, ["inspect", "--model", str(uni_model), "--json"])
    require(r_rc == 0 and r_uni.get("family") == "gpt2", f"rust unicode inspect failed rc={r_rc} err={r_err}")
    if can_encode_for_narrow_argv(str(uni_model)):
        c_rc, c_uni, _, c_err = run_cli(cpp_bin, ["inspect", "--model", str(uni_model), "--json"])
        require(c_rc == 0, f"cpp unicode inspect failed rc={c_rc} err={c_err}")
        require(
            r_uni.get("fingerprint") == expected_model_fingerprint(c_uni),
            "unicode path inspect fingerprint mismatch",
        )
    else:
        print("INFO: C++ narrow-argv Unicode inspect skipped on non-UTF8 Windows ACP (Rust UTF-16->UTF-8 passed).")

    # 3. Canary-free error messages on malformed JSONL and malformed config.json.
    canary = "SECRET_CANARY_PAYLOAD_987654321"
    bad_jsonl = work_dir / "canary_dup.jsonl"
    bad_jsonl.write_text(
        f'{{"id":"x","id":"y","group":"g","prompt":"{canary}","completion":"ok"}}\n',
        encoding="utf-8",
    )
    for name, cli in (("cpp", cpp_bin), ("rust", rust_bin)):
        rc, payload, out, err = run_cli(
            cli, ["inspect-data", "--data", str(bad_jsonl), "--objective", "sft", "--json"]
        )
        require(rc == 2 and payload.get("status") == "error", f"{name} canary jsonl rc={rc}")
        require(canary not in out and canary not in err, f"{name} inspect-data leaked canary")
        require(str(bad_jsonl) not in out and str(bad_jsonl) not in err, f"{name} inspect-data leaked path")

    bad_model = work_dir / "canary_model"
    bad_model.mkdir(parents=True, exist_ok=True)
    (bad_model / "config.json").write_text(f'{{"model_type":"{canary}"}}', encoding="utf-8")
    for name, cli in (("cpp", cpp_bin), ("rust", rust_bin)):
        rc, payload, out, err = run_cli(cli, ["inspect", "--model", str(bad_model), "--json"])
        require(rc != 0 and payload.get("status") == "error", f"{name} canary config rc={rc}")
        require(canary not in out and canary not in err, f"{name} inspect leaked canary")
        require(str(bad_model) not in out and str(bad_model) not in err, f"{name} inspect leaked path")


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        print(
            "usage: test_rust_parity.py <cpp_bin> <rust_bin> <fixtures_dir> <examples_dir>",
            file=sys.stderr,
        )
        return 2
    cpp_bin = Path(argv[1])
    rust_bin = Path(argv[2])
    fixtures_dir = Path(argv[3])
    examples_dir = Path(argv[4])

    for label, path in (
        ("cpp_bin", cpp_bin),
        ("rust_bin", rust_bin),
        ("fixtures_dir", fixtures_dir),
        ("examples_dir", examples_dir),
    ):
        require(path.exists(), f"missing {label}: {path}")

    rust_valid = verify_inspect_parity(cpp_bin, rust_bin, fixtures_dir)
    verify_inspect_data_parity(cpp_bin, rust_bin, examples_dir)
    verify_plan_parity(cpp_bin, rust_bin, fixtures_dir / "gpt2", examples_dir)

    work_dir = Path(tempfile.mkdtemp(prefix="localtune_rust_parity_"))
    try:
        verify_cross_tool_journal(
            cpp_bin,
            rust_bin,
            fixtures_dir / "gpt2",
            examples_dir,
            rust_valid["gpt2"],
            work_dir,
        )
        verify_unicode_long_paths_and_canaries(
            cpp_bin,
            rust_bin,
            fixtures_dir / "gpt2",
            work_dir,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    print(
        "PASS: test_rust_parity (inspect fixtures + fingerprints, inspect-data sft/dpo/kto, "
        "plan admit/refuse, cross-tool paused train -> verify-journal, unicode/long paths, canary-free errors)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
