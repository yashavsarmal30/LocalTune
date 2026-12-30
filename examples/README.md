<!-- SPDX-License-Identifier: Apache-2.0 -->
# LocalTune Offline Examples

Synthetic `localtune.plan.v1` configuration files and tiny JSONL fixtures for
exercising the single-device `localtune` CLI without network access or
external model downloads.

> These fixtures are synthetic smoke/integration inputs only. They do not
> establish real-weight model quality or device performance; see
> `docs/MODEL_SUPPORT.md` for recorded evidence status.

## Files

| File | Purpose |
| --- | --- |
| `sft.json` | SFT LoRA plan (`lora_rank=2`, `lora_alpha=4.0`, `sequence_length=32`, `batch_size=1`) for the tiny `gpt2` fixture |
| `dpo.json` | DPO LoRA plan (`lora_rank=2`, `lora_alpha=4.0`, `sequence_length=32`, `batch_size=1`) for the tiny `gpt2` fixture |
| `kto.json` | KTO LoRA plan (`lora_rank=2`, `lora_alpha=4.0`, `sequence_length=32`, `batch_size=2`) for the tiny `gpt2` fixture |
| `sft_qwen.json` | SFT LoRA plan (`lora_rank=4`, `lora_alpha=8.0`, `sequence_length=32`, `batch_size=1`) for the tiny `tied-qwen` fixture |
| `dpo_qwen.json` | DPO LoRA plan (`lora_rank=4`, `lora_alpha=8.0`, `sequence_length=32`, `batch_size=1`) for the tiny `tied-qwen` fixture |
| `kto_qwen.json` | KTO LoRA plan (`lora_rank=4`, `lora_alpha=8.0`, `sequence_length=32`, `batch_size=2`) for the tiny `tied-qwen` fixture |
| `data/sft.jsonl` | Tiny synthetic SFT dataset (`id`, `group`, `prompt`, `completion`) |
| `data/dpo.jsonl` | Tiny synthetic DPO dataset (`id`, `group`, `prompt`, `chosen`, `rejected`) |
| `data/kto.jsonl` | Tiny synthetic KTO dataset (`id`, `group`, `prompt`, `completion`, `desirable`) |

Every plan config conforms strictly to `localtune.plan.v1` and contains only
the fields accepted by `parse_plan_json`: `schema`, `objective`, `lora_rank`,
`lora_alpha`, `sequence_length`, `batch_size`, `grad_accumulation_steps`,
`max_memory_bytes`, and `seed`.

## Generate tiny synthetic models

From the repository root, generate deterministic local fixtures under
`.private/`:

```sh
python3 tools/make_tiny_fixture.py --out .private/tiny-gpt2 --kind gpt2 --seed 42
python3 tools/make_tiny_fixture.py --out .private/tiny-qwen --kind tied-qwen --seed 42
```

## Offline CLI workflow

Assuming `localtune` is installed at `./out/install/bin/localtune` (add `--json`
for machine-readable output on any command):

```sh
BIN=./out/install/bin/localtune
MODEL=.private/tiny-qwen
DATA=examples/data/sft.jsonl
CFG=examples/sft_qwen.json
JOB=.private/jobs/sft-qwen

# 1. Inspect local model weights/config and validate dataset JSONL strictly.
"$BIN" inspect --model "$MODEL" --json
"$BIN" inspect-data --data "$DATA" --objective sft --json

# 2. Validate plan and resource budgets before training.
"$BIN" plan --model "$MODEL" --data "$DATA" --config "$CFG" --job "$JOB" \
  --available-memory-bytes 536870912 --available-disk-bytes 1073741824 --json

# 3. Run training and pause cleanly after 1 update, then resume to update 2.
"$BIN" train --model "$MODEL" --data "$DATA" --config "$CFG" --job "$JOB" \
  --max-updates 2 --pause-after-update 1 --json
"$BIN" resume --model "$MODEL" --data "$DATA" --config "$CFG" --job "$JOB" \
  --max-updates 2 --json

# 4. Evaluate the held-out split, activate generation 1, or roll back.
"$BIN" evaluate --model "$MODEL" --data "$DATA" --job "$JOB" --split validation --json
"$BIN" activate --job "$JOB" --generation 1 --json
"$BIN" rollback --job "$JOB" --json

# 5. Run the local synthetic benchmark.
"$BIN" benchmark --model "$MODEL" --data "$DATA" --config "$CFG" --job "$JOB" \
  --max-updates 2 --json

# 6. Delete the synthetic job directory (requires --confirm-synthetic).
"$BIN" delete --job "$JOB" --confirm-synthetic --json
```

Replace `DATA`, `CFG`, and `--objective` for the other objectives:

- **DPO**: `examples/data/dpo.jsonl`, `examples/dpo_qwen.json`, `--objective dpo`
- **KTO**: `examples/data/kto.jsonl`, `examples/kto_qwen.json`, `--objective kto`
- **Tiny GPT-2**: set `MODEL=.private/tiny-gpt2` and use `examples/sft.json`,
  `examples/dpo.json`, or `examples/kto.json`.
