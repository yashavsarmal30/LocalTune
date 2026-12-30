<!-- SPDX-License-Identifier: Apache-2.0 -->
# LocalTune Offline Benchmark Suite

> **Disclaimer:** Host synthetic benchmark results (`localtune_bench`) and planner
> sweep outputs (`localtune_memory_matrix`) **do not** represent mobile phone
> hardware, thermal/battery throttling, flash I/O durability, or real pretrained
> model performance. Do not use host synthetic numbers to claim on-device parity
> or to promote a real-weight compatibility row.

All tools in this directory are strictly offline (zero network or download
calls) and emit sanitized aggregates only (no raw private absolute paths).

## Contents

- `CMakeLists.txt` — builds `localtune_bench` and `localtune_memory_matrix`
  against `localtune_core` and registers fast CTest smoke checks
  (`BenchRunnerSmoke`, `BenchMemoryMatrixSmoke`, `BenchCompareSelfTest`).
- `bench_runner.cpp` — offline training-loop and journal latency harness
  emitting `localtune.bench.v1` JSON.
- `bench_memory_matrix.cpp` — stage-wise `evaluate_budget` sweep across
  synthetic model tiers emitting `localtune.memory_matrix.v1` JSON (and
  optional CSV).
- `bench_compare.py` — pure Python 3 stdlib regression comparator for two
  `localtune.bench.v1` JSON reports.

Reusable opt-in CMake helpers live under `../cmake/`:

- `../cmake/LocalTuneWarnings.cmake` (`localtune_apply_warnings(target werror)`)
- `../cmake/LocalTuneSanitizers.cmake` (`localtune_enable_sanitizers(target)`)

## Frozen Workload Protocol

Before recording any baseline or comparison run, freeze:

1. **Fixture / model:** deterministic synthetic fixture from
   `tools/make_tiny_fixture.py --kind gpt2 --seed 42` (or a pinned local model
   directory identified only by its sanitized basename).
2. **Build configuration:** compiler version, build type (`Release` for latency
   tracking), `USE_NEW_AUTOGRAD_ENGINE`, `USE_BLAS` (default `OFF`, pure
   portable C++), and thread settings.
3. **Workload parameters:** `--objective` (`sft|dpo|kto|all`), `--warmup`,
   `--iters`, `--seq-len`, `--lora-rank`, and `--check-journal`.
4. **Measurement scope:**
   - Setup timings: `cold_inspect_ms`, `cold_load_ms`, `lora_init_ms`, and
     per-objective cached reference scoring (`ref_score_ms` for DPO/KTO).
   - Steady-state step timings (post-warmup): forward + backward + Adam update
     + graph clear (`min`, `p50`, `p95`, `max`, `mean` in milliseconds).
   - Throughput: `tokens_per_sec` computed from `tokens_per_iter / (mean_ms / 1000)`:
     - `sft`: `seq_len` tokens per step.
     - `dpo`: `2 * seq_len` tokens per step (chosen + rejected branches).
     - `kto`: `4 * seq_len` tokens per step (policy + mismatched KL branches,
       batch size 2).
   - Memory: process peak working set / RSS via `ops::utils::get_memory_usage()`.
   - Optional journal IO (`--check-journal`): atomic generation commit,
     SHA-256 verify + reload roundtrip check, and confirmed erase in a
     temporary directory (temp path is never printed).

## Stopping Rules

A benchmark run stops immediately with a non-zero exit code if any of the
following occur:

- Invalid CLI flags, missing `--model`, or `--seq-len` exceeding model
  `max_position_embeddings`.
- Model inspection failure or missing trainable LoRA parameters.
- Non-finite loss (`NaN` or `Inf`) or missing trainable gradients on any warmup
  or measured iteration.
- KTO invalid KL estimate (`kl_estimate < 0` or non-finite).
- Journal commit, SHA-256 verification, payload roundtrip comparison, or erase
  failure when `--check-journal` is enabled.
- Any tracked metric exceeds `--max-regression-pct` (default `15.0%`) in
  `bench_compare.py` (exit `1`; schema/input errors exit `2`).

For real-device runs (outside this host smoke suite), also enforce the thermal
and battery hysteresis limits from `localtune::runtime::ThermalController`.

## Commands

### Build and smoke-test with CMake/CTest

`LOCALTUNE_BUILD_BENCHMARKS` is enabled by default in the root `CMakeLists.txt`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLOCALTUNE_BUILD_BENCHMARKS=ON
cmake --build build --target localtune_bench localtune_memory_matrix
ctest --test-dir build -L bench --output-on-failure
```

### Run `localtune_bench`

```sh
py -3 -B tools/make_tiny_fixture.py --out build/fixtures/gpt2 --kind gpt2 --seed 42
./build/benchmarks/localtune_bench \
  --model build/fixtures/gpt2 \
  --objective all \
  --warmup 2 \
  --iters 10 \
  --seq-len 8 \
  --lora-rank 4 \
  --check-journal \
  --out build/bench_baseline.json
```

### Run `localtune_memory_matrix`

```sh
./build/benchmarks/localtune_memory_matrix \
  --out build/memory_matrix.json \
  --csv build/memory_matrix.csv
```

Pass `--dense` to evaluate non-streamed attention/head and uncached dual-branch
preference assumptions, or `--csv -` to emit CSV directly to stdout.

### Compare two runs

```sh
py -3 -B benchmarks/bench_compare.py --self-test
py -3 -B benchmarks/bench_compare.py build/bench_baseline.json build/bench_candidate.json \
  --max-regression-pct 15.0
```

## JSON Schemas

### `localtune.bench.v1`

- `schema`: `"localtune.bench.v1"`
- `status`: `"ok"`
- `synthetic_host_disclaimer`: string noting host synthetic scope
- `model_label`: sanitized basename (never a raw absolute path) or `"synthetic"`
- `family`, `vocab_size`, `hidden_size`, `num_hidden_layers`,
  `num_attention_heads`, `max_position_embeddings`, `total_tensor_bytes`,
  `estimated_fp32_bytes`: inspected metadata
- `config`: `{ objective, warmup_iters, measure_iters, seq_len, lora_rank,
  lora_alpha, check_journal, blas_enabled, autograd_engine_enabled }`
- `setup`: `{ cold_inspect_ms, cold_load_ms, lora_init_ms }`
- `peak_rss_bytes`: integer peak process RSS/working-set bytes
- `objectives`: map of `sft` / `dpo` / `kto` to:
  - `cold_load_ms`, `lora_init_ms`, `ref_score_ms`
  - `trainable_tensors`, `trainable_params`
  - `tokens_per_iter`, `warmup_iters`, `measure_iters`, `failed_iters`, `final_loss`
  - `step_ms`: `{ min, p50, p95, max, mean }`
  - `tokens_per_sec`, `peak_rss_bytes`
- `journal`: `{ checked: false }` or `{ checked: true, ok, tensor_count,
  state_bytes, write_ms, verify_load_ms, erase_ms }`

### `localtune.memory_matrix.v1`

- `schema`: `"localtune.memory_matrix.v1"`
- `synthetic_model_disclaimer`: string noting synthetic planning estimates
- `assumptions`: `{ batch_size, grad_accumulation_steps, max_threads,
  disk_budget_gib, streamed_attention, streamed_head_loss,
  serial_preference_replay, cached_reference_logps }`
- `axes`: synthetic tier specs (`tiny`, `125M`, `350M`, `1B`, `3B`),
  objectives (`sft_lora`, `dpo_lora`, `kto_lora`), sequence lengths
  (`64`, `256`, `512`, `1024`), LoRA ranks (`4`, `8`, `16`), and RAM budgets
  (`2`, `4`, `6`, `8` GiB)
- `summary`: `{ total_cases, admitted_cases, refused_cases, refusal_counts, by_tier }`
- `entries`: array of 720 evaluated cells containing `admitted`,
  `limiting_resource`, `effective_limit_bytes`, `predicted_peak_bytes`, and
  per-stage byte breakdowns (`base_weights_bytes`, `lora_state_bytes`,
  `activation_bytes`, `logits_scratch_bytes`, `reference_bytes`,
  `workspace_bytes`, `os_reserve_bytes`, `checkpoint_disk_bytes`)
