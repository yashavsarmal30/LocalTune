// SPDX-License-Identifier: Apache-2.0
//! `localtune-edge` — offline, memory-safe Rust CLI for PC, Mac, Linux, and Android edge hosts.

#![forbid(unsafe_code)]

use localtune_edge::bench::{
    format_bench_json, run_gpt2_bench, run_memory_matrix_json, BenchConfig,
};
use localtune_edge::budget::{evaluate_budget, BudgetRequest};
use localtune_edge::inspector::inspect_model_dir;
use localtune_edge::journal::verify_journal_dir;
use localtune_edge::json_lite::{parse_json_strict, JsonValue};
use localtune_edge::jsonl::{validate_jsonl_file, DataObjective};
use localtune_edge::platform::probe_host;
use localtune_edge::{exit_code, json_escape, ABI_VERSION, CLI_SCHEMA, VERSION};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

#[derive(Default)]
struct Args {
    verb: String,
    as_json: bool,
    model_dir: Option<String>,
    data_path: Option<String>,
    config_path: Option<String>,
    job_dir: Option<String>,
    split: String,
    objective: Option<String>,
    max_updates: i32,
    pause_after_update: i32,
    available_memory_bytes: u64,
    available_disk_bytes: u64,
    generation: u64,
    confirm_synthetic: bool,
    seq_len: usize,
    lora_rank: usize,
    lora_alpha: Option<f32>,
    warmup: usize,
    iters: usize,
    check_journal: bool,
    streamed: bool,
}

fn err_code(ec: i32) -> &'static str {
    match ec {
        exit_code::UNSUPPORTED => "unsupported",
        exit_code::BUDGET_REFUSED => "budget_refused",
        exit_code::IO_OR_INTERNAL => "io_error",
        exit_code::NUMERIC => "numeric_error",
        exit_code::CANCELLED => "cancelled",
        exit_code::VERSION_MISMATCH => "version_mismatch",
        _ => "data_error",
    }
}

fn emit_err(as_json: bool, code: &str, ec: i32, msg: &str) -> i32 {
    if as_json {
        println!(
            "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"status\": \"error\",\n  \"code\": \"{code}\",\n  \"exit_code\": {ec},\n  \"message\": \"{}\"\n}}",
            json_escape(msg)
        );
    } else {
        eprintln!("error [{code}]: {msg}");
    }
    ec
}

fn parse_args(raw: &[String]) -> Result<Args, (bool, String)> {
    let as_json_pre = raw.iter().any(|s| s == "--json");
    if raw.len() < 2 {
        return Err((as_json_pre, "missing verb (run with 'help')".to_string()));
    }
    let mut a = Args {
        verb: raw[1].clone(),
        as_json: as_json_pre,
        split: "validation".to_string(),
        max_updates: 2,
        seq_len: 8,
        lora_rank: 2,
        warmup: 1,
        iters: 3,
        streamed: true,
        ..Args::default()
    };
    let mut i = 2;
    while i < raw.len() {
        let arg = raw[i].as_str();
        let next_val = |idx: &mut usize| -> Result<String, (bool, String)> {
            *idx += 1;
            raw.get(*idx)
                .cloned()
                .ok_or_else(|| (as_json_pre, format!("missing value for option: {arg}")))
        };
        match arg {
            "--json" => a.as_json = true,
            "--help" | "-h" => a.verb = "help".to_string(),
            "--confirm-synthetic" => a.confirm_synthetic = true,
            "--model" => a.model_dir = Some(next_val(&mut i)?),
            "--data" => a.data_path = Some(next_val(&mut i)?),
            "--config" => a.config_path = Some(next_val(&mut i)?),
            "--job" => a.job_dir = Some(next_val(&mut i)?),
            "--split" => a.split = next_val(&mut i)?,
            "--objective" => a.objective = Some(next_val(&mut i)?),
            "--max-updates" => {
                let v = next_val(&mut i)?;
                a.max_updates = v
                    .parse::<i32>()
                    .ok()
                    .filter(|n| *n >= 1 && *n <= 1_000_000)
                    .ok_or_else(|| (as_json_pre, "--max-updates must be 1..1000000".to_string()))?;
            }
            "--pause-after-update" => {
                let v = next_val(&mut i)?;
                a.pause_after_update = v
                    .parse::<i32>()
                    .ok()
                    .filter(|n| *n >= 0 && *n <= 1_000_000)
                    .ok_or_else(|| {
                        (
                            as_json_pre,
                            "--pause-after-update must be 0..1000000".to_string(),
                        )
                    })?;
            }
            "--available-memory-bytes" => {
                let v = next_val(&mut i)?;
                a.available_memory_bytes = v.parse::<u64>().map_err(|_| {
                    (
                        as_json_pre,
                        "--available-memory-bytes must be unsigned integer".to_string(),
                    )
                })?;
            }
            "--available-disk-bytes" => {
                let v = next_val(&mut i)?;
                a.available_disk_bytes = v.parse::<u64>().map_err(|_| {
                    (
                        as_json_pre,
                        "--available-disk-bytes must be unsigned integer".to_string(),
                    )
                })?;
            }
            "--generation" => {
                let v = next_val(&mut i)?;
                a.generation = v.parse::<u64>().ok().filter(|n| *n > 0).ok_or_else(|| {
                    (
                        as_json_pre,
                        "--generation must be positive integer".to_string(),
                    )
                })?;
            }
            "--seq-len" => {
                let v = next_val(&mut i)?;
                a.seq_len = v
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (2..=1_048_576).contains(n))
                    .ok_or_else(|| (as_json_pre, "--seq-len must be 2..1048576".to_string()))?;
            }
            "--lora-rank" => {
                let v = next_val(&mut i)?;
                a.lora_rank = v
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=1024).contains(n))
                    .ok_or_else(|| (as_json_pre, "--lora-rank must be 1..1024".to_string()))?;
            }
            "--lora-alpha" => {
                let v = next_val(&mut i)?;
                a.lora_alpha = Some(
                    v.parse::<f32>()
                        .ok()
                        .filter(|n| n.is_finite() && *n > 0.0)
                        .ok_or_else(|| {
                            (
                                as_json_pre,
                                "--lora-alpha must be finite and positive".to_string(),
                            )
                        })?,
                );
            }
            "--warmup" => {
                let v = next_val(&mut i)?;
                a.warmup = v
                    .parse::<usize>()
                    .ok()
                    .filter(|n| *n <= 10_000)
                    .ok_or_else(|| (as_json_pre, "--warmup must be 0..10000".to_string()))?;
            }
            "--iters" => {
                let v = next_val(&mut i)?;
                a.iters = v
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=100_000).contains(n))
                    .ok_or_else(|| (as_json_pre, "--iters must be 1..100000".to_string()))?;
            }
            "--check-journal" => a.check_journal = true,
            "--streamed" => a.streamed = true,
            "--dense" => a.streamed = false,
            other => {
                return Err((
                    as_json_pre,
                    format!("unknown or incomplete option: {other}"),
                ));
            }
        }
        i += 1;
    }
    Ok(a)
}

fn cmd_help(as_json: bool) -> i32 {
    if as_json {
        println!(
            "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"status\": \"ok\",\n  \"runtime\": \"rust-edge\",\n  \"verbs\": [\"help\", \"version\", \"capabilities\", \"probe\", \"inspect\", \"inspect-data\", \"plan\", \"verify-journal\", \"train\", \"resume\", \"evaluate\", \"activate\", \"rollback\", \"delete\", \"benchmark\", \"bench\", \"memory-matrix\"]\n}}"
        );
    } else {
        println!(
            "Usage: localtune-edge <verb> [options]\n\
Verbs:\n\
  help | version | capabilities | probe | inspect | inspect-data | plan | verify-journal\n\
  train | resume | evaluate | activate | rollback | delete\n\
  benchmark | bench | memory-matrix\n\
Options:\n\
  --json --model <dir> --data <file> --config <file> --job <dir> --split <name>\n\
  --objective <sft|dpo|kto> --max-updates <n> --pause-after-update <n>\n\
  --seq-len <n> --lora-rank <n> --lora-alpha <f> --warmup <n> --iters <n>\n\
  --check-journal --streamed --dense\n\
  --available-memory-bytes <n> --available-disk-bytes <n> --generation <n> --confirm-synthetic"
        );
    }
    exit_code::OK
}

fn cmd_version(as_json: bool) -> i32 {
    if as_json {
        println!(
            "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"runtime\": \"rust-edge\",\n  \"version\": \"{VERSION}\",\n  \"abi_version\": {ABI_VERSION},\n  \"os\": \"{}\",\n  \"arch\": \"{}\"\n}}",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
    } else {
        println!(
            "localtune-edge {VERSION} (rust-edge, ABI v{ABI_VERSION}, {}/{})",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
    }
    exit_code::OK
}

fn cmd_capabilities(as_json: bool) -> i32 {
    let has_native_ffi = cfg!(feature = "native-ffi");
    if as_json {
        println!(
            "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"runtime\": \"rust-edge\",\n  \"version\": \"{VERSION}\",\n  \"abi_version\": {ABI_VERSION},\n  \"capabilities\": {{\n    \"probe\": true,\n    \"inspect\": true,\n    \"inspect_data\": true,\n    \"plan\": true,\n    \"verify_journal\": true,\n    \"native_ffi_linked\": {has_native_ffi},\n    \"sft_lora\": true,\n    \"sft_lora_gpt2_rust\": true,\n    \"sft_lora_multi_family_lib_rust\": true,\n    \"durable_resume\": true,\n    \"durable_resume_gpt2_rust\": true,\n    \"dpo_lora\": {has_native_ffi},\n    \"kto_lora\": {has_native_ffi},\n    \"dpo_kto_lib_rust\": true,\n    \"llama_gemma_qwen_lib_rust\": true,\n    \"benchmark\": true,\n    \"memory_matrix\": true\n  }}\n}}"
        );
    } else {
        println!(
            "runtime=rust-edge probe=1 inspect=1 inspect_data=1 plan=1 verify_journal=1 sft_lora_gpt2_rust=1 sft_lora_multi_family_lib_rust=1 durable_resume_gpt2_rust=1 benchmark=1 memory_matrix=1 native_ffi={}",
            if has_native_ffi { 1 } else { 0 }
        );
    }
    exit_code::OK
}

fn cmd_probe(args: &Args) -> i32 {
    let disk_probe = args.job_dir.as_deref().unwrap_or(".");
    let p = probe_host(Path::new(disk_probe));
    if args.as_json {
        println!(
            "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"status\": \"ok\",\n  \"os\": \"{}\",\n  \"arch\": \"{}\",\n  \"logical_cpus\": {},\n  \"total_memory_bytes\": {},\n  \"available_memory_bytes\": {},\n  \"available_disk_bytes\": {},\n  \"device_class\": \"{}\",\n  \"recommended_max_seq_len\": {}\n}}",
            p.os,
            p.arch,
            p.logical_cpus,
            p.total_memory_bytes,
            p.available_memory_bytes,
            p.available_disk_bytes,
            p.device_class,
            p.recommended_max_seq_len
        );
    } else {
        println!(
            "os={} arch={} cpus={} total_mem_mib={} avail_mem_mib={} free_disk_mib={} class={} rec_max_seq={}",
            p.os,
            p.arch,
            p.logical_cpus,
            p.total_memory_bytes / (1024 * 1024),
            p.available_memory_bytes / (1024 * 1024),
            p.available_disk_bytes / (1024 * 1024),
            p.device_class,
            p.recommended_max_seq_len
        );
    }
    exit_code::OK
}

fn cmd_inspect(args: &Args) -> i32 {
    let Some(ref dir) = args.model_dir else {
        return emit_err(
            args.as_json,
            "invalid_argument",
            exit_code::DATA_OR_ARG,
            "inspect requires --model <dir>",
        );
    };
    match inspect_model_dir(Path::new(dir)) {
        Ok(info) => {
            if args.as_json {
                let dtypes = info
                    .dtypes
                    .iter()
                    .map(|d| format!("\"{}\"", json_escape(d)))
                    .collect::<Vec<_>>()
                    .join(", ");
                println!(
                    "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"status\": \"ok\",\n  \"model_type\": \"{}\",\n  \"family\": \"{}\",\n  \"tie_word_embeddings\": {},\n  \"has_tokenizer_json\": {},\n  \"has_vocab_merges\": {},\n  \"has_sharded_index\": {},\n  \"has_single_safetensors\": {},\n  \"hidden_size\": {},\n  \"num_hidden_layers\": {},\n  \"num_attention_heads\": {},\n  \"num_key_value_heads\": {},\n  \"vocab_size\": {},\n  \"max_position_embeddings\": {},\n  \"shard_count\": {},\n  \"tensor_count\": {},\n  \"total_tensor_bytes\": {},\n  \"estimated_fp32_bytes\": {},\n  \"dtypes\": [{dtypes}],\n  \"fingerprint\": \"{}\"\n}}",
                    json_escape(&info.model_type),
                    info.family,
                    info.tie_word_embeddings,
                    info.has_tokenizer_json,
                    info.has_vocab_merges,
                    info.has_sharded_index,
                    info.has_single_safetensors,
                    info.hidden_size,
                    info.num_hidden_layers,
                    info.num_attention_heads,
                    info.num_key_value_heads,
                    info.vocab_size,
                    info.max_position_embeddings,
                    info.shard_count,
                    info.tensor_count,
                    info.total_tensor_bytes,
                    info.estimated_fp32_bytes,
                    info.fingerprint
                );
            } else {
                println!(
                    "ok family={} model_type={} layers={} hidden={} vocab={} tensors={} bytes={}",
                    info.family,
                    info.model_type,
                    info.num_hidden_layers,
                    info.hidden_size,
                    info.vocab_size,
                    info.tensor_count,
                    info.total_tensor_bytes
                );
            }
            exit_code::OK
        }
        Err(e) => emit_err(args.as_json, e.code, e.exit_code, &e.message),
    }
}

fn cmd_inspect_data(args: &Args) -> i32 {
    let Some(ref data_path) = args.data_path else {
        return emit_err(
            args.as_json,
            "invalid_argument",
            exit_code::DATA_OR_ARG,
            "inspect-data requires --data <file>",
        );
    };
    let Some(ref raw_obj) = args.objective else {
        return emit_err(
            args.as_json,
            "invalid_argument",
            exit_code::DATA_OR_ARG,
            "inspect-data requires --objective <sft|dpo|kto>",
        );
    };
    let Some(obj) = DataObjective::parse(raw_obj) else {
        return emit_err(
            args.as_json,
            "invalid_argument",
            exit_code::DATA_OR_ARG,
            "unknown --objective (expected sft, dpo, or kto)",
        );
    };
    match validate_jsonl_file(Path::new(data_path), obj) {
        Ok(s) => {
            if args.as_json {
                println!(
                    "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"status\": \"ok\",\n  \"objective\": \"{}\",\n  \"file_bytes\": {},\n  \"total_lines\": {},\n  \"rows\": {},\n  \"empty_lines\": {},\n  \"unique_ids\": {},\n  \"unique_groups\": {},\n  \"max_line_bytes\": {},\n  \"utf8_valid\": true\n}}",
                    s.objective.as_str(),
                    s.file_bytes,
                    s.total_lines,
                    s.rows,
                    s.empty_lines,
                    s.unique_ids,
                    s.unique_groups,
                    s.max_line_bytes
                );
            } else {
                println!(
                    "ok objective={} rows={} groups={} bytes={} max_line_bytes={}",
                    s.objective.as_str(),
                    s.rows,
                    s.unique_groups,
                    s.file_bytes,
                    s.max_line_bytes
                );
            }
            exit_code::OK
        }
        Err(e) => emit_err(
            args.as_json,
            "data_error",
            exit_code::DATA_OR_ARG,
            &e.format_message(),
        ),
    }
}

fn cmd_plan(args: &Args) -> i32 {
    let Some(ref model_dir) = args.model_dir else {
        return emit_err(
            args.as_json,
            "invalid_argument",
            exit_code::DATA_OR_ARG,
            "plan requires --model <dir> and --config <file>",
        );
    };
    let Some(ref cfg_path) = args.config_path else {
        return emit_err(
            args.as_json,
            "invalid_argument",
            exit_code::DATA_OR_ARG,
            "plan requires --model <dir> and --config <file>",
        );
    };
    let cfg_raw = match fs::read_to_string(cfg_path) {
        Ok(s) if s.len() <= 1024 * 1024 => s,
        _ => {
            return emit_err(
                args.as_json,
                "io_error",
                exit_code::IO_OR_INTERNAL,
                "cannot read plan config file",
            )
        }
    };
    let doc = match parse_json_strict(&cfg_raw, 4) {
        Ok(d) => d,
        Err(c) => {
            return emit_err(
                args.as_json,
                "data_error",
                exit_code::DATA_OR_ARG,
                c.as_str(),
            )
        }
    };
    let Some(obj) = doc.as_object() else {
        return emit_err(
            args.as_json,
            "data_error",
            exit_code::DATA_OR_ARG,
            "plan config must be JSON object",
        );
    };
    let allowed: BTreeSet<&str> = [
        "schema",
        "objective",
        "max_memory_bytes",
        "lora_rank",
        "lora_alpha",
        "sequence_length",
        "batch_size",
        "grad_accumulation_steps",
        "seed",
    ]
    .into_iter()
    .collect();
    for key in obj.keys() {
        if !allowed.contains(key.as_str()) {
            return emit_err(
                args.as_json,
                "invalid_argument",
                exit_code::DATA_OR_ARG,
                &format!("unknown config field: {key}"),
            );
        }
    }
    if obj.get("schema").and_then(JsonValue::as_str) != Some("localtune.plan.v1") {
        return emit_err(
            args.as_json,
            "version_mismatch",
            exit_code::VERSION_MISMATCH,
            "expected schema localtune.plan.v1",
        );
    }
    let Some(objective) = obj
        .get("objective")
        .and_then(JsonValue::as_str)
        .and_then(DataObjective::parse)
    else {
        return emit_err(
            args.as_json,
            "invalid_argument",
            exit_code::DATA_OR_ARG,
            "missing or invalid objective",
        );
    };

    let info = match inspect_model_dir(Path::new(model_dir)) {
        Ok(i) => i,
        Err(e) => return emit_err(args.as_json, e.code, e.exit_code, &e.message),
    };
    let host = probe_host(Path::new(args.job_dir.as_deref().unwrap_or(".")));
    let req = BudgetRequest {
        objective,
        lora_rank: obj
            .get("lora_rank")
            .and_then(JsonValue::as_i64)
            .unwrap_or(4) as i32,
        sequence_length: obj
            .get("sequence_length")
            .and_then(JsonValue::as_i64)
            .unwrap_or(32) as i32,
        batch_size: obj
            .get("batch_size")
            .and_then(JsonValue::as_i64)
            .unwrap_or(1) as i32,
        grad_accumulation_steps: obj
            .get("grad_accumulation_steps")
            .and_then(JsonValue::as_i64)
            .unwrap_or(1) as i32,
        max_threads: 1,
        streamed_attention: true,
        streamed_head_loss: true,
        cached_reference_logps: true,
        user_cap_bytes: obj
            .get("max_memory_bytes")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0),
        available_memory_bytes: if args.available_memory_bytes > 0 {
            args.available_memory_bytes
        } else {
            host.available_memory_bytes
        },
        available_disk_bytes: if args.available_disk_bytes > 0 {
            args.available_disk_bytes
        } else {
            host.available_disk_bytes
        },
    };
    let bd = evaluate_budget(&info, &req);
    let st = &bd.stages;
    let status = if bd.admitted { "ok" } else { "error" };
    if args.as_json || bd.admitted {
        println!(
            "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"status\": \"{status}\",\n  \"admitted\": {},\n  \"objective\": \"{}\",\n  \"family\": \"{}\",\n  \"limiting_resource\": \"{}\",\n  \"reason\": \"{}\",\n  \"alternative\": \"{}\",\n  \"stages\": {{\n    \"base_weights_bytes\": {},\n    \"lora_state_bytes\": {},\n    \"activation_bytes\": {},\n    \"logits_scratch_bytes\": {},\n    \"reference_bytes\": {},\n    \"workspace_bytes\": {},\n    \"cold_load_peak_bytes\": {},\n    \"train_step_peak_bytes\": {},\n    \"checkpoint_disk_bytes\": {},\n    \"os_reserve_bytes\": {},\n    \"effective_limit_bytes\": {},\n    \"predicted_peak_bytes\": {}\n  }}\n}}",
            bd.admitted,
            objective.as_str(),
            info.family,
            bd.limiting_resource,
            json_escape(&bd.reason),
            json_escape(&bd.alternative),
            st.base_weights_bytes,
            st.lora_state_bytes,
            st.activation_bytes,
            st.logits_scratch_bytes,
            st.reference_bytes,
            st.workspace_bytes,
            st.cold_load_peak_bytes,
            st.train_step_peak_bytes,
            st.checkpoint_disk_bytes,
            st.os_reserve_bytes,
            st.effective_limit_bytes,
            st.predicted_peak_bytes
        );
    } else {
        eprintln!(
            "error [budget_refused]: {} ({})",
            bd.reason, bd.limiting_resource
        );
    }
    if bd.admitted {
        exit_code::OK
    } else {
        exit_code::BUDGET_REFUSED
    }
}

fn cmd_verify_journal(args: &Args) -> i32 {
    let Some(ref job_dir) = args.job_dir else {
        return emit_err(
            args.as_json,
            "invalid_argument",
            exit_code::DATA_OR_ARG,
            "verify-journal requires --job <dir>",
        );
    };
    match verify_journal_dir(Path::new(job_dir)) {
        Ok(r) => {
            if args.as_json {
                println!(
                    "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"status\": \"ok\",\n  \"current_generation\": {},\n  \"previous_active_generation\": {},\n  \"objective\": \"{}\",\n  \"lifecycle\": \"{}\",\n  \"global_step\": {},\n  \"adam_step\": {},\n  \"state_bytes\": {},\n  \"state_sha256\": \"{}\",\n  \"orphan_staging_dirs\": {}\n}}",
                    r.current_generation,
                    r.previous_active_generation,
                    json_escape(&r.objective),
                    json_escape(&r.lifecycle),
                    r.global_step,
                    r.adam_step,
                    r.state_bytes,
                    r.state_sha256,
                    r.orphan_staging_dirs
                );
            } else {
                println!(
                    "ok gen={} prev={} objective={} lifecycle={} step={} adam_step={} sha256={} orphans={}",
                    r.current_generation,
                    r.previous_active_generation,
                    r.objective,
                    r.lifecycle,
                    r.global_step,
                    r.adam_step,
                    r.state_sha256,
                    r.orphan_staging_dirs
                );
            }
            exit_code::OK
        }
        Err((ec, msg)) => emit_err(
            args.as_json,
            if ec == exit_code::VERSION_MISMATCH {
                "version_mismatch"
            } else {
                "data_error"
            },
            ec,
            &msg,
        ),
    }
}

fn cmd_bench(args: &Args) -> i32 {
    let Some(ref model_dir) = args.model_dir else {
        return emit_err(
            args.as_json,
            "invalid_argument",
            exit_code::DATA_OR_ARG,
            "bench requires --model <dir>",
        );
    };
    let lora_alpha = args.lora_alpha.unwrap_or((args.lora_rank as f32) * 2.0);
    let cfg = BenchConfig {
        model_dir: model_dir.into(),
        seq_len: args.seq_len,
        lora_rank: args.lora_rank,
        lora_alpha,
        warmup_iters: args.warmup,
        measure_iters: args.iters,
        check_journal: args.check_journal,
        max_total_bytes: args.available_memory_bytes,
    };
    match run_gpt2_bench(&cfg) {
        Ok(report) => {
            if args.as_json {
                println!("{}", format_bench_json(&report));
            } else {
                let journal_status = if report.journal.checked {
                    if report.journal.ok {
                        "ok"
                    } else {
                        "fail"
                    }
                } else {
                    "skipped"
                };
                println!(
                    "ok backend=rust-cpu family={} model={} seq_len={} rank={} warmup={} iters={} loss={:.6} mean_ms={:.4} p50_ms={:.4} p95_ms={:.4} tok_s={:.2} journal={journal_status}",
                    report.family,
                    report.model_label,
                    report.seq_len,
                    report.lora_rank,
                    report.warmup_iters,
                    report.measure_iters,
                    report.final_loss,
                    report.step_ms.mean,
                    report.step_ms.p50,
                    report.step_ms.p95,
                    report.tokens_per_sec
                );
            }
            exit_code::OK
        }
        Err((ec, msg)) => emit_err(args.as_json, err_code(ec), ec, &msg),
    }
}

fn cmd_memory_matrix(args: &Args) -> i32 {
    println!("{}", run_memory_matrix_json(args.streamed));
    exit_code::OK
}

#[cfg(not(feature = "native-ffi"))]
fn load_first_sft_sequence(
    data_path: &Path,
    tok: &localtune_edge::tokenizer::BpeTokenizer,
    seq_len: usize,
    vocab_size: usize,
) -> Result<(Vec<usize>, Vec<i64>), (i32, String)> {
    use std::io::{BufRead, BufReader};

    const MAX_DATA_LINE_BYTES: usize = 256 * 1024;
    if seq_len < 2 {
        return Err((exit_code::DATA_OR_ARG, "seq_len must be >= 2".to_string()));
    }
    validate_jsonl_file(data_path, DataObjective::Sft)
        .map_err(|e| (exit_code::DATA_OR_ARG, e.format_message()))?;
    let meta = fs::symlink_metadata(data_path).map_err(|_| {
        (
            exit_code::IO_OR_INTERNAL,
            "dataset file missing".to_string(),
        )
    })?;
    if !meta.file_type().is_file() {
        return Err((
            exit_code::DATA_OR_ARG,
            "dataset path must be a regular non-symlink file".to_string(),
        ));
    }
    let file = fs::File::open(data_path).map_err(|_| {
        (
            exit_code::IO_OR_INTERNAL,
            "failed opening dataset".to_string(),
        )
    })?;
    let mut reader = BufReader::with_capacity(16 * 1024, file);
    let mut buf = Vec::with_capacity(1024);
    let mut row_num = 0usize;
    let line = loop {
        buf.clear();
        let read = reader.read_until(b'\n', &mut buf).map_err(|_| {
            (
                exit_code::IO_OR_INTERNAL,
                "failed reading dataset".to_string(),
            )
        })?;
        if read == 0 {
            return Err((
                exit_code::DATA_OR_ARG,
                "dataset contains no SFT rows".to_string(),
            ));
        }
        row_num += 1;
        if buf.ends_with(b"\n") {
            buf.pop();
        }
        if buf.ends_with(b"\r") {
            buf.pop();
        }
        if buf.len() > MAX_DATA_LINE_BYTES {
            return Err((
                exit_code::DATA_OR_ARG,
                format!("row {row_num} [SIZE_LIMIT]"),
            ));
        }
        let s = std::str::from_utf8(&buf).map_err(|_| {
            (
                exit_code::DATA_OR_ARG,
                format!("row {row_num} [INVALID_UTF8]"),
            )
        })?;
        if !s.trim().is_empty() {
            break s.to_string();
        }
    };
    let doc = parse_json_strict(&line, 1).map_err(|c| {
        (
            exit_code::DATA_OR_ARG,
            format!("row {row_num} [{}]", c.as_str()),
        )
    })?;
    let obj = doc.as_object().ok_or_else(|| {
        (
            exit_code::DATA_OR_ARG,
            format!("row {row_num} [TYPE_ERROR]"),
        )
    })?;
    let prompt = obj
        .get("prompt")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            (
                exit_code::DATA_OR_ARG,
                format!("row {row_num} [MISSING_OR_INVALID_FIELD]"),
            )
        })?;
    let completion = obj
        .get("completion")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            (
                exit_code::DATA_OR_ARG,
                format!("row {row_num} [MISSING_OR_INVALID_FIELD]"),
            )
        })?;

    let p_ids = tok.encode(prompt, false, None);
    let mut c_ids = tok.encode(completion, false, None);
    if c_ids.is_empty() {
        return Err((
            exit_code::DATA_OR_ARG,
            "EMPTY_COMPLETION: tokenized completion is empty".to_string(),
        ));
    }
    if let Some(eos) = tok.eos_id().filter(|&id| (id as usize) < vocab_size) {
        c_ids.push(eos);
    }

    let mut full = Vec::with_capacity(p_ids.len() + c_ids.len());
    let mut labels = Vec::with_capacity(p_ids.len() + c_ids.len());
    for id in p_ids {
        let uid = id as usize;
        if uid >= vocab_size {
            return Err((
                exit_code::DATA_OR_ARG,
                "prompt token id exceeds model vocab_size".to_string(),
            ));
        }
        full.push(uid);
        labels.push(-100_i64);
    }
    for id in c_ids {
        let uid = id as usize;
        if uid >= vocab_size {
            return Err((
                exit_code::DATA_OR_ARG,
                "completion token id exceeds model vocab_size".to_string(),
            ));
        }
        full.push(uid);
        labels.push(uid as i64);
    }
    let cap = seq_len.saturating_add(1);
    if full.len() > cap {
        full.truncate(cap);
        labels.truncate(cap);
    }
    if full.len() < 3 {
        return Err((
            exit_code::DATA_OR_ARG,
            "EMPTY_RESPONSE_MASK: sequence too short for causal shift".to_string(),
        ));
    }
    let input_ids = full[..full.len() - 1].to_vec();
    let targets = labels[1..].to_vec();
    if targets.iter().all(|&t| t < 0) {
        return Err((
            exit_code::DATA_OR_ARG,
            "EMPTY_RESPONSE_MASK: no supervised completion tokens fit seq_len".to_string(),
        ));
    }
    Ok((input_ids, targets))
}

#[cfg(not(feature = "native-ffi"))]
fn run_non_gpt2_sft(
    args: &Args,
    info: &localtune_edge::inspector::ModelInspection,
    model_dir: &Path,
    data_path: &Path,
) -> i32 {
    use localtune_edge::dispatch::{dispatch_sft_any_family, SftDispatchRequest};
    use localtune_edge::gpt2::LoraConfig;
    use localtune_edge::optim::AdamConfig;
    use localtune_edge::tokenizer::BpeTokenizer;

    if !info.has_vocab_merges {
        return if info.has_tokenizer_json {
            emit_err(
                args.as_json,
                "unsupported",
                exit_code::UNSUPPORTED,
                "pure-Rust CLI tokenizer currently requires vocab.json and merges.txt; tokenizer.json-only models are not yet supported",
            )
        } else {
            emit_err(
                args.as_json,
                "data_error",
                exit_code::DATA_OR_ARG,
                "model directory is missing vocab.json and merges.txt tokenizer files",
            )
        };
    }

    let mut lora_rank = args.lora_rank;
    let mut lora_alpha = args.lora_alpha.unwrap_or((lora_rank as f32) * 2.0);
    let mut seq_len = args.seq_len;
    let mut seed = 42_u64;
    let adam = AdamConfig::default();

    if let Some(cfg_path) = args.config_path.as_deref() {
        let cfg_raw = match fs::read_to_string(cfg_path) {
            Ok(s) if s.len() <= 1024 * 1024 => s,
            _ => {
                return emit_err(
                    args.as_json,
                    "io_error",
                    exit_code::IO_OR_INTERNAL,
                    "cannot read plan config file",
                )
            }
        };
        let doc = match parse_json_strict(&cfg_raw, 4) {
            Ok(d) => d,
            Err(c) => {
                return emit_err(
                    args.as_json,
                    "data_error",
                    exit_code::DATA_OR_ARG,
                    c.as_str(),
                )
            }
        };
        let Some(obj) = doc.as_object() else {
            return emit_err(
                args.as_json,
                "data_error",
                exit_code::DATA_OR_ARG,
                "plan config must be JSON object",
            );
        };
        if obj.get("schema").and_then(JsonValue::as_str) != Some("localtune.plan.v1") {
            return emit_err(
                args.as_json,
                "version_mismatch",
                exit_code::VERSION_MISMATCH,
                "expected schema localtune.plan.v1",
            );
        }
        match obj
            .get("objective")
            .and_then(JsonValue::as_str)
            .and_then(DataObjective::parse)
        {
            Some(DataObjective::Sft) => {}
            Some(other) => {
                return emit_err(
                    args.as_json,
                    "unsupported",
                    exit_code::UNSUPPORTED,
                    &format!(
                        "objective '{}' is not supported for non-gpt2 pure-Rust CLI dispatch",
                        other.as_str()
                    ),
                )
            }
            None => {
                return emit_err(
                    args.as_json,
                    "invalid_argument",
                    exit_code::DATA_OR_ARG,
                    "missing or invalid objective",
                )
            }
        }
        if let Some(r) = obj.get("lora_rank").and_then(JsonValue::as_i64) {
            if !(1..=1024).contains(&r) {
                return emit_err(
                    args.as_json,
                    "invalid_argument",
                    exit_code::DATA_OR_ARG,
                    "config field 'lora_rank' must be 1..1024",
                );
            }
            lora_rank = r as usize;
            if args.lora_alpha.is_none() {
                lora_alpha = (lora_rank as f32) * 2.0;
            }
        }
        if let Some(al) = obj.get("lora_alpha").and_then(JsonValue::as_f64) {
            let f = al as f32;
            if !f.is_finite() || f <= 0.0 {
                return emit_err(
                    args.as_json,
                    "invalid_argument",
                    exit_code::DATA_OR_ARG,
                    "config field 'lora_alpha' must be finite and positive",
                );
            }
            lora_alpha = f;
        }
        if let Some(sl) = obj.get("sequence_length").and_then(JsonValue::as_i64) {
            if !(2..=1_048_576).contains(&sl) {
                return emit_err(
                    args.as_json,
                    "invalid_argument",
                    exit_code::DATA_OR_ARG,
                    "config field 'sequence_length' must be 2..1048576",
                );
            }
            seq_len = sl as usize;
        }
        if obj.get("learning_rate").is_some() {
            return emit_err(
                args.as_json,
                "invalid_argument",
                exit_code::DATA_OR_ARG,
                "unknown config field: learning_rate",
            );
        }
        if let Some(sd) = obj.get("seed").and_then(JsonValue::as_u64) {
            seed = sd;
        }
    }

    let max_pos = info.max_position_embeddings as usize;
    if args.config_path.is_none() && seq_len > max_pos {
        seq_len = max_pos;
    }

    let tok = match BpeTokenizer::from_dir(model_dir) {
        Ok(t) => t,
        Err(msg) => return emit_err(args.as_json, "data_error", exit_code::DATA_OR_ARG, &msg),
    };
    let (input_ids, targets) =
        match load_first_sft_sequence(data_path, &tok, seq_len, info.vocab_size as usize) {
            Ok(pair) => pair,
            Err((ec, msg)) => return emit_err(args.as_json, err_code(ec), ec, &msg),
        };
    if input_ids.len() > max_pos {
        return emit_err(
            args.as_json,
            "invalid_argument",
            exit_code::DATA_OR_ARG,
            "tokenized sequence length exceeds model max_position_embeddings",
        );
    }

    let host = probe_host(Path::new(args.job_dir.as_deref().unwrap_or(".")));
    let avail_mem = if args.available_memory_bytes > 0 {
        args.available_memory_bytes
    } else {
        host.available_memory_bytes
    };
    let avail_disk = match (args.job_dir.is_some(), args.available_disk_bytes > 0) {
        (false, _) => 0,
        (true, true) => args.available_disk_bytes,
        (true, false) => host.available_disk_bytes,
    };

    let req = SftDispatchRequest {
        model_dir,
        input_ids: &input_ids,
        targets: &targets,
        job_dir: args.job_dir.as_deref().map(Path::new),
        lora: LoraConfig {
            rank: lora_rank,
            alpha: lora_alpha,
            seed,
        },
        adam,
        steps: args.max_updates as usize,
        available_memory_bytes: avail_mem,
        available_disk_bytes: avail_disk,
    };
    match dispatch_sft_any_family(&req) {
        Ok(s) => {
            if args.as_json {
                println!(
                    "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"status\": \"ok\",\n  \"backend\": \"{}\",\n  \"family\": \"{}\",\n  \"objective\": \"{}\",\n  \"generation\": {},\n  \"global_step\": {},\n  \"final_loss\": {:.6},\n  \"frozen_base_digest\": \"{}\"\n}}",
                    s.backend,
                    s.family,
                    s.objective,
                    s.generation,
                    s.steps,
                    s.final_loss,
                    json_escape(&s.frozen_base_digest)
                );
            } else {
                println!(
                    "ok backend={} family={} objective={} gen={} step={} loss={:.6} digest={}",
                    s.backend,
                    s.family,
                    s.objective,
                    s.generation,
                    s.steps,
                    s.final_loss,
                    s.frozen_base_digest
                );
            }
            exit_code::OK
        }
        Err((ec, msg)) => emit_err(args.as_json, err_code(ec), ec, &msg),
    }
}

fn cmd_native_delegate(args: &Args) -> i32 {
    #[cfg(feature = "native-ffi")]
    {
        let (ec, json, err) = localtune_edge::ffi::run_native_job(
            &args.verb,
            args.model_dir.as_deref(),
            args.data_path.as_deref(),
            args.config_path.as_deref(),
            args.job_dir.as_deref(),
            &args.split,
            args.max_updates,
            args.pause_after_update,
            args.available_memory_bytes,
            args.available_disk_bytes,
            args.generation,
            args.confirm_synthetic,
        );
        if args.as_json || ec == 0 {
            if !json.is_empty() {
                println!("{json}");
            } else if ec != 0 {
                return emit_err(args.as_json, "internal_error", ec, &err);
            }
        } else {
            eprintln!("error: {err}");
        }
        return ec;
    }
    #[cfg(not(feature = "native-ffi"))]
    {
        use localtune_edge::runner::{
            activate_job_generation, delete_job, evaluate_sft_job, rollback_job, run_sft_job,
            RunConfig,
        };
        let emit_summary = |s: localtune_edge::runner::RunSummary| {
            let eval_str = s
                .eval_loss
                .map_or_else(|| "null".to_string(), |v| format!("{v:.6}"));
            if args.as_json {
                println!(
                    "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"status\": \"ok\",\n  \"backend\": \"{}\",\n  \"objective\": \"{}\",\n  \"lifecycle\": \"{}\",\n  \"generation\": {},\n  \"global_step\": {},\n  \"adam_step\": {},\n  \"final_loss\": {:.6},\n  \"eval_loss\": {eval_str},\n  \"model_fingerprint\": \"{}\",\n  \"frozen_base_digest\": \"{}\",\n  \"state_sha256\": \"{}\"\n}}",
                    s.backend,
                    json_escape(&s.objective),
                    json_escape(&s.lifecycle),
                    s.generation,
                    s.global_step,
                    s.adam_step,
                    s.final_loss,
                    json_escape(&s.model_fingerprint),
                    json_escape(&s.frozen_base_digest),
                    json_escape(&s.state_sha256)
                );
            } else {
                println!(
                    "ok backend={} objective={} lifecycle={} gen={} step={} adam_step={} loss={:.6} sha256={}",
                    s.backend,
                    s.objective,
                    s.lifecycle,
                    s.generation,
                    s.global_step,
                    s.adam_step,
                    s.final_loss,
                    s.state_sha256
                );
            }
            exit_code::OK
        };
        match args.verb.as_str() {
            "train" => {
                let (Some(model), Some(data)) =
                    (args.model_dir.as_deref(), args.data_path.as_deref())
                else {
                    return emit_err(
                        args.as_json,
                        "invalid_argument",
                        exit_code::DATA_OR_ARG,
                        "train/resume require --model, --data, --config, and --job",
                    );
                };
                let info = match inspect_model_dir(Path::new(model)) {
                    Ok(i) => i,
                    Err(e) => return emit_err(args.as_json, e.code, e.exit_code, &e.message),
                };
                match info.family {
                    "gpt2" => {
                        let (Some(config), Some(job)) =
                            (args.config_path.as_deref(), args.job_dir.as_deref())
                        else {
                            return emit_err(
                                args.as_json,
                                "invalid_argument",
                                exit_code::DATA_OR_ARG,
                                "train/resume require --model, --data, --config, and --job",
                            );
                        };
                        let host = probe_host(Path::new(job));
                        let cfg = RunConfig {
                            model_dir: model.into(),
                            data_path: data.into(),
                            config_path: config.into(),
                            job_dir: job.into(),
                            max_updates: args.max_updates as u64,
                            pause_after_update: args.pause_after_update as u64,
                            available_memory_bytes: if args.available_memory_bytes > 0 {
                                args.available_memory_bytes
                            } else {
                                host.available_memory_bytes
                            },
                            available_disk_bytes: if args.available_disk_bytes > 0 {
                                args.available_disk_bytes
                            } else {
                                host.available_disk_bytes
                            },
                        };
                        match run_sft_job(&cfg, false) {
                            Ok(s) => emit_summary(s),
                            Err((ec, msg)) => emit_err(args.as_json, err_code(ec), ec, &msg),
                        }
                    }
                    "llama" | "gemma" | "qwen" => {
                        run_non_gpt2_sft(args, &info, Path::new(model), Path::new(data))
                    }
                    _ => emit_err(
                        args.as_json,
                        "unsupported",
                        exit_code::UNSUPPORTED,
                        "unsupported model family for pure-Rust SFT training",
                    ),
                }
            }
            "resume" => {
                let (Some(model), Some(data), Some(config), Some(job)) = (
                    args.model_dir.as_deref(),
                    args.data_path.as_deref(),
                    args.config_path.as_deref(),
                    args.job_dir.as_deref(),
                ) else {
                    return emit_err(
                        args.as_json,
                        "invalid_argument",
                        exit_code::DATA_OR_ARG,
                        "train/resume require --model, --data, --config, and --job",
                    );
                };
                let host = probe_host(Path::new(job));
                let cfg = RunConfig {
                    model_dir: model.into(),
                    data_path: data.into(),
                    config_path: config.into(),
                    job_dir: job.into(),
                    max_updates: args.max_updates as u64,
                    pause_after_update: args.pause_after_update as u64,
                    available_memory_bytes: if args.available_memory_bytes > 0 {
                        args.available_memory_bytes
                    } else {
                        host.available_memory_bytes
                    },
                    available_disk_bytes: if args.available_disk_bytes > 0 {
                        args.available_disk_bytes
                    } else {
                        host.available_disk_bytes
                    },
                };
                match run_sft_job(&cfg, true) {
                    Ok(s) => emit_summary(s),
                    Err((ec, msg)) => emit_err(args.as_json, err_code(ec), ec, &msg),
                }
            }
            "evaluate" => {
                let (Some(model), Some(data), Some(job)) = (
                    args.model_dir.as_deref(),
                    args.data_path.as_deref(),
                    args.job_dir.as_deref(),
                ) else {
                    return emit_err(
                        args.as_json,
                        "invalid_argument",
                        exit_code::DATA_OR_ARG,
                        "evaluate requires --model, --data, and --job",
                    );
                };
                match evaluate_sft_job(Path::new(model), Path::new(data), Path::new(job)) {
                    Ok(s) => emit_summary(s),
                    Err((ec, msg)) => emit_err(args.as_json, err_code(ec), ec, &msg),
                }
            }
            "activate" => {
                let Some(job) = args.job_dir.as_deref() else {
                    return emit_err(
                        args.as_json,
                        "invalid_argument",
                        exit_code::DATA_OR_ARG,
                        "activate requires --job and --generation",
                    );
                };
                match activate_job_generation(Path::new(job), args.generation) {
                    Ok(prev) => {
                        if args.as_json {
                            println!(
                                "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"status\": \"ok\",\n  \"backend\": \"rust-cpu\",\n  \"generation\": {},\n  \"previous_active\": {prev}\n}}",
                                args.generation
                            );
                        } else {
                            println!("ok active={} previous={prev}", args.generation);
                        }
                        exit_code::OK
                    }
                    Err((ec, msg)) => emit_err(args.as_json, err_code(ec), ec, &msg),
                }
            }
            "rollback" => {
                let Some(job) = args.job_dir.as_deref() else {
                    return emit_err(
                        args.as_json,
                        "invalid_argument",
                        exit_code::DATA_OR_ARG,
                        "rollback requires --job",
                    );
                };
                match rollback_job(Path::new(job)) {
                    Ok(gen) => {
                        if args.as_json {
                            println!(
                                "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"status\": \"ok\",\n  \"backend\": \"rust-cpu\",\n  \"generation\": {gen}\n}}"
                            );
                        } else {
                            println!("ok rolled_back_to={gen}");
                        }
                        exit_code::OK
                    }
                    Err((ec, msg)) => emit_err(args.as_json, err_code(ec), ec, &msg),
                }
            }
            "delete" => {
                let Some(job) = args.job_dir.as_deref() else {
                    return emit_err(
                        args.as_json,
                        "invalid_argument",
                        exit_code::DATA_OR_ARG,
                        "delete requires --job and --confirm-synthetic",
                    );
                };
                match delete_job(Path::new(job), args.confirm_synthetic) {
                    Ok(()) => {
                        if args.as_json {
                            println!(
                                "{{\n  \"schema\": \"{CLI_SCHEMA}\",\n  \"status\": \"ok\",\n  \"backend\": \"rust-cpu\",\n  \"deleted\": true\n}}"
                            );
                        } else {
                            println!("ok deleted=true");
                        }
                        exit_code::OK
                    }
                    Err((ec, msg)) => emit_err(args.as_json, err_code(ec), ec, &msg),
                }
            }
            "benchmark" => cmd_bench(args),
            _ => emit_err(
                args.as_json,
                "unsupported",
                exit_code::UNSUPPORTED,
                "unsupported native verb",
            ),
        }
    }
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().collect();
    let args = match parse_args(&raw) {
        Ok(a) => a,
        Err((as_json, msg)) => {
            let ec = emit_err(as_json, "invalid_argument", exit_code::DATA_OR_ARG, &msg);
            return ExitCode::from(ec as u8);
        }
    };
    let ec = match args.verb.as_str() {
        "help" => cmd_help(args.as_json),
        "version" => cmd_version(args.as_json),
        "capabilities" => cmd_capabilities(args.as_json),
        "probe" => cmd_probe(&args),
        "inspect" => cmd_inspect(&args),
        "inspect-data" => cmd_inspect_data(&args),
        "plan" => cmd_plan(&args),
        "verify-journal" => cmd_verify_journal(&args),
        "bench" => cmd_bench(&args),
        "memory-matrix" => cmd_memory_matrix(&args),
        "train" | "resume" | "evaluate" | "activate" | "rollback" | "delete" | "benchmark" => {
            cmd_native_delegate(&args)
        }
        other => emit_err(
            args.as_json,
            "invalid_argument",
            exit_code::DATA_OR_ARG,
            &format!("unknown verb: {other}"),
        ),
    };
    ExitCode::from((ec.clamp(0, 255)) as u8)
}
