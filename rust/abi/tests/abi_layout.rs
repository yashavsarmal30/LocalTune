// SPDX-License-Identifier: Apache-2.0
//! ABI layout, header validation, TLS error isolation, and end-to-end C11 tests.

use localtune_core_rs::errors::set_last_error;
use localtune_core_rs::types::*;
use localtune_core_rs::*;
use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::fs;
use std::mem::size_of;
use std::path::Path;

fn write_tiny_gpt2_fixture(dir: &Path) -> (CString, CString, CString, CString) {
    fs::create_dir_all(dir).unwrap();
    let model_dir = dir.join("model");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        "{\"model_type\":\"gpt2\",\"vocab_size\":16,\"n_embd\":8,\"n_layer\":1,\"n_head\":2,\"n_positions\":16}\n",
    )
    .unwrap();
    fs::write(
        model_dir.join("vocab.json"),
        "{\"a\":0,\"b\":1,\"c\":2,\"d\":3,\"e\":4,\"f\":5,\"g\":6,\"h\":7}\n",
    )
    .unwrap();
    fs::write(model_dir.join("merges.txt"), "#version: 0.2\n").unwrap();

    let mut t: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    let mut add = |k: &str, shape: Vec<usize>, v: f32| {
        let n: usize = shape.iter().product();
        t.insert(k.to_string(), (shape, vec![v; n]));
    };
    add("wte.weight", vec![16, 8], 0.02);
    add("wpe.weight", vec![16, 8], 0.01);
    add("h.0.ln_1.weight", vec![8], 1.0);
    add("h.0.ln_1.bias", vec![8], 0.0);
    add("h.0.attn.c_attn.weight", vec![8, 24], 0.02);
    add("h.0.attn.c_attn.bias", vec![24], 0.0);
    add("h.0.attn.c_proj.weight", vec![8, 8], 0.02);
    add("h.0.attn.c_proj.bias", vec![8], 0.0);
    add("h.0.ln_2.weight", vec![8], 1.0);
    add("h.0.ln_2.bias", vec![8], 0.0);
    add("h.0.mlp.c_fc.weight", vec![8, 32], 0.02);
    add("h.0.mlp.c_fc.bias", vec![32], 0.0);
    add("h.0.mlp.c_proj.weight", vec![32, 8], 0.02);
    add("h.0.mlp.c_proj.bias", vec![8], 0.0);
    add("ln_f.weight", vec![8], 1.0);
    add("ln_f.bias", vec![8], 0.0);

    let mut payload = Vec::new();
    let mut entries = Vec::new();
    for (name, (shape, data)) in &t {
        let start = payload.len();
        for &v in data {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        let s = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{s}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    let header = format!("{{{}}}", entries.join(","));
    let mut raw = Vec::with_capacity(8 + header.len() + payload.len());
    raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
    raw.extend_from_slice(header.as_bytes());
    raw.extend_from_slice(&payload);
    fs::write(model_dir.join("model.safetensors"), raw).unwrap();

    let data_path = dir.join("sft.jsonl");
    fs::write(
        &data_path,
        "{\"id\":\"s1\",\"group\":\"g1\",\"prompt\":\"ab\",\"completion\":\"cd\"}\n",
    )
    .unwrap();
    let cfg_path = dir.join("sft.json");
    fs::write(
        &cfg_path,
        "{\"schema\":\"localtune.plan.v1\",\"objective\":\"sft\",\"lora_rank\":2,\"lora_alpha\":4.0,\"sequence_length\":8,\"seed\":42}\n",
    )
    .unwrap();
    let job_dir = dir.join("job");

    (
        CString::new(model_dir.to_str().unwrap()).unwrap(),
        CString::new(data_path.to_str().unwrap()).unwrap(),
        CString::new(cfg_path.to_str().unwrap()).unwrap(),
        CString::new(job_dir.to_str().unwrap()).unwrap(),
    )
}

#[test]
fn enum_values_and_default_headers_match_c_header() {
    assert_eq!(lt_abi_version(), 1);
    assert_eq!(lt_status::LT_STATUS_OK as i32, 0);
    assert_eq!(lt_status::LT_STATUS_INTERNAL_ERROR as i32, 11);
    assert_eq!(lt_model_family::LT_MODEL_FAMILY_LLAMA as i32, 4);
    assert_eq!(lt_objective::LT_OBJECTIVE_KTO_LORA as i32, 3);
    assert_eq!(lt_event_kind::LT_EVENT_TERMINAL as i32, 4);

    assert_eq!(
        lt_session_default_config().struct_size,
        size_of::<lt_session_config>() as u32
    );
    assert_eq!(
        lt_plan_default_config().struct_size,
        size_of::<lt_plan_config>() as u32
    );
    assert_eq!(
        lt_model_default_params().struct_size,
        size_of::<lt_model_params>() as u32
    );
    assert_eq!(
        lt_lora_default_params().struct_size,
        size_of::<lt_lora_params>() as u32
    );
    assert_eq!(
        lt_tokenizer_encode_default_params().struct_size,
        size_of::<lt_tokenizer_encode_params>() as u32
    );
    assert_eq!(
        lt_tokenizer_decode_default_params().struct_size,
        size_of::<lt_tokenizer_decode_params>() as u32
    );
    assert_eq!(
        lt_job_default_options().struct_size,
        size_of::<lt_job_options>() as u32
    );

    let mut bad_cfg = lt_session_default_config();
    bad_cfg.struct_size = 4;
    let mut sess: *mut lt_session = std::ptr::null_mut();
    assert_eq!(
        unsafe { lt_session_create(&bad_cfg, &mut sess) },
        lt_status::LT_STATUS_INVALID_ARGUMENT
    );
    bad_cfg = lt_session_default_config();
    bad_cfg.abi_version = 99;
    assert_eq!(
        unsafe { lt_session_create(&bad_cfg, &mut sess) },
        lt_status::LT_STATUS_VERSION_MISMATCH
    );
}

#[test]
fn thread_local_last_error_is_isolated() {
    set_last_error("main-thread-err");
    let handle = std::thread::spawn(|| {
        set_last_error("worker-thread-err");
        unsafe {
            CStr::from_ptr(lt_last_error())
                .to_str()
                .unwrap()
                .to_string()
        }
    });
    let worker_msg = handle.join().unwrap();
    let main_msg = unsafe {
        CStr::from_ptr(lt_last_error())
            .to_str()
            .unwrap()
            .to_string()
    };
    assert_eq!(worker_msg, "worker-thread-err");
    assert_eq!(main_msg, "main-thread-err");
}

#[test]
fn end_to_end_session_model_tokenizer_and_job_lifecycle() {
    let tmp = std::env::temp_dir().join(format!("lt_abi_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let (model_c, data_c, cfg_c, job_c) = write_tiny_gpt2_fixture(&tmp);

    // Capabilities
    let mut caps = unsafe { std::mem::zeroed::<lt_capabilities>() };
    assert_eq!(
        unsafe { lt_get_capabilities(&mut caps) },
        lt_status::LT_STATUS_OK
    );
    assert!(caps.has_inspect && caps.has_plan && caps.has_sft_lora && caps.has_durable_resume);

    // Session lifecycle
    let mut sess: *mut lt_session = std::ptr::null_mut();
    assert_eq!(
        unsafe { lt_session_create(std::ptr::null(), &mut sess) },
        lt_status::LT_STATUS_OK
    );
    let mut ins = unsafe { std::mem::zeroed::<lt_inspect_result>() };
    assert_eq!(
        unsafe { lt_session_inspect_model(sess, model_c.as_ptr(), &mut ins) },
        lt_status::LT_STATUS_OK
    );
    assert_eq!(ins.family, lt_model_family::LT_MODEL_FAMILY_GPT2);

    let mut plan_cfg = lt_plan_default_config();
    plan_cfg.max_memory_bytes = 1024 * 1024 * 1024;
    plan_cfg.sequence_length = 8;
    plan_cfg.lora_rank = 2;
    assert_eq!(
        unsafe { lt_session_plan(sess, &plan_cfg) },
        lt_status::LT_STATUS_OK
    );
    assert_eq!(unsafe { lt_session_start(sess) }, lt_status::LT_STATUS_OK);
    assert_eq!(
        unsafe { lt_session_request_pause(sess) },
        lt_status::LT_STATUS_OK
    );
    unsafe { lt_session_cancel(sess) };
    assert!(unsafe { lt_session_is_cancelled(sess) });
    unsafe { lt_session_destroy(sess) };

    // Model & Tokenizer handles
    let mut mdl: *mut lt_model = std::ptr::null_mut();
    assert_eq!(
        unsafe { lt_model_load_from_dir(model_c.as_ptr(), std::ptr::null(), &mut mdl) },
        lt_status::LT_STATUS_OK
    );
    let mut lp = lt_lora_default_params();
    lp.rank = 2;
    lp.alpha = 4.0;
    assert_eq!(
        unsafe { lt_model_init_lora(mdl, &lp) },
        lt_status::LT_STATUS_OK
    );
    let mut tcount = 0usize;
    assert_eq!(
        unsafe { lt_model_get_trainable_tensor_count(mdl, &mut tcount) },
        lt_status::LT_STATUS_OK
    );
    assert_eq!(tcount, 8);
    unsafe { lt_model_free(mdl) };

    let mut tok: *mut lt_tokenizer = std::ptr::null_mut();
    assert_eq!(
        unsafe { lt_tokenizer_load_from_dir(model_c.as_ptr(), &mut tok) },
        lt_status::LT_STATUS_OK
    );
    let sv = lt_string_view {
        data: b"ab".as_ptr().cast(),
        size: 2,
    };
    let mut toks = [0i32; 8];
    let mut ntok = 0usize;
    assert_eq!(
        unsafe { lt_tokenizer_encode(tok, sv, std::ptr::null(), toks.as_mut_ptr(), 8, &mut ntok) },
        lt_status::LT_STATUS_OK
    );
    assert!(ntok > 0);
    unsafe { lt_tokenizer_free(tok) };

    // Job lifecycle: plan -> train -> evaluate -> activate -> rollback -> benchmark -> delete
    let mut opts = lt_job_default_options();
    opts.model_dir = model_c.as_ptr();
    opts.data_path = data_c.as_ptr();
    opts.config_path = cfg_c.as_ptr();
    opts.job_dir = job_c.as_ptr();
    opts.max_updates = 2;
    opts.pause_after_update = 1;
    opts.available_memory_bytes = 2 * 1024 * 1024 * 1024;
    opts.available_disk_bytes = 64 * 1024 * 1024;

    let mut res: *mut lt_job_result = std::ptr::null_mut();
    assert_eq!(
        unsafe { lt_job_plan(&opts, &mut res) },
        lt_status::LT_STATUS_OK
    );
    unsafe { lt_job_result_free(res) };

    assert_eq!(
        unsafe { lt_job_train(&opts, false, &mut res) },
        lt_status::LT_STATUS_OK
    );
    let j1 = unsafe { CStr::from_ptr(lt_job_result_json(res)).to_str().unwrap() };
    assert!(j1.contains("\"paused\""));
    unsafe { lt_job_result_free(res) };

    opts.max_updates = 1;
    opts.pause_after_update = 0;
    assert_eq!(
        unsafe { lt_job_train(&opts, true, &mut res) },
        lt_status::LT_STATUS_OK
    );
    unsafe { lt_job_result_free(res) };

    assert_eq!(
        unsafe { lt_job_evaluate(&opts, &mut res) },
        lt_status::LT_STATUS_OK
    );
    unsafe { lt_job_result_free(res) };

    opts.generation = 2;
    assert_eq!(
        unsafe { lt_job_activate(&opts, &mut res) },
        lt_status::LT_STATUS_OK
    );
    unsafe { lt_job_result_free(res) };

    assert_eq!(
        unsafe { lt_job_rollback(&opts, &mut res) },
        lt_status::LT_STATUS_OK
    );
    unsafe { lt_job_result_free(res) };

    opts.max_updates = 2;
    assert_eq!(
        unsafe { lt_job_benchmark(&opts, &mut res) },
        lt_status::LT_STATUS_OK
    );
    let bj = unsafe { CStr::from_ptr(lt_job_result_json(res)).to_str().unwrap() };
    assert!(bj.contains("localtune.bench.v1"));
    unsafe { lt_job_result_free(res) };

    opts.confirm_synthetic = true;
    assert_eq!(
        unsafe { lt_job_delete(&opts, &mut res) },
        lt_status::LT_STATUS_OK
    );
    unsafe { lt_job_result_free(res) };
    let _ = fs::remove_dir_all(&tmp);
}
