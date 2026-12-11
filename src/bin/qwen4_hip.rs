// qwen4-hip: Pure Rust std-only standalone inference + OpenAI HTTP server for AMD ROCm (gfx1151 / gfx1201).
// Features:
//   - hipBLASLt BF16 WMMA Prefill (26-38.6 TFLOPS)
//   - DFlash2 5-layer GPU Speculative Decoding (M=4 verify) ON BY DEFAULT!
//   - Zero-cost N-gram Draft Accelerator + Lossless Greedy Verification
//   - Embedded .hsaco GPU binary via include_bytes! (zero C++ host runtime, zero external crates)

#[path = "../hip/mod.rs"]
pub mod hip;
#[path = "../tokenizer.rs"]
pub mod tokenizer;
#[path = "../ngram_draft.rs"]
pub mod ngram_draft;

use hip::dflash::DFlash2Hip;
use hip::mtp::MtpHip;
use hip::ple::PleLayer1;
use hip::engine::Qwen4HipEngine;
use hip::fast_ops::{
    commit_m16, commit_m4, commit_m5, commit_m8, prefill_tokens_fast, prefill_tokens_fast_all,
    prefill_tokens_fast_df, prefill_tokens_range_all, step_slots_batched_m2, step_slots_batched_m4,
    step_tokens_m16, step_tokens_m4, step_tokens_m5, step_tokens_m8, sync_mtp_kv_after_m8,
    BatchedSlotInput, FastWorkspace,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
static USE_M5: AtomicBool = AtomicBool::new(false);
static USE_M8: AtomicBool = AtomicBool::new(false);
use hip::weights::Q4hPack;
use ngram_draft::NgramDrafter;
use std::env;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::time::Instant;
use tokenizer::Tokenizer;

const HSACO: &[u8] = include_bytes!("../../hip/qwen4_core_gfx1151.hsaco");
const EOS_IM_END: u32 = 248046;
const EOS_EOT: u32 = 248044;

struct RunStats {
    text: String,
    prefill_toks: usize,
    prefill_s: f64,
    gen_toks: usize,
    gen_s: f64,
    spec_rounds: usize,
    spec_accepted: usize,
    dflash_ms: f64,
}

fn run_prompt(
    engine: &mut Qwen4HipEngine,
    ws: &mut FastWorkspace,
    dflash: &mut Option<DFlash2Hip>,
    mtp: &mut Option<MtpHip>,
    tok: &Tokenizer,
    prompt: &str,
    max_tokens: usize,
    use_spec: bool,
) -> RunStats {
    engine.slot.reset();
    if let Some(ple) = engine.ple.as_mut() { ple.reset(); }
    if let Some(df) = dflash.as_mut() { df.reset(); }
    if let Some(m) = mtp.as_mut() { m.reset(); }

    let formatted = if prompt.starts_with("<|im_start|>") {
        prompt.to_string()
    } else {
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    };
    let ids = tok.encode(&formatted).unwrap_or_else(|_| vec![248045]);

    let t_pf = Instant::now();
    let mut cur = unsafe { prefill_tokens_fast_all(engine, ws, &ids, if use_spec && mtp.is_none() { dflash.as_mut() } else { None }, if use_spec { mtp.as_mut() } else { None }) };
    let prefill_s = t_pf.elapsed().as_secs_f64();

    let mut ngram = NgramDrafter::new();
    let prompt_i64: Vec<i64> = ids.iter().map(|&x| x as i64).collect();
    ngram.ingest(&prompt_i64);
    let mut oob_hits = 0usize;
    if let Some(m) = mtp.as_mut() {
        let prompt_oob = ids.iter().filter(|&&t| t >= 81920 && t < 248000).count();
        m.use_shortlist = prompt_oob < 2;
    }

    let t0 = Instant::now();
    let mut out_ids = Vec::with_capacity(max_tokens);
    let mut spec_rounds = 0usize;
    let mut spec_accepted = 0usize;
    let mut dflash_ms = 0.0f64;
    let mut t_verify_ms = 0.0f64;
    let mut t_commit_ms = 0.0f64;
    let mut t_plerb_ms = 0.0f64;
    let mut t_inject_ms = 0.0f64;

    while out_ids.len() < max_tokens {
        if cur == EOS_IM_END || cur == EOS_EOT { break; }
        out_ids.push(cur);
        ngram.append(&[cur as i64]);
        if out_ids.len() >= max_tokens { break; }

        if use_spec && USE_M5.load(Ordering::Relaxed) && mtp.is_some() && engine.slot.pos + 5 <= engine.slot.max_seq {
            let m = mtp.as_mut().unwrap();
            let td = Instant::now();
            let d4 = unsafe { m.draft_4(engine, &ws.fk, cur, engine.slot.pos) };
            dflash_ms += td.elapsed().as_secs_f64() * 1000.0;
            let start_pos = engine.slot.pos;
            let cand = [cur, d4[0], d4[1], d4[2], d4[3]];
            let tv = Instant::now();
            let verify = unsafe { step_tokens_m5(engine, ws, &cand) };
            t_verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
            if std::env::var("DF_DEBUG").is_ok() && spec_rounds < 6 {
                eprintln!("[M5_DBG rd={}] pos={} cur={} ({:?}) d4={:?} verify={:?}",
                    spec_rounds, start_pos, cur, tok.decode(&[cur]), d4, verify);
            }

            let mut n_acc = 1usize;
            let mut next_tok = verify[0];
            for k in 0..4 {
                if verify[k] == cand[k + 1] {
                    n_acc += 1;
                    next_tok = verify[k + 1];
                } else {
                    break;
                }
            }
            let tc = Instant::now();
            unsafe { commit_m5(engine, ws, n_acc); }
            t_commit_ms += tc.elapsed().as_secs_f64() * 1000.0;
            let tp = Instant::now();
            if let Some(ple) = engine.ple.as_mut() { unsafe { ple.rollback_and_replay(&engine.stream, n_acc, &cand); } }
            t_plerb_ms += tp.elapsed().as_secs_f64() * 1000.0;
            let ti = Instant::now();
            unsafe {
                if n_acc == 5 {
                    let m3 = (ws.h_stream.as_ptr() as *const f32).add(3 * hip::engine::HC_DIM) as *const std::ffi::c_void;
                    m.kv_step(engine, m3, cand[4], start_pos + 3);
                }
                let m_last = (ws.h_stream.as_ptr() as *const f32).add((n_acc - 1) * hip::engine::HC_DIM) as *const std::ffi::c_void;
                m.set_multi_from_dev(engine, m_last);
            }
            t_inject_ms += ti.elapsed().as_secs_f64() * 1000.0;

            spec_rounds += 1;
            spec_accepted += n_acc;
            for k in 1..n_acc {
                let t = cand[k];
                if t == EOS_IM_END || t == EOS_EOT || out_ids.len() >= max_tokens {
                    cur = EOS_IM_END;
                    break;
                }
                out_ids.push(t);
                ngram.append(&[t as i64]);
            }
            if cur != EOS_IM_END { cur = next_tok; }
            continue;
        }

        if use_spec && USE_M8.load(Ordering::Relaxed) && mtp.is_some() && engine.slot.pos + 8 <= engine.slot.max_seq {
            let m = mtp.as_mut().unwrap();
            let td = Instant::now();
            let d7 = unsafe { m.draft_7(engine, &ws.fk, cur, engine.slot.pos) };
            dflash_ms += td.elapsed().as_secs_f64() * 1000.0;
            let start_pos = engine.slot.pos;
            let cand = [cur, d7[0], d7[1], d7[2], d7[3], d7[4], d7[5], d7[6]];
            let tv = Instant::now();
            let verify = unsafe { step_tokens_m8(engine, ws, &cand) };
            t_verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
            if std::env::var("DF_DEBUG").is_ok() && spec_rounds < 6 {
                eprintln!("[M8_DBG rd={}] pos={} cur={} ({:?}) d7={:?} verify={:?}",
                    spec_rounds, start_pos, cur, tok.decode(&[cur]), d7, verify);
            }

            let mut n_acc = 1usize;
            let mut next_tok = verify[0];
            for k in 0..7 {
                if verify[k] == cand[k + 1] {
                    n_acc += 1;
                    next_tok = verify[k + 1];
                } else {
                    break;
                }
            }
            let tc = Instant::now();
            unsafe { commit_m8(engine, ws, n_acc); }
            t_commit_ms += tc.elapsed().as_secs_f64() * 1000.0;
            let tp = Instant::now();
            if let Some(ple) = engine.ple.as_mut() { unsafe { ple.rollback_and_replay(&engine.stream, n_acc, &cand); } }
            t_plerb_ms += tp.elapsed().as_secs_f64() * 1000.0;
            let ti = Instant::now();
            unsafe {
                if n_acc == 8 {
                    let m6 = (ws.h_stream.as_ptr() as *const f32).add(6 * hip::engine::HC_DIM) as *const std::ffi::c_void;
                    m.kv_step(engine, m6, cand[7], start_pos + 6);
                }
                let m_last = (ws.h_stream.as_ptr() as *const f32).add((n_acc - 1) * hip::engine::HC_DIM) as *const std::ffi::c_void;
                m.set_multi_from_dev(engine, m_last);
            }
            t_inject_ms += ti.elapsed().as_secs_f64() * 1000.0;

            spec_rounds += 1;
            spec_accepted += n_acc;
            for k in 1..n_acc {
                let t = cand[k];
                if t == EOS_IM_END || t == EOS_EOT || out_ids.len() >= max_tokens {
                    cur = EOS_IM_END;
                    break;
                }
                out_ids.push(t);
                ngram.append(&[t as i64]);
            }
            if cur != EOS_IM_END { cur = next_tok; }
            continue;
        }

        if use_spec && engine.slot.pos + 4 <= engine.slot.max_seq {
            let mut draft3: Option<[u32; 3]> = None;
            if let Some(m) = mtp.as_mut() {
                let td = Instant::now();
                let d3 = unsafe { m.draft_3(engine, &ws.fk, cur, engine.slot.pos) };
                dflash_ms += td.elapsed().as_secs_f64() * 1000.0;
                draft3 = Some(d3);
            } else {
                if let Some(prop) = ngram.propose(3) {
                    if prop.tokens.len() >= 3 {
                        draft3 = Some([prop.tokens[0] as u32, prop.tokens[1] as u32, prop.tokens[2] as u32]);
                    }
                }
                if draft3.is_none() {
                    if let Some(df) = dflash.as_mut() {
                        let td = Instant::now();
                        let d3 = unsafe { df.draft_3(engine, &ws.fk, cur, engine.slot.pos) };
                        dflash_ms += td.elapsed().as_secs_f64() * 1000.0;
                        draft3 = Some(d3);
                    }
                }
            }

            if let Some(d3) = draft3 {
                let start_pos = engine.slot.pos;
                let cand = [cur, d3[0], d3[1], d3[2]];
                let ctx_ptr = if mtp.is_some() { None } else { dflash.as_ref().map(|df| df.ctx_in.as_ptr() as *mut f32) };
                let tv = Instant::now();
                let verify = unsafe { step_tokens_m4(engine, ws, &cand, ctx_ptr) };
                t_verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
                if std::env::var("DF_DEBUG").is_ok() && spec_rounds < 6 {
                    eprintln!("[DF_DBG rd={}] pos={} cur={} ({:?}) d3={:?} ({:?}) verify={:?} ({:?})",
                        spec_rounds, start_pos, cur, tok.decode(&[cur]),
                        d3, tok.decode(&d3), verify, tok.decode(&verify));
                }

                let mut n_acc = 1usize;
                let mut next_tok = verify[0];
                for k in 0..3 {
                    if verify[k] == cand[k + 1] {
                        n_acc += 1;
                        next_tok = verify[k + 1];
                    } else {
                        break;
                    }
                }
                let tc = Instant::now();
                unsafe { commit_m4(engine, ws, n_acc); }
                t_commit_ms += tc.elapsed().as_secs_f64() * 1000.0;
                let tp = Instant::now();
                if let Some(ple) = engine.ple.as_mut() { unsafe { ple.rollback_and_replay(&engine.stream, n_acc, &cand); } }
                t_plerb_ms += tp.elapsed().as_secs_f64() * 1000.0;
                let ti = Instant::now();
                if let Some(m) = mtp.as_mut() {
                    if next_tok >= 81920 && next_tok < 248000 {
                        oob_hits += 1;
                        if oob_hits >= 2 { m.use_shortlist = false; }
                    } else if n_acc >= 2 {
                        oob_hits = 0;
                    }
                    unsafe {
                        if n_acc == 4 {
                            let m2 = (ws.h_stream.as_ptr() as *const f32).add(2 * hip::engine::HC_DIM) as *const std::ffi::c_void;
                            m.kv_step(engine, m2, cand[3], start_pos + 2);
                        }
                        let m_last = (ws.h_stream.as_ptr() as *const f32).add((n_acc - 1) * hip::engine::HC_DIM) as *const std::ffi::c_void;
                        m.set_multi_from_dev(engine, m_last);
                    }
                } else if let Some(df) = dflash.as_mut() {
                    unsafe { df.inject_ctx(engine, &ws.fk, n_acc, start_pos); }
                }
                t_inject_ms += ti.elapsed().as_secs_f64() * 1000.0;

                spec_rounds += 1;
                spec_accepted += n_acc;
                for k in 1..n_acc {
                    let t = cand[k];
                    if t == EOS_IM_END || t == EOS_EOT || out_ids.len() >= max_tokens {
                        cur = EOS_IM_END;
                        break;
                    }
                    out_ids.push(t);
                    ngram.append(&[t as i64]);
                }
                if cur != EOS_IM_END { cur = next_tok; }
                continue;
            }
        }
        cur = unsafe { engine.step_token(cur) };
    }
    let gen_s = t0.elapsed().as_secs_f64();
    if spec_rounds > 0 { eprintln!("[PROF] rds={} draft={:.1}ms ({:.2}/rd) verify={:.1}ms ({:.2}/rd) commit={:.1}ms ({:.2}/rd) ple_rb={:.1}ms ({:.2}/rd) inject={:.1}ms ({:.2}/rd)", spec_rounds, dflash_ms, dflash_ms/spec_rounds as f64, t_verify_ms, t_verify_ms/spec_rounds as f64, t_commit_ms, t_commit_ms/spec_rounds as f64, t_plerb_ms, t_plerb_ms/spec_rounds as f64, t_inject_ms, t_inject_ms/spec_rounds as f64); }
    RunStats {
        text: tok.decode(&out_ids),
        prefill_toks: ids.len(),
        prefill_s,
        gen_toks: out_ids.len(),
        gen_s,
        spec_rounds,
        spec_accepted,
        dflash_ms,
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn extract_last_content(body: &str) -> String {
    if let Some(pos) = body.rfind("\"content\"") {
        let rest = &body[pos + 9..];
        if let Some(q1) = rest.find('"') {
            let s = &rest[q1 + 1..];
            let mut out = String::new();
            let mut esc = false;
            for ch in s.chars() {
                if esc {
                    match ch { 'n' => out.push('\n'), 't' => out.push('\t'), _ => out.push(ch) }
                    esc = false;
                } else if ch == '\\' { esc = true; }
                else if ch == '"' { break; }
                else { out.push(ch); }
            }
            return out;
        }
    }
    "Hello".to_string()
}

fn read_http_request(s: &mut std::net::TcpStream) -> Option<(String, String)> {
    let mut data = Vec::with_capacity(65536);
    let mut chunk = [0u8; 8192];
    let mut header_end: Option<usize> = None;
    let mut content_len: usize = 0;
    loop {
        let n = match s.read(&mut chunk) { Ok(0) => break, Ok(n) => n, Err(_) => break };
        data.extend_from_slice(&chunk[..n]);
        if header_end.is_none() {
            if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let hdr = String::from_utf8_lossy(&data[..pos]);
                for line in hdr.lines() {
                    if let Some(v) = line.strip_prefix("Content-Length:").or_else(|| line.strip_prefix("content-length:")) {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
            }
        }
        if let Some(he) = header_end {
            if data.len() >= he + content_len { break; }
        }
        if data.len() > 8 * 1024 * 1024 { break; }
    }
    let he = header_end?;
    let hdr = String::from_utf8_lossy(&data[..he]).to_string();
    let body_end = (he + content_len).min(data.len());
    let body = String::from_utf8_lossy(&data[he..body_end]).to_string();
    Some((hdr, body))
}

struct SlotGpuState {
    slot: hip::engine::SlotState,
    decode_graph: Option<hip::HipGraphExec>,
    m4_graph: Option<hip::HipGraphExec>,
    m4_graph_ctx: usize,
    m8_graph: Option<hip::HipGraphExec>,
    m16_graph: Option<hip::HipGraphExec>,
    commit_graphs: [Option<hip::HipGraphExec>; 15],
    mtp_k_cache: Option<hip::GpuBuf<u16>>,
    mtp_v_cache: Option<hip::GpuBuf<u16>>,
    mtp_max_seq: usize,
    mtp_d_multi: Option<hip::GpuBuf<f32>>,
    mtp_draft1_graph: Option<hip::HipGraphExec>,
    mtp_draft1_graph_full: Option<hip::HipGraphExec>,
    mtp_draft3_graph: Option<hip::HipGraphExec>,
    mtp_draft3_graph_full: Option<hip::HipGraphExec>,
    mtp_use_shortlist: bool,
    ple_conv_state: Option<hip::UnifiedBuf<f32>>,
    ple_prev2: [i64; 2],
}

impl SlotGpuState {
    fn alloc(max_seq: usize, has_mtp: bool, has_ple: bool) -> Self {
        let kv_elems = max_seq * hip::engine::QSA_KV_HEADS * hip::engine::QSA_HEAD_DIM;
        Self {
            slot: hip::engine::SlotState::alloc(max_seq),
            decode_graph: None,
            m4_graph: None,
            m4_graph_ctx: 0,
            m8_graph: None,
            m16_graph: None,
            commit_graphs: std::array::from_fn(|_| None),
            mtp_k_cache: if has_mtp { Some(hip::GpuBuf::<u16>::alloc(kv_elems)) } else { None },
            mtp_v_cache: if has_mtp { Some(hip::GpuBuf::<u16>::alloc(kv_elems)) } else { None },
            mtp_max_seq: max_seq,
            mtp_d_multi: if has_mtp { Some(hip::GpuBuf::<f32>::alloc(hip::engine::HC_DIM)) } else { None },
            mtp_draft1_graph: None,
            mtp_draft1_graph_full: None,
            mtp_draft3_graph: None,
            mtp_draft3_graph_full: None,
            mtp_use_shortlist: true,
            ple_conv_state: if has_ple { Some(hip::UnifiedBuf::<f32>::alloc(8192 * 9)) } else { None },
            ple_prev2: [248044, 248044],
        }
    }
}

fn swap_mounted_slot(
    engine: &mut Qwen4HipEngine,
    ws: &mut FastWorkspace,
    mtp: &mut Option<MtpHip>,
    mut incoming: SlotGpuState,
) -> SlotGpuState {
    std::mem::swap(&mut engine.slot, &mut incoming.slot);
    std::mem::swap(&mut engine.decode_graph, &mut incoming.decode_graph);
    std::mem::swap(&mut ws.m4_graph, &mut incoming.m4_graph);
    std::mem::swap(&mut ws.m4_graph_ctx, &mut incoming.m4_graph_ctx);
    std::mem::swap(&mut ws.m8_graph, &mut incoming.m8_graph);
    std::mem::swap(&mut ws.m16_graph, &mut incoming.m16_graph);
    std::mem::swap(&mut ws.commit_graphs, &mut incoming.commit_graphs);
    ws.snap_ptrs_init = false;
    if let Some(m) = mtp.as_mut() {
        if let Some(kc) = incoming.mtp_k_cache.as_mut() { std::mem::swap(&mut m.k_cache, kc); }
        if let Some(vc) = incoming.mtp_v_cache.as_mut() { std::mem::swap(&mut m.v_cache, vc); }
        std::mem::swap(&mut m.max_seq, &mut incoming.mtp_max_seq);
        if let Some(dm) = incoming.mtp_d_multi.as_mut() { std::mem::swap(&mut m.d_multi, dm); }
        std::mem::swap(&mut m.draft1_graph, &mut incoming.mtp_draft1_graph);
        std::mem::swap(&mut m.draft1_graph_full, &mut incoming.mtp_draft1_graph_full);
        std::mem::swap(&mut m.draft3_graph, &mut incoming.mtp_draft3_graph);
        std::mem::swap(&mut m.draft3_graph_full, &mut incoming.mtp_draft3_graph_full);
        std::mem::swap(&mut m.use_shortlist, &mut incoming.mtp_use_shortlist);
    }
    if let Some(ple) = engine.ple.as_mut() {
        if let Some(cs) = incoming.ple_conv_state.as_mut() { std::mem::swap(&mut ple.conv_state, cs); }
        std::mem::swap(&mut ple.prev2, &mut incoming.ple_prev2);
    }
    incoming
}

enum StreamEv {
    Delta(String),
    Done { full_text: String, prefill_toks: usize, gen_toks: usize },
}

struct IncomingReq {
    creq: hip::openai::ChatRequest,
    tx: std::sync::mpsc::Sender<StreamEv>,
    cancelled: Arc<AtomicBool>,
}

struct PrefillJob {
    creq: hip::openai::ChatRequest,
    tx: std::sync::mpsc::Sender<StreamEv>,
    cancelled: Arc<AtomicBool>,
    ids: Vec<u32>,
    offset: usize,
    cached_prefix_toks: usize,
    prefill_s: f64,
}

struct ActiveSlot {
    creq: hip::openai::ChatRequest,
    tx: std::sync::mpsc::Sender<StreamEv>,
    cancelled: Arc<AtomicBool>,
    cur: u32,
    out_ids: Vec<u32>,
    emitted_bytes: usize,
    prefill_toks: usize,
    cached_prefix_toks: usize,
    prefill_s: f64,
    t0: Instant,
    oob_hits: usize,
    spec_rounds: usize,
    spec_accepted: usize,
    ema_acc_rate: f32,
    ngram: NgramDrafter,
    ngram_cooldown: u8,
    ngram_gear: u8,
    ngram_rounds: usize,
    ngram_accepted: usize,
    ngram16_rounds: usize,
    ngram16_accepted: usize,
}

const PREFIX_RUNGS: [usize; 4] = [4096, 8192, 12288, 16384];
const EXACT_SNAP_MAX: usize = 16384;
const SERVE_PF_CHUNK: usize = 1024;

struct PrefixRungEntry {
    rung_len: usize,
    cap_len: usize,
    tokens: Vec<u32>,
    gdn_conv: Vec<hip::GpuBuf<f32>>,
    gdn_temporal: Vec<hip::GpuBuf<u16>>,
    qsa_k: Vec<hip::GpuBuf<u16>>,
    qsa_v: Vec<hip::GpuBuf<u16>>,
    mtp_k: Option<hip::GpuBuf<u16>>,
    mtp_v: Option<hip::GpuBuf<u16>>,
    ple_conv: Option<hip::GpuBuf<f32>>,
    ple_prev2: [i64; 2],
}

impl PrefixRungEntry {
    fn alloc(rung_len: usize, has_mtp: bool, has_ple: bool) -> Self {
        let kv_elems = rung_len * hip::engine::QSA_KV_HEADS * hip::engine::QSA_HEAD_DIM;
        let mut gdn_conv = Vec::with_capacity(30);
        let mut gdn_temporal = Vec::with_capacity(30);
        for _ in 0..30 {
            gdn_conv.push(hip::GpuBuf::<f32>::alloc(8192 * 3));
            gdn_temporal.push(hip::GpuBuf::<u16>::alloc(
                hip::engine::GDN_V_HEADS * hip::engine::GDN_HEAD_DIM * hip::engine::GDN_HEAD_DIM,
            ));
        }
        let mut qsa_k = Vec::with_capacity(10);
        let mut qsa_v = Vec::with_capacity(10);
        for _ in 0..10 {
            qsa_k.push(hip::GpuBuf::<u16>::alloc(kv_elems));
            qsa_v.push(hip::GpuBuf::<u16>::alloc(kv_elems));
        }
        Self {
            rung_len,
            cap_len: rung_len,
            tokens: Vec::new(),
            gdn_conv,
            gdn_temporal,
            qsa_k,
            qsa_v,
            mtp_k: if has_mtp { Some(hip::GpuBuf::<u16>::alloc(kv_elems)) } else { None },
            mtp_v: if has_mtp { Some(hip::GpuBuf::<u16>::alloc(kv_elems)) } else { None },
            ple_conv: if has_ple { Some(hip::GpuBuf::<f32>::alloc(8192 * 9)) } else { None },
            ple_prev2: [248044, 248044],
        }
    }

    unsafe fn capture_dynamic(
        &mut self,
        snap_len: usize,
        match_tokens: &[u32],
        engine: &Qwen4HipEngine,
        mtp: &Option<MtpHip>,
    ) {
        debug_assert!(snap_len <= self.cap_len);
        self.rung_len = snap_len;
        let kv_bytes = snap_len * hip::engine::QSA_KV_HEADS * hip::engine::QSA_HEAD_DIM * 2;
        for g in 0..30 {
            engine.stream.memcpy_d2d_async(
                self.gdn_conv[g].as_ptr(),
                engine.slot.gdn_conv[g].as_ptr(),
                8192 * 3 * 4,
            );
            engine.stream.memcpy_d2d_async(
                self.gdn_temporal[g].as_ptr(),
                engine.slot.gdn_temporal[g].as_ptr(),
                hip::engine::GDN_V_HEADS * hip::engine::GDN_HEAD_DIM * hip::engine::GDN_HEAD_DIM * 2,
            );
        }
        for q in 0..10 {
            engine.stream.memcpy_d2d_async(
                self.qsa_k[q].as_ptr(),
                engine.slot.qsa_k[q].as_ptr(),
                kv_bytes,
            );
            engine.stream.memcpy_d2d_async(
                self.qsa_v[q].as_ptr(),
                engine.slot.qsa_v[q].as_ptr(),
                kv_bytes,
            );
        }
        if let (Some(m), Some(mk), Some(mv)) = (mtp.as_ref(), self.mtp_k.as_ref(), self.mtp_v.as_ref()) {
            engine.stream.memcpy_d2d_async(mk.as_ptr(), m.k_cache.as_ptr(), kv_bytes);
            engine.stream.memcpy_d2d_async(mv.as_ptr(), m.v_cache.as_ptr(), kv_bytes);
        }
        if let (Some(ple), Some(pc)) = (engine.ple.as_ref(), self.ple_conv.as_ref()) {
            engine.stream.memcpy_d2d_async(pc.as_ptr(), ple.conv_state.as_ptr(), 8192 * 9 * 4);
            self.ple_prev2 = ple.prev2;
        }
        self.tokens.clear();
        self.tokens.extend_from_slice(match_tokens);
    }

    unsafe fn capture_from_mounted(
        &mut self,
        ids_prefix: &[u32],
        engine: &Qwen4HipEngine,
        mtp: &Option<MtpHip>,
    ) {
        debug_assert_eq!(ids_prefix.len(), self.rung_len);
        let kv_bytes = self.rung_len * hip::engine::QSA_KV_HEADS * hip::engine::QSA_HEAD_DIM * 2;
        for g in 0..30 {
            engine.stream.memcpy_d2d_async(
                self.gdn_conv[g].as_ptr(),
                engine.slot.gdn_conv[g].as_ptr(),
                8192 * 3 * 4,
            );
            engine.stream.memcpy_d2d_async(
                self.gdn_temporal[g].as_ptr(),
                engine.slot.gdn_temporal[g].as_ptr(),
                hip::engine::GDN_V_HEADS * hip::engine::GDN_HEAD_DIM * hip::engine::GDN_HEAD_DIM * 2,
            );
        }
        for q in 0..10 {
            engine.stream.memcpy_d2d_async(
                self.qsa_k[q].as_ptr(),
                engine.slot.qsa_k[q].as_ptr(),
                kv_bytes,
            );
            engine.stream.memcpy_d2d_async(
                self.qsa_v[q].as_ptr(),
                engine.slot.qsa_v[q].as_ptr(),
                kv_bytes,
            );
        }
        if let (Some(m), Some(mk), Some(mv)) = (mtp.as_ref(), self.mtp_k.as_ref(), self.mtp_v.as_ref()) {
            engine.stream.memcpy_d2d_async(mk.as_ptr(), m.k_cache.as_ptr(), kv_bytes);
            engine.stream.memcpy_d2d_async(mv.as_ptr(), m.v_cache.as_ptr(), kv_bytes);
        }
        if let (Some(ple), Some(pc)) = (engine.ple.as_ref(), self.ple_conv.as_ref()) {
            engine.stream.memcpy_d2d_async(pc.as_ptr(), ple.conv_state.as_ptr(), 8192 * 9 * 4);
            self.ple_prev2 = ple.prev2;
        }
        self.tokens.clear();
        self.tokens.extend_from_slice(ids_prefix);
    }

    unsafe fn restore_into_mounted(
        &self,
        engine: &mut Qwen4HipEngine,
        mtp: &mut Option<MtpHip>,
    ) {
        let kv_bytes = self.rung_len * hip::engine::QSA_KV_HEADS * hip::engine::QSA_HEAD_DIM * 2;
        for g in 0..30 {
            engine.stream.memcpy_d2d_async(
                engine.slot.gdn_conv[g].as_ptr(),
                self.gdn_conv[g].as_ptr(),
                8192 * 3 * 4,
            );
            engine.stream.memcpy_d2d_async(
                engine.slot.gdn_temporal[g].as_ptr(),
                self.gdn_temporal[g].as_ptr(),
                hip::engine::GDN_V_HEADS * hip::engine::GDN_HEAD_DIM * hip::engine::GDN_HEAD_DIM * 2,
            );
        }
        for q in 0..10 {
            engine.stream.memcpy_d2d_async(
                engine.slot.qsa_k[q].as_ptr(),
                self.qsa_k[q].as_ptr(),
                kv_bytes,
            );
            engine.stream.memcpy_d2d_async(
                engine.slot.qsa_v[q].as_ptr(),
                self.qsa_v[q].as_ptr(),
                kv_bytes,
            );
        }
        if let (Some(m), Some(mk), Some(mv)) = (mtp.as_mut(), self.mtp_k.as_ref(), self.mtp_v.as_ref()) {
            engine.stream.memcpy_d2d_async(m.k_cache.as_ptr(), mk.as_ptr(), kv_bytes);
            engine.stream.memcpy_d2d_async(m.v_cache.as_ptr(), mv.as_ptr(), kv_bytes);
        }
        if let (Some(ple), Some(pc)) = (engine.ple.as_mut(), self.ple_conv.as_ref()) {
            engine.stream.memcpy_d2d_async(ple.conv_state.as_ptr(), pc.as_ptr(), 8192 * 9 * 4);
            ple.prev2 = self.ple_prev2;
        }
        engine.slot.pos = self.rung_len;
    }
}

fn serve_http(
    engine: &mut Qwen4HipEngine,
    ws: &mut FastWorkspace,
    dflash: &mut Option<DFlash2Hip>,
    mtp: &mut Option<MtpHip>,
    tok: &Tokenizer,
    port: u16,
    num_slots: usize,
    use_spec: bool,
) {
    use hip::openai::{extract_tool_calls, json_esc, parse_chat_request};
    use std::sync::mpsc;

    let n_slots = num_slots.max(1);
    let max_seq = engine.slot.max_seq;
    let peer_init_seq = max_seq.min(16384);
    let t_alloc = Instant::now();
    let mut gpu_slots: Vec<Option<SlotGpuState>> = Vec::with_capacity(n_slots);
    gpu_slots.push(None); // slot 0 is initially mounted in engine/ws/mtp with full `max_seq` (up to 128K!)
    for _ in 1..n_slots {
        // Elastic KV allocation: start peer slots at 16K (~0.36 GiB/slot -> zero KFD GTT evictions at C=8!)
        // and dynamically grow any peer slot up to `max_seq` (128K) on-demand if a >16K prompt arrives!
        gpu_slots.push(Some(SlotGpuState::alloc(peer_init_seq, mtp.is_some(), engine.ple.is_some())));
    }
    // Lightweight parked carrier so all active slots can be unmounted simultaneously for Cross-Slot Batched M=8/M=16 decode
    let mut parked_state: Option<SlotGpuState> = Some(SlotGpuState::alloc(16, mtp.is_some(), engine.ple.is_some()));
    let mut prefix_rungs: Vec<PrefixRungEntry> = PREFIX_RUNGS
        .iter()
        .filter(|&&r| r + 32 <= max_seq)
        .map(|&r| PrefixRungEntry::alloc(r, mtp.is_some(), engine.ple.is_some()))
        .collect();
    let mut exact_snap: Option<PrefixRungEntry> = if max_seq >= 64 {
        let mut e = PrefixRungEntry::alloc(EXACT_SNAP_MAX.min(max_seq - 16), mtp.is_some(), engine.ple.is_some());
        e.rung_len = 0;
        Some(e)
    } else {
        None
    };
    let mut current_slot = 0usize;
    let mut prefilling: Vec<Option<PrefillJob>> = (0..n_slots).map(|_| None).collect();
    let mut active: Vec<Option<ActiveSlot>> = (0..n_slots).map(|_| None).collect();
    let mut pf_rr = 0usize;
    let mut high_acc_c8_mode = false;
    if n_slots > 1 {
        eprintln!(
            "[qwen4-hip] Allocated {n_slots} concurrent slots x {max_seq} max_seq + {} GPU prefix-cache rungs in {:.2}s",
            prefix_rungs.len(),
            t_alloc.elapsed().as_secs_f64()
        );
    }

    let listener = TcpListener::bind(("0.0.0.0", port)).expect("bind failed");
    println!(
        "[qwen4-hip] BRANE OpenAI+MCP Tools HTTP server listening on 0.0.0.0:{port} (slots={n_slots}, max_seq={max_seq}, mtp={}, dflash2={}, cross_slot_batch=true)",
        use_spec && mtp.is_some(),
        use_spec && dflash.is_some()
    );

    let (req_tx, req_rx) = mpsc::channel::<IncomingReq>();
    let health_json = format!(
        "{{\"status\":\"ok\",\"engine\":\"brane-qwen4-hip\",\"tools\":true,\"slots\":{n_slots},\"max_seq\":{max_seq},\"cross_slot_batch\":true}}"
    );
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let tx_req = req_tx.clone();
            let h_json = health_json.clone();
            std::thread::spawn(move || {
                let mut s = stream;
                let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(30)));
                let (hdr, body) = match read_http_request(&mut s) { Some(x) => x, None => return };
                let first_line = hdr.lines().next().unwrap_or("");
                if first_line.starts_with("OPTIONS ") {
                    let _ = s.write_all(b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
                    return;
                }
                if first_line.starts_with("GET /health") {
                    let http = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{h_json}", h_json.len());
                    let _ = s.write_all(http.as_bytes());
                    return;
                }
                if first_line.starts_with("GET /v1/models") {
                    let resp = "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\",\"owned_by\":\"brane\"}]}";
                    let http = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len());
                    let _ = s.write_all(http.as_bytes());
                    return;
                }
                if !first_line.starts_with("POST /v1/chat/completions") {
                    let resp = "{\"error\":\"not found\"}";
                    let http = format!("HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len());
                    let _ = s.write_all(http.as_bytes());
                    return;
                }
                let creq = parse_chat_request(&body);
                let is_stream = creq.stream;
                let has_tools = creq.has_tools;
                let model = creq.model.clone();
                let cancelled = Arc::new(AtomicBool::new(false));
                // Zero-CPU kernel read watcher: wakes immediately on client FIN/RST timeout disconnect
                if let Ok(mut s_watch) = s.try_clone() {
                    let _ = s_watch.set_read_timeout(None);
                    let c_flag = Arc::clone(&cancelled);
                    std::thread::spawn(move || {
                        let mut b = [0u8; 1];
                        let _ = s_watch.read(&mut b);
                        c_flag.store(true, Ordering::Relaxed);
                    });
                }

                let (ev_tx, ev_rx) = mpsc::channel::<StreamEv>();
                if tx_req
                    .send(IncomingReq {
                        creq,
                        tx: ev_tx,
                        cancelled: Arc::clone(&cancelled),
                    })
                    .is_err()
                {
                    return;
                }

                let live_sse = is_stream && !has_tools;
                if live_sse {
                    if s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n").is_err() {
                        cancelled.store(true, Ordering::Relaxed);
                        return;
                    }
                    let _ = s.flush();
                }
                let mut sent_role = false;
                while let Ok(ev) = ev_rx.recv() {
                    match ev {
                        StreamEv::Delta(delta) => {
                            if live_sse && !delta.is_empty() {
                                let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                                let ev_s = format!(
                                    "data: {{\"id\":\"brane-1\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{{role_part}\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                                    json_esc(&model), json_esc(&delta)
                                );
                                if s.write_all(ev_s.as_bytes()).is_err() {
                                    cancelled.store(true, Ordering::Relaxed);
                                    return;
                                }
                                let _ = s.flush();
                            }
                        }
                        StreamEv::Done { full_text, prefill_toks, gen_toks } => {
                            let (clean_text, tcalls) = if has_tools { extract_tool_calls(&full_text) } else { (full_text, Vec::new()) };
                            let finish_reason = if !tcalls.is_empty() { "tool_calls" } else { "stop" };
                            let tc_json = if tcalls.is_empty() {
                                String::new()
                            } else {
                                let items: Vec<String> = tcalls.iter().enumerate().map(|(idx, tc)| {
                                    format!(
                                        "{{\"index\":{idx},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                                        json_esc(&tc.id), json_esc(&tc.name), json_esc(&tc.arguments)
                                    )
                                }).collect();
                                format!("[{}]", items.join(","))
                            };
                            if is_stream {
                                if !live_sse {
                                    let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
                                    if !clean_text.is_empty() {
                                        let ev_s = format!(
                                            "data: {{\"id\":\"brane-1\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                                            json_esc(&model), json_esc(&clean_text)
                                        );
                                        let _ = s.write_all(ev_s.as_bytes());
                                    }
                                    if !tcalls.is_empty() {
                                        let ev_s = format!(
                                            "data: {{\"id\":\"brane-1\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"tool_calls\":{tc_json}}},\"finish_reason\":null}}]}}\n\n",
                                            json_esc(&model)
                                        );
                                        let _ = s.write_all(ev_s.as_bytes());
                                    }
                                }
                                let ev_done = format!(
                                    "data: {{\"id\":\"brane-1\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{prefill_toks},\"completion_tokens\":{gen_toks},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                                    json_esc(&model), prefill_toks + gen_toks
                                );
                                let _ = s.write_all(ev_done.as_bytes());
                                let _ = s.flush();
                            } else {
                                let msg_json = if tcalls.is_empty() {
                                    format!("{{\"role\":\"assistant\",\"content\":\"{}\"}}", json_esc(&clean_text))
                                } else {
                                    let c_field = if clean_text.is_empty() { "null".to_string() } else { format!("\"{}\"", json_esc(&clean_text)) };
                                    format!("{{\"role\":\"assistant\",\"content\":{c_field},\"tool_calls\":{tc_json}}}")
                                };
                                let resp = format!(
                                    "{{\"id\":\"brane-1\",\"object\":\"chat.completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{msg_json},\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{prefill_toks},\"completion_tokens\":{gen_toks},\"total_tokens\":{}}}}}",
                                    json_esc(&model), prefill_toks + gen_toks
                                );
                                let http = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len());
                                let _ = s.write_all(http.as_bytes());
                            }
                            let _ = s.shutdown(std::net::Shutdown::Both);
                            break;
                        }
                    }
                }
            });
        }
    });

    let mount = |target: usize,
                 current: &mut usize,
                 parked: &mut Option<SlotGpuState>,
                 gpu_slots: &mut [Option<SlotGpuState>],
                 engine: &mut Qwen4HipEngine,
                 ws: &mut FastWorkspace,
                 mtp: &mut Option<MtpHip>| {
        if *current == usize::MAX {
            let incoming = gpu_slots[target].take().unwrap();
            let outgoing = swap_mounted_slot(engine, ws, mtp, incoming);
            *parked = Some(outgoing);
            *current = target;
        } else if target != *current {
            let incoming = gpu_slots[target].take().unwrap();
            let outgoing = swap_mounted_slot(engine, ws, mtp, incoming);
            gpu_slots[*current] = Some(outgoing);
            *current = target;
        }
    };

    let unmount_all = |current: &mut usize,
                       parked: &mut Option<SlotGpuState>,
                       gpu_slots: &mut [Option<SlotGpuState>],
                       engine: &mut Qwen4HipEngine,
                       ws: &mut FastWorkspace,
                       mtp: &mut Option<MtpHip>| {
        if *current != usize::MAX {
            let incoming = parked.take().unwrap();
            let outgoing = swap_mounted_slot(engine, ws, mtp, incoming);
            gpu_slots[*current] = Some(outgoing);
            *current = usize::MAX;
        }
    };

    // Main GPU concurrent scheduler: Dead-client drop + GPU Prefix Snapshot + Chunked Prefill Interleaving + Cross-Slot Batched M=8/M=16 Decode
    loop {
        // 0. Drop any cancelled prefilling/decoding jobs immediately
        for sidx in 0..n_slots {
            if let Some(pf) = &prefilling[sidx] {
                if pf.cancelled.load(Ordering::Relaxed) {
                    eprintln!("[serve slot={sidx}] dropped cancelled prefill at {}/{} tok", pf.offset, pf.ids.len());
                    prefilling[sidx] = None;
                }
            }
            if let Some(ac) = &active[sidx] {
                if ac.cancelled.load(Ordering::Relaxed) {
                    eprintln!("[serve slot={sidx}] dropped cancelled stream at {} gen tok", ac.out_ids.len());
                    active[sidx] = None;
                }
            }
        }

        // 1. Admit waiting requests into idle slots (restoring GPU prefix snapshot if matched!)
        loop {
            let Some(idle_idx) = (0..n_slots).find(|&i| active[i].is_none() && prefilling[i].is_none()) else {
                break;
            };
            let any_busy = (0..n_slots).any(|i| active[i].is_some() || prefilling[i].is_some());
            let incoming = if any_busy {
                match req_rx.try_recv() {
                    Ok(r) => r,
                    Err(_) => break,
                }
            } else {
                match req_rx.recv() {
                    Ok(r) => {
                        // Coalesce concurrent multi-shard burst arriving over LAN/Tailscale (~1-3 ms jitter)
                        std::thread::sleep(std::time::Duration::from_millis(4));
                        r
                    }
                    Err(_) => return,
                }
            };
            if incoming.cancelled.load(Ordering::Relaxed) {
                eprintln!("[serve] skipped already-disconnected queued request before prefill");
                continue;
            }

            mount(idle_idx, &mut current_slot, &mut parked_state, &mut gpu_slots, engine, ws, mtp);
            engine.slot.reset();
            if let Some(ple) = engine.ple.as_mut() { ple.reset(); }
            if let Some(m) = mtp.as_mut() { m.reset(); }

            let prompt = &incoming.creq.formatted_prompt;
            let formatted = if prompt.starts_with("<|im_start|>") {
                prompt.to_string()
            } else {
                format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            };
            let ids = tok.encode(&formatted).unwrap_or_else(|_| vec![248045]);
            let needed_seq = (ids.len() + incoming.creq.max_tokens + 64).min(max_seq);
            if needed_seq > engine.slot.max_seq {
                let new_cap = needed_seq.next_power_of_two().min(max_seq);
                let kv_elems = new_cap * hip::engine::QSA_KV_HEADS * hip::engine::QSA_HEAD_DIM;
                for q in 0..10 {
                    engine.slot.qsa_k[q] = hip::GpuBuf::<u16>::alloc(kv_elems);
                    engine.slot.qsa_v[q] = hip::GpuBuf::<u16>::alloc(kv_elems);
                }
                engine.slot.max_seq = new_cap;
                engine.decode_graph = None;
                ws.m4_graph = None;
                ws.m4_graph_ctx = 0;
                ws.m8_graph = None;
                ws.m16_graph = None;
                ws.batch_m8_graphs.clear();
                ws.batch_m16_graphs.clear();
                ws.batch_m2_graphs.clear();
                if let Some(m) = mtp.as_mut() {
                    m.k_cache = hip::GpuBuf::<u16>::alloc(kv_elems);
                    m.v_cache = hip::GpuBuf::<u16>::alloc(kv_elems);
                    m.max_seq = new_cap;
                    m.draft1_graph = None;
                    m.draft1_graph_full = None;
                    m.draft3_graph = None;
                    m.draft3_graph_full = None;
                }
                eprintln!("[serve slot={idle_idx}] elastically grew slot KV cache -> {new_cap} tokens");
            }
            if let Some(m) = mtp.as_mut() {
                let prompt_oob = ids.iter().filter(|&&t| t >= 81920 && t < 248000).count();
                m.use_shortlist = prompt_oob < 2;
            }

            // Check Exact-Prefix GPU Snapshot first (bit-exact MTP + KV replay up to 16K!), then 2K..16K rungs
            let mut matched_offset = 0usize;
            let mut prefill_s_init = 0.0f64;
            if let Some(es) = exact_snap.as_ref() {
                let r = es.rung_len;
                if r > 0 && es.tokens.len() == r + 1 && ids.len() >= r + 1 && ids[..r + 1] == es.tokens[..] {
                    let t_rst = Instant::now();
                    unsafe { es.restore_into_mounted(engine, mtp); }
                    engine.stream.sync();
                    matched_offset = r;
                    prefill_s_init = t_rst.elapsed().as_secs_f64();
                }
            }
            if matched_offset == 0 {
                for entry in prefix_rungs.iter().rev() {
                    let r = entry.rung_len;
                    if entry.tokens.len() == r && ids.len() >= r + 16 && ids[..r] == entry.tokens[..] {
                        let t_rst = Instant::now();
                        unsafe { entry.restore_into_mounted(engine, mtp); }
                        engine.stream.sync();
                        matched_offset = r;
                        prefill_s_init = t_rst.elapsed().as_secs_f64();
                        break;
                    }
                }
            }

            prefilling[idle_idx] = Some(PrefillJob {
                creq: incoming.creq,
                tx: incoming.tx,
                cancelled: incoming.cancelled,
                ids,
                offset: matched_offset,
                cached_prefix_toks: matched_offset,
                prefill_s: prefill_s_init,
            });
        }

        // 2. Interleaved Chunked Prefill:
        //    - When no decode slots are active (cold multi-shard wave), keep advancing the SAME leading slot
        //      until it finishes so it populates all shared PrefixRungs (2048..16384) + ExactSnap FIRST, and latecomer slots
        //      at offset == 0 dynamically restore the newly populated snapshot in ~1ms instead of duplicating prefill!
        //    - When decode slots ARE active, advance at most ONE 1024-tok prefill chunk per tick so decode never stalls!
        let has_active_decode = active.iter().any(|a| a.is_some());
        let pf_chunk_size = if has_active_decode { SERVE_PF_CHUNK } else { hip::fast_ops::PREFILL_MAX_CHUNK };
        // Prefer continuing a slot that already has offset > 0 when !has_active_decode (leader-first rung warmup!)
        let start_search = if !has_active_decode {
            (0..n_slots)
                .find(|&i| prefilling[i].as_ref().map(|j| j.offset > 0).unwrap_or(false))
                .unwrap_or(pf_rr)
        } else {
            pf_rr
        };
        for step_off in 0..n_slots {
            let sidx = (start_search + step_off) % n_slots;
            let Some(mut job) = prefilling[sidx].take() else { continue };
            if has_active_decode {
                pf_rr = (sidx + 1) % n_slots;
            } else {
                pf_rr = sidx;
            }
            if job.cancelled.load(Ordering::Relaxed) {
                break;
            }
            mount(sidx, &mut current_slot, &mut parked_state, &mut gpu_slots, engine, ws, mtp);

            let total = job.ids.len();
            // Dynamic relay teleport: if any peer slot in this wave just populated a higher matching GPU Prefix Snapshot, jump directly to it in ~1ms!
            if let Some(es) = exact_snap.as_ref() {
                let r = es.rung_len;
                if r > job.offset && es.tokens.len() == r + 1 && total >= r + 1 && job.ids[..r + 1] == es.tokens[..] {
                    let t_rst = Instant::now();
                    unsafe { es.restore_into_mounted(engine, mtp); }
                    engine.stream.sync();
                    job.prefill_s += t_rst.elapsed().as_secs_f64();
                    job.offset = r;
                    job.cached_prefix_toks = r;
                }
            }
            for entry in prefix_rungs.iter().rev() {
                let r = entry.rung_len;
                if r > job.offset && entry.tokens.len() == r && total >= r + 16 && job.ids[..r] == entry.tokens[..] {
                    let t_rst = Instant::now();
                    unsafe { entry.restore_into_mounted(engine, mtp); }
                    engine.stream.sync();
                    job.prefill_s += t_rst.elapsed().as_secs_f64();
                    job.offset = r;
                    job.cached_prefix_toks = r;
                    break;
                }
            }
            // Stop at exact prefix-cache rung boundary (2048..16384) if an unpopulated/different rung lies inside this chunk
            let mut next_end = (job.offset + pf_chunk_size).min(total);
            for entry in &prefix_rungs {
                let r = entry.rung_len;
                if r > job.offset && r <= next_end && r + 32 <= total {
                    if entry.tokens.len() != r || entry.tokens[..] != job.ids[..r] {
                        next_end = r;
                        break;
                    }
                }
            }
            let want_exact_capture = exact_snap.as_ref().map(|es| {
                total >= 256
                    && (total - 1) <= es.cap_len
                    && job.offset < total - 1
                    && (es.rung_len != total - 1 || es.tokens.len() != total || es.tokens[..] != job.ids[..total])
            }).unwrap_or(false);
            if want_exact_capture && next_end == total {
                next_end = total - 1;
            }

            let t_pf = Instant::now();
            let mut cur = unsafe {
                prefill_tokens_range_all(
                    engine,
                    ws,
                    &job.ids,
                    job.offset,
                    next_end,
                    None,
                    if use_spec { mtp.as_mut() } else { None },
                )
            };
            job.prefill_s += t_pf.elapsed().as_secs_f64();
            job.offset = next_end;

            // Capture GPU Prefix Snapshot if we just landed on a rung boundary!
            if job.offset + 32 <= total {
                if let Some(entry) = prefix_rungs.iter_mut().find(|e| e.rung_len == job.offset) {
                    if entry.tokens.len() != job.offset || entry.tokens[..] != job.ids[..job.offset] {
                        unsafe { entry.capture_from_mounted(&job.ids[..job.offset], engine, mtp); }
                        engine.stream.sync();
                    }
                }
            }
            // Capture Exact-Prefix GPU Snapshot at (total - 1) and immediately evaluate final token in same tick!
            if want_exact_capture && job.offset == total - 1 {
                let t_cap = Instant::now();
                if let Some(es) = exact_snap.as_mut() {
                    unsafe { es.capture_dynamic(total - 1, &job.ids[..total], engine, mtp); }
                    engine.stream.sync();
                }
                cur = unsafe {
                    prefill_tokens_range_all(
                        engine,
                        ws,
                        &job.ids,
                        total - 1,
                        total,
                        None,
                        if use_spec { mtp.as_mut() } else { None },
                    )
                };
                job.prefill_s += t_cap.elapsed().as_secs_f64();
                job.offset = total;
            }

            if job.offset >= total {
                let mut ngram = NgramDrafter::new();
                let prompt_i64: Vec<i64> = job.ids.iter().map(|&t| t as i64).collect();
                ngram.append(&prompt_i64);
                let mut slot_req = ActiveSlot {
                    creq: job.creq,
                    tx: job.tx,
                    cancelled: job.cancelled,
                    cur,
                    out_ids: Vec::with_capacity(256),
                    emitted_bytes: 0,
                    prefill_toks: total,
                    cached_prefix_toks: job.cached_prefix_toks,
                    prefill_s: job.prefill_s,
                    t0: Instant::now(),
                    oob_hits: 0,
                    spec_rounds: 0,
                    spec_accepted: 0,
                    ema_acc_rate: 0.70,
                    ngram,
                    ngram_cooldown: 0,
                    ngram_gear: 0,
                    ngram_rounds: 0,
                    ngram_accepted: 0,
                    ngram16_rounds: 0,
                    ngram16_accepted: 0,
                };
                if slot_req.cur == EOS_IM_END || slot_req.cur == EOS_EOT || slot_req.creq.max_tokens == 0 {
                    let _ = slot_req.tx.send(StreamEv::Done {
                        full_text: String::new(),
                        prefill_toks: slot_req.prefill_toks,
                        gen_toks: 0,
                    });
                } else {
                    slot_req.out_ids.push(slot_req.cur);
                    slot_req.ngram.append(&[slot_req.cur as i64]);
                    let full = tok.decode(&slot_req.out_ids);
                    if !full.is_empty() && !full.contains('\u{FFFD}') {
                        slot_req.emitted_bytes = full.len();
                        if slot_req.tx.send(StreamEv::Delta(full)).is_err() {
                            break;
                        }
                    }
                    if slot_req.out_ids.len() >= slot_req.creq.max_tokens {
                        let full_text = tok.decode(&slot_req.out_ids);
                        let _ = slot_req.tx.send(StreamEv::Done {
                            full_text,
                            prefill_toks: slot_req.prefill_toks,
                            gen_toks: slot_req.out_ids.len(),
                        });
                    } else {
                        active[sidx] = Some(slot_req);
                    }
                }
            } else {
                prefilling[sidx] = Some(job);
            }
            // Only advance 1 prefill chunk per tick when decode slots are active so decode stays smooth!
            if has_active_decode {
                break;
            }
        }

        // 3. Advance all active decoding slots:
        //    - 5..=8 spec-eligible slots: Cross-Slot Batched M=16 (2 tok/slot) single-weight-pass MTP/N-gram verify!
        //    - 2..=4 spec-eligible slots: Cross-Slot Batched M=8 (2 slots) or M=16 (3-4 slots) 4 tok/slot single-weight-pass verify!
        //    - 1 slot (or non-spec fallback): HipGraphExec 3-gear M=4/M=8/M=16 single-slot fast path.
        let active_indices: Vec<usize> = (0..n_slots).filter(|&i| active[i].is_some()).collect();
        if active_indices.is_empty() {
            continue;
        }

        // Adaptive C=5..8 gear selector:
        // - High-acceptance workloads (Edit/Code: >=50% active N-gram 3-tok hits OR mean EMA accept rate >= 0.87,
        //   hysteresis down at < 0.82) -> split into chunks(4) for 2x(4x4) M=16 (~220-245 tok/s).
        // - General workloads (Prose/JSON) -> single-pass chunks(8) 8x2 M=16 (~180-195 tok/s).
        let mut prefer_m4_split = false;
        if active_indices.len() >= 5 && use_spec && mtp.is_some() {
            let mut ng3_hits = 0usize;
            let mut ema_sum = 0.0f32;
            let mut ema_cnt = 0usize;
            for &sidx in &active_indices {
                if let Some(req) = active[sidx].as_ref() {
                    if req.ngram_cooldown == 0 && req.prefill_toks >= 192 {
                        if let Some(prop) = req.ngram.propose(3) {
                            if prop.matched_n >= 5 && prop.tokens.len() == 3 {
                                ng3_hits += 1;
                            }
                        }
                    }
                    if req.spec_rounds >= 3 {
                        ema_sum += req.ema_acc_rate;
                        ema_cnt += 1;
                    }
                }
            }
            let mean_ema = if ema_cnt > 0 { ema_sum / ema_cnt as f32 } else { 0.0 };
            if ng3_hits * 2 >= active_indices.len() {
                high_acc_c8_mode = true;
            } else if ema_cnt >= 3 {
                if !high_acc_c8_mode && mean_ema >= 0.87 {
                    high_acc_c8_mode = true;
                } else if high_acc_c8_mode && mean_ema < 0.82 {
                    high_acc_c8_mode = false;
                }
            }
            prefer_m4_split = high_acc_c8_mode;
        } else {
            high_acc_c8_mode = false;
        }
        let chunk_cap = if prefer_m4_split { 4 } else { 8 };

        for chunk in active_indices.chunks(chunk_cap) {
            // Check if 5..=8 slots can run single-weight-pass M=16 (2 tok/slot)
            let can_cross_batch_m2 = chunk.len() >= 5 && use_spec && mtp.is_some() && {
                chunk.iter().all(|&sidx| {
                    let (pos, sl_max) = if current_slot == sidx {
                        (engine.slot.pos, engine.slot.max_seq)
                    } else {
                        let st = &gpu_slots[sidx].as_ref().unwrap().slot;
                        (st.pos, st.max_seq)
                    };
                    pos + 2 <= sl_max
                })
            };

            if can_cross_batch_m2 {
                // 3a-m2. Draft 1 token per slot: zero-cost CPU N-gram (>=5-gram match) first, else 1-step GPU MTP (~0.6 ms/slot)
                let mut cands: Vec<[u32; 4]> = Vec::with_capacity(chunk.len());
                let mut used_ngram: Vec<bool> = Vec::with_capacity(chunk.len());
                for &sidx in chunk {
                    let ng_cand = {
                        let req = active[sidx].as_mut().unwrap();
                        let cur_tok = req.cur;
                        if req.ngram_cooldown == 0 && req.prefill_toks >= 192 {
                            req.ngram.propose(1).and_then(|prop| {
                                if prop.matched_n >= 5
                                    && prop.tokens.len() == 1
                                    && prop.tokens[0] >= 0
                                    && (prop.tokens[0] as usize) < hip::engine::VOCAB_SIZE
                                {
                                    Some([cur_tok, prop.tokens[0] as u32, 0, 0])
                                } else {
                                    None
                                }
                            })
                        } else {
                            req.ngram_cooldown = req.ngram_cooldown.saturating_sub(1);
                            None
                        }
                    };
                    if let Some(c2) = ng_cand {
                        cands.push(c2);
                        used_ngram.push(true);
                    } else {
                        let cur_tok = active[sidx].as_ref().unwrap().cur;
                        mount(sidx, &mut current_slot, &mut parked_state, &mut gpu_slots, engine, ws, mtp);
                        let start_pos = engine.slot.pos;
                        let d1 = unsafe { mtp.as_mut().unwrap().draft_1(engine, &ws.fk, cur_tok, start_pos) };
                        cands.push([cur_tok, d1, 0, 0]);
                        used_ngram.push(false);
                    }
                }

                // 3b-m2. Unmount all slots and verify ALL 5..=8 slots (2 tok/slot = M=16) in ONE single weight pass!
                unmount_all(&mut current_slot, &mut parked_state, &mut gpu_slots, engine, ws, mtp);
                let mut taken_states: Vec<SlotGpuState> = chunk
                    .iter()
                    .map(|&sidx| gpu_slots[sidx].take().unwrap())
                    .collect();

                let outcomes = {
                    let mut inputs: Vec<BatchedSlotInput<'_>> = taken_states
                        .iter_mut()
                        .enumerate()
                        .map(|(b, st)| BatchedSlotInput {
                            slot: &mut st.slot,
                            ple_conv: st.ple_conv_state.as_mut(),
                            ple_prev2: &mut st.ple_prev2,
                            cand: cands[b],
                        })
                        .collect();
                    unsafe { step_slots_batched_m2(engine, ws, &mut inputs) }
                };

                for (&sidx, st) in chunk.iter().zip(taken_states.into_iter()) {
                    gpu_slots[sidx] = Some(st);
                }

                // 3c-m2. Update each slot's MTP drafter from ws.h_stream[(b * 2 + ...) * HC_DIM] and stream tokens!
                for (b, &sidx) in chunk.iter().enumerate() {
                    let mut req = match active[sidx].take() {
                        Some(r) => r,
                        None => continue,
                    };
                    let out = outcomes[b];
                    let cand = cands[b];
                    let row_off = b * 2;

                    mount(sidx, &mut current_slot, &mut parked_state, &mut gpu_slots, engine, ws, mtp);
                    if let Some(m) = mtp.as_mut() {
                        if out.next_tok >= 81920 && out.next_tok < 248000 {
                            req.oob_hits += 1;
                            if req.oob_hits >= 2 { m.use_shortlist = false; }
                        } else if out.n_acc >= 2 {
                            req.oob_hits = 0;
                        }
                        unsafe {
                            if used_ngram[b] {
                                sync_mtp_kv_after_m8(engine, ws, m, &cand[..out.n_acc], out.start_pos, row_off);
                            } else {
                                if out.n_acc == 2 {
                                    let m0 = (ws.h_stream.as_ptr() as *const f32)
                                        .add(row_off * hip::engine::HC_DIM)
                                        as *const std::ffi::c_void;
                                    m.kv_step(engine, m0, cand[1], out.start_pos);
                                }
                                let m_last = (ws.h_stream.as_ptr() as *const f32)
                                    .add((row_off + out.n_acc - 1) * hip::engine::HC_DIM)
                                    as *const std::ffi::c_void;
                                m.set_multi_from_dev(engine, m_last);
                            }
                        }
                    }
                    if used_ngram[b] {
                        req.ngram_cooldown = if out.n_acc == 2 { 0 } else { 2 };
                        req.ngram_rounds += 1;
                        req.ngram_accepted += out.n_acc;
                    }

                    let mut finished = false;
                    req.spec_rounds += 1;
                    req.spec_accepted += out.n_acc;
                    req.ema_acc_rate = req.ema_acc_rate * 0.82 + ((out.n_acc - 1) as f32) * 0.18;
                    for k in 1..out.n_acc {
                        let t = cand[k];
                        if t == EOS_IM_END || t == EOS_EOT || req.out_ids.len() >= req.creq.max_tokens {
                            finished = true;
                            break;
                        }
                        req.out_ids.push(t);
                        req.ngram.append(&[t as i64]);
                    }
                    if !finished {
                        if out.next_tok == EOS_IM_END || out.next_tok == EOS_EOT || req.out_ids.len() >= req.creq.max_tokens {
                            finished = true;
                        } else {
                            req.cur = out.next_tok;
                            req.out_ids.push(out.next_tok);
                            req.ngram.append(&[out.next_tok as i64]);
                            if req.out_ids.len() >= req.creq.max_tokens {
                                finished = true;
                            }
                        }
                    }

                    let full = tok.decode(&req.out_ids);
                    if full.len() > req.emitted_bytes && !full[req.emitted_bytes..].contains('\u{FFFD}') {
                        let delta = full[req.emitted_bytes..].to_string();
                        req.emitted_bytes = full.len();
                        if req.tx.send(StreamEv::Delta(delta)).is_err() {
                            finished = true;
                        }
                    }

                    if finished {
                        let gen_s = req.t0.elapsed().as_secs_f64();
                        let tps = if gen_s > 0.0 { req.out_ids.len() as f64 / gen_s } else { 0.0 };
                        let avg_acc = if req.spec_rounds > 0 { req.spec_accepted as f64 / req.spec_rounds as f64 } else { 1.0 };
                        let eff_pf_toks = req.prefill_toks.saturating_sub(req.cached_prefix_toks);
                        println!(
                            "[serve slot={sidx} batch={}m2] pf={}/{} tok (cached={}, {:.2}s, {:.0} eff_tok/s) | gen={} tok in {:.2}s ({:.1} tok/s, avg_acc={:.2}, tools={}, stream={})",
                            chunk.len(),
                            eff_pf_toks,
                            req.prefill_toks,
                            req.cached_prefix_toks,
                            req.prefill_s,
                            eff_pf_toks as f64 / req.prefill_s.max(1e-6),
                            req.out_ids.len(),
                            gen_s,
                            tps,
                            avg_acc,
                            req.creq.has_tools,
                            req.creq.stream
                        );
                        let _ = req.tx.send(StreamEv::Done {
                            full_text: full,
                            prefill_toks: req.prefill_toks,
                            gen_toks: req.out_ids.len(),
                        });
                    } else {
                        active[sidx] = Some(req);
                    }
                }
                continue;
            }

            // Check if all slots in `chunk` (len 2..=4) are spec-eligible
            let can_cross_batch = (2..=4).contains(&chunk.len()) && use_spec && mtp.is_some() && {
                chunk.iter().all(|&sidx| {
                    let (pos, sl_max) = if current_slot == sidx {
                        (engine.slot.pos, engine.slot.max_seq)
                    } else {
                        let st = &gpu_slots[sidx].as_ref().unwrap().slot;
                        (st.pos, st.max_seq)
                    };
                    pos + 4 <= sl_max
                })
            };

            if can_cross_batch {
                // 3a. Draft 3 tokens per slot: zero-cost CPU N-gram (>=6-gram match) first, else 1-layer GPU MTP (~1.8 ms/slot)
                let mut cands: Vec<[u32; 4]> = Vec::with_capacity(chunk.len());
                let mut used_ngram: Vec<bool> = Vec::with_capacity(chunk.len());
                for &sidx in chunk {
                    let ng_cand = {
                        let req = active[sidx].as_mut().unwrap();
                        let cur_tok = req.cur;
                        if req.ngram_cooldown == 0 && req.prefill_toks >= 192 {
                            req.ngram.propose(3).and_then(|prop| {
                                if prop.matched_n >= 5
                                    && prop.tokens.len() == 3
                                    && prop.tokens.iter().all(|&t| t >= 0 && (t as usize) < hip::engine::VOCAB_SIZE)
                                {
                                    Some([
                                        cur_tok,
                                        prop.tokens[0] as u32,
                                        prop.tokens[1] as u32,
                                        prop.tokens[2] as u32,
                                    ])
                                } else {
                                    None
                                }
                            })
                        } else {
                            req.ngram_cooldown = req.ngram_cooldown.saturating_sub(1);
                            None
                        }
                    };
                    if let Some(c4) = ng_cand {
                        cands.push(c4);
                        used_ngram.push(true);
                    } else {
                        let cur_tok = active[sidx].as_ref().unwrap().cur;
                        mount(sidx, &mut current_slot, &mut parked_state, &mut gpu_slots, engine, ws, mtp);
                        let start_pos = engine.slot.pos;
                        let d3 = unsafe { mtp.as_mut().unwrap().draft_3(engine, &ws.fk, cur_tok, start_pos) };
                        cands.push([cur_tok, d3[0], d3[1], d3[2]]);
                        used_ngram.push(false);
                    }
                }

                // 3b. Unmount all slots into `gpu_slots`, take the `chunk` states, and verify ALL 2..=4 slots in ONE weight pass!
                unmount_all(&mut current_slot, &mut parked_state, &mut gpu_slots, engine, ws, mtp);
                let mut taken_states: Vec<SlotGpuState> = chunk
                    .iter()
                    .map(|&sidx| gpu_slots[sidx].take().unwrap())
                    .collect();

                let outcomes = {
                    let mut inputs: Vec<BatchedSlotInput<'_>> = taken_states
                        .iter_mut()
                        .enumerate()
                        .map(|(b, st)| BatchedSlotInput {
                            slot: &mut st.slot,
                            ple_conv: st.ple_conv_state.as_mut(),
                            ple_prev2: &mut st.ple_prev2,
                            cand: cands[b],
                        })
                        .collect();
                    unsafe { step_slots_batched_m4(engine, ws, &mut inputs) }
                };

                for (&sidx, st) in chunk.iter().zip(taken_states.into_iter()) {
                    gpu_slots[sidx] = Some(st);
                }

                // 3c. Update each slot's MTP drafter from ws.h_stream[(b * 4 + ...) * HC_DIM] and stream tokens!
                for (b, &sidx) in chunk.iter().enumerate() {
                    let mut req = match active[sidx].take() {
                        Some(r) => r,
                        None => continue,
                    };
                    let out = outcomes[b];
                    let cand = cands[b];
                    let row_off = b * 4;

                    mount(sidx, &mut current_slot, &mut parked_state, &mut gpu_slots, engine, ws, mtp);
                    if let Some(m) = mtp.as_mut() {
                        if out.next_tok >= 81920 && out.next_tok < 248000 {
                            req.oob_hits += 1;
                            if req.oob_hits >= 2 { m.use_shortlist = false; }
                        } else if out.n_acc >= 2 {
                            req.oob_hits = 0;
                        }
                        unsafe {
                            if used_ngram[b] {
                                sync_mtp_kv_after_m8(engine, ws, m, &cand[..out.n_acc], out.start_pos, row_off);
                            } else {
                                if out.n_acc == 4 {
                                    let m2 = (ws.h_stream.as_ptr() as *const f32)
                                        .add((row_off + 2) * hip::engine::HC_DIM)
                                        as *const std::ffi::c_void;
                                    m.kv_step(engine, m2, cand[3], out.start_pos + 2);
                                }
                                let m_last = (ws.h_stream.as_ptr() as *const f32)
                                    .add((row_off + out.n_acc - 1) * hip::engine::HC_DIM)
                                    as *const std::ffi::c_void;
                                m.set_multi_from_dev(engine, m_last);
                            }
                        }
                    }
                    if used_ngram[b] {
                        req.ngram_cooldown = if out.n_acc >= 3 { 0 } else { 2 };
                        req.ngram_rounds += 1;
                        req.ngram_accepted += out.n_acc;
                    }

                    let mut finished = false;
                    req.spec_rounds += 1;
                    req.spec_accepted += out.n_acc;
                    req.ema_acc_rate = req.ema_acc_rate * 0.82 + (((out.n_acc - 1) as f32) / 3.0) * 0.18;
                    for k in 1..out.n_acc {
                        let t = cand[k];
                        if t == EOS_IM_END || t == EOS_EOT || req.out_ids.len() >= req.creq.max_tokens {
                            finished = true;
                            break;
                        }
                        req.out_ids.push(t);
                        req.ngram.append(&[t as i64]);
                    }
                    if !finished {
                        if out.next_tok == EOS_IM_END || out.next_tok == EOS_EOT || req.out_ids.len() >= req.creq.max_tokens {
                            finished = true;
                        } else {
                            req.cur = out.next_tok;
                            req.out_ids.push(out.next_tok);
                            req.ngram.append(&[out.next_tok as i64]);
                            if req.out_ids.len() >= req.creq.max_tokens {
                                finished = true;
                            }
                        }
                    }

                    let full = tok.decode(&req.out_ids);
                    if full.len() > req.emitted_bytes && !full[req.emitted_bytes..].contains('\u{FFFD}') {
                        let delta = full[req.emitted_bytes..].to_string();
                        req.emitted_bytes = full.len();
                        if req.tx.send(StreamEv::Delta(delta)).is_err() {
                            finished = true;
                        }
                    }

                    if finished {
                        let gen_s = req.t0.elapsed().as_secs_f64();
                        let tps = if gen_s > 0.0 { req.out_ids.len() as f64 / gen_s } else { 0.0 };
                        let avg_acc = if req.spec_rounds > 0 { req.spec_accepted as f64 / req.spec_rounds as f64 } else { 1.0 };
                        let eff_pf_toks = req.prefill_toks.saturating_sub(req.cached_prefix_toks);
                        println!(
                            "[serve slot={sidx} batch={}] pf={}/{} tok (cached={}, {:.2}s, {:.0} eff_tok/s) | gen={} tok in {:.2}s ({:.1} tok/s, avg_acc={:.2}, tools={}, stream={})",
                            chunk.len(),
                            eff_pf_toks,
                            req.prefill_toks,
                            req.cached_prefix_toks,
                            req.prefill_s,
                            eff_pf_toks as f64 / req.prefill_s.max(1e-6),
                            req.out_ids.len(),
                            gen_s,
                            tps,
                            avg_acc,
                            req.creq.has_tools,
                            req.creq.stream
                        );
                        let _ = req.tx.send(StreamEv::Done {
                            full_text: full,
                            prefill_toks: req.prefill_toks,
                            gen_toks: req.out_ids.len(),
                        });
                    } else {
                        active[sidx] = Some(req);
                    }
                }
                continue;
            }

            // Single-slot (or fallback) path
            for &sidx in chunk {
                let mut req = match active[sidx].take() {
                    Some(r) => r,
                    None => continue,
                };
                mount(sidx, &mut current_slot, &mut parked_state, &mut gpu_slots, engine, ws, mtp);

                let mut finished = false;
                // 3-Gear Dynamic Auto-Transmission (Single-Slot Hybrid):
                // - Gear 3 (M=16): Zero-draft-cost N-gram M=16 HipGraph when >=8-gram match or upshifted from M=8 (15 draft tokens).
                // - Gear 2 (M=8):  Zero-draft-cost N-gram M=8 HipGraph when >=5-gram match (7 draft tokens).
                // - Gear 1 (M=4):  Fast HipGraph M=4 MTP speculative gear for general tokens (instant cooldown on divergence).
                enum NgramGearCand {
                    M16([u32; 16]),
                    M8([u32; 8]),
                }
                let ngram_cand: Option<NgramGearCand> = if use_spec
                    && chunk.len() == 1
                    && req.ngram_cooldown == 0
                    && req.prefill_toks >= 192
                {
                    req.ngram.propose(15).and_then(|prop| {
                        let valid_all = prop.tokens.iter().all(|&t| t >= 0 && (t as usize) < hip::engine::VOCAB_SIZE);
                        if !valid_all {
                            return None;
                        }
                        if (prop.matched_n >= 8 || req.ngram_gear >= 1)
                            && prop.matched_n >= 5
                            && prop.tokens.len() == 15
                            && engine.slot.pos + 16 <= engine.slot.max_seq
                        {
                            let mut c = [0u32; 16];
                            c[0] = req.cur;
                            for i in 0..15 {
                                c[i + 1] = prop.tokens[i] as u32;
                            }
                            Some(NgramGearCand::M16(c))
                        } else if prop.matched_n >= 5
                            && prop.tokens.len() >= 7
                            && engine.slot.pos + 8 <= engine.slot.max_seq
                        {
                            Some(NgramGearCand::M8([
                                req.cur,
                                prop.tokens[0] as u32,
                                prop.tokens[1] as u32,
                                prop.tokens[2] as u32,
                                prop.tokens[3] as u32,
                                prop.tokens[4] as u32,
                                prop.tokens[5] as u32,
                                prop.tokens[6] as u32,
                            ]))
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };

                if let Some(NgramGearCand::M16(cand16)) = ngram_cand {
                    let start_pos = engine.slot.pos;
                    let verify = unsafe { step_tokens_m16(engine, ws, &cand16) };
                    let mut n_acc = 1usize;
                    let mut next_tok = verify[0];
                    for k in 0..15 {
                        if verify[k] == cand16[k + 1] {
                            n_acc += 1;
                            next_tok = verify[k + 1];
                        } else {
                            break;
                        }
                    }
                    unsafe { commit_m16(engine, ws, n_acc); }
                    if let Some(ple) = engine.ple.as_mut() {
                        unsafe { ple.rollback_and_replay(&engine.stream, n_acc, &cand16); }
                    }
                    if let Some(m) = mtp.as_mut() {
                        if next_tok >= 81920 && next_tok < 248000 {
                            req.oob_hits += 1;
                            if req.oob_hits >= 2 { m.use_shortlist = false; }
                        } else if n_acc >= 2 {
                            req.oob_hits = 0;
                        }
                        unsafe {
                            sync_mtp_kv_after_m8(engine, ws, m, &cand16[..n_acc], start_pos, 0);
                        }
                    }
                    if n_acc >= 12 {
                        req.ngram_gear = 1;
                        req.ngram_cooldown = 0;
                    } else if n_acc >= 6 {
                        req.ngram_gear = 0;
                        req.ngram_cooldown = 0;
                    } else {
                        req.ngram_gear = 0;
                        req.ngram_cooldown = 3;
                    }
                    req.spec_rounds += 1;
                    req.spec_accepted += n_acc;
                    req.ngram16_rounds += 1;
                    req.ngram16_accepted += n_acc;
                    for k in 1..n_acc {
                        let t = cand16[k];
                        if t == EOS_IM_END || t == EOS_EOT || req.out_ids.len() >= req.creq.max_tokens {
                            finished = true;
                            break;
                        }
                        req.out_ids.push(t);
                        req.ngram.append(&[t as i64]);
                    }
                    if !finished {
                        if next_tok == EOS_IM_END || next_tok == EOS_EOT || req.out_ids.len() >= req.creq.max_tokens {
                            finished = true;
                        } else {
                            req.cur = next_tok;
                            req.out_ids.push(next_tok);
                            req.ngram.append(&[next_tok as i64]);
                            if req.out_ids.len() >= req.creq.max_tokens { finished = true; }
                        }
                    }
                } else if let Some(NgramGearCand::M8(cand8)) = ngram_cand {
                    let start_pos = engine.slot.pos;
                    let verify = unsafe { step_tokens_m8(engine, ws, &cand8) };
                    let mut n_acc = 1usize;
                    let mut next_tok = verify[0];
                    for k in 0..7 {
                        if verify[k] == cand8[k + 1] {
                            n_acc += 1;
                            next_tok = verify[k + 1];
                        } else {
                            break;
                        }
                    }
                    unsafe { commit_m8(engine, ws, n_acc); }
                    if let Some(ple) = engine.ple.as_mut() {
                        unsafe { ple.rollback_and_replay(&engine.stream, n_acc, &cand8); }
                    }
                    if let Some(m) = mtp.as_mut() {
                        if next_tok >= 81920 && next_tok < 248000 {
                            req.oob_hits += 1;
                            if req.oob_hits >= 2 { m.use_shortlist = false; }
                        } else if n_acc >= 2 {
                            req.oob_hits = 0;
                        }
                        unsafe {
                            sync_mtp_kv_after_m8(engine, ws, m, &cand8[..n_acc], start_pos, 0);
                        }
                    }
                    if n_acc == 8 {
                        req.ngram_gear = 1;
                        req.ngram_cooldown = 0;
                    } else if n_acc >= 4 {
                        req.ngram_gear = 0;
                        req.ngram_cooldown = 0;
                    } else if n_acc >= 2 {
                        req.ngram_gear = 0;
                        req.ngram_cooldown = 1;
                    } else {
                        req.ngram_gear = 0;
                        req.ngram_cooldown = 3;
                    }
                    req.spec_rounds += 1;
                    req.spec_accepted += n_acc;
                    req.ngram_rounds += 1;
                    req.ngram_accepted += n_acc;
                    for k in 1..n_acc {
                        let t = cand8[k];
                        if t == EOS_IM_END || t == EOS_EOT || req.out_ids.len() >= req.creq.max_tokens {
                            finished = true;
                            break;
                        }
                        req.out_ids.push(t);
                        req.ngram.append(&[t as i64]);
                    }
                    if !finished {
                        if next_tok == EOS_IM_END || next_tok == EOS_EOT || req.out_ids.len() >= req.creq.max_tokens {
                            finished = true;
                        } else {
                            req.cur = next_tok;
                            req.out_ids.push(next_tok);
                            req.ngram.append(&[next_tok as i64]);
                            if req.out_ids.len() >= req.creq.max_tokens { finished = true; }
                        }
                    }
                } else if use_spec && mtp.is_some() && engine.slot.pos + 4 <= engine.slot.max_seq {
                    req.ngram_gear = 0;
                    req.ngram_cooldown = req.ngram_cooldown.saturating_sub(1);
                    let start_pos = engine.slot.pos;
                    let d3 = {
                        let m = mtp.as_mut().unwrap();
                        unsafe { m.draft_3(engine, &ws.fk, req.cur, start_pos) }
                    };
                    let cand = [req.cur, d3[0], d3[1], d3[2]];
                    let verify = unsafe { step_tokens_m4(engine, ws, &cand, None) };
                    let mut n_acc = 1usize;
                    let mut next_tok = verify[0];
                    for k in 0..3 {
                        if verify[k] == cand[k + 1] {
                            n_acc += 1;
                            next_tok = verify[k + 1];
                        } else {
                            break;
                        }
                    }
                    unsafe { commit_m4(engine, ws, n_acc); }
                    if let Some(ple) = engine.ple.as_mut() {
                        unsafe { ple.rollback_and_replay(&engine.stream, n_acc, &cand); }
                    }
                    if let Some(m) = mtp.as_mut() {
                        if next_tok >= 81920 && next_tok < 248000 {
                            req.oob_hits += 1;
                            if req.oob_hits >= 2 { m.use_shortlist = false; }
                        } else if n_acc >= 2 {
                            req.oob_hits = 0;
                        }
                        unsafe {
                            if n_acc == 4 {
                                let m2 = (ws.h_stream.as_ptr() as *const f32).add(2 * hip::engine::HC_DIM) as *const std::ffi::c_void;
                                m.kv_step(engine, m2, cand[3], start_pos + 2);
                            }
                            let m_last = (ws.h_stream.as_ptr() as *const f32).add((n_acc - 1) * hip::engine::HC_DIM) as *const std::ffi::c_void;
                            m.set_multi_from_dev(engine, m_last);
                        }
                    }
                    req.spec_rounds += 1;
                    req.spec_accepted += n_acc;
                    for k in 1..n_acc {
                        let t = cand[k];
                        if t == EOS_IM_END || t == EOS_EOT || req.out_ids.len() >= req.creq.max_tokens {
                            finished = true;
                            break;
                        }
                        req.out_ids.push(t);
                        req.ngram.append(&[t as i64]);
                    }
                    if !finished {
                        if next_tok == EOS_IM_END || next_tok == EOS_EOT || req.out_ids.len() >= req.creq.max_tokens {
                            finished = true;
                        } else {
                            req.cur = next_tok;
                            req.out_ids.push(next_tok);
                            req.ngram.append(&[next_tok as i64]);
                            if req.out_ids.len() >= req.creq.max_tokens { finished = true; }
                        }
                    }
                } else if engine.slot.pos + 1 <= engine.slot.max_seq {
                    let next_tok = unsafe { engine.step_token(req.cur) };
                    if next_tok == EOS_IM_END || next_tok == EOS_EOT {
                        finished = true;
                    } else {
                        req.cur = next_tok;
                        req.out_ids.push(next_tok);
                        req.ngram.append(&[next_tok as i64]);
                        if req.out_ids.len() >= req.creq.max_tokens { finished = true; }
                    }
                } else {
                    finished = true;
                }

                let full = tok.decode(&req.out_ids);
                if full.len() > req.emitted_bytes && !full[req.emitted_bytes..].contains('\u{FFFD}') {
                    let delta = full[req.emitted_bytes..].to_string();
                    req.emitted_bytes = full.len();
                    if req.tx.send(StreamEv::Delta(delta)).is_err() {
                        finished = true;
                    }
                }

                if finished {
                    let gen_s = req.t0.elapsed().as_secs_f64();
                    let tps = if gen_s > 0.0 { req.out_ids.len() as f64 / gen_s } else { 0.0 };
                    let avg_acc = if req.spec_rounds > 0 { req.spec_accepted as f64 / req.spec_rounds as f64 } else { 1.0 };
                    let eff_pf_toks = req.prefill_toks.saturating_sub(req.cached_prefix_toks);
                    println!(
                        "[serve slot={sidx} batch=1] pf={}/{} tok (cached={}, {:.2}s, {:.0} eff_tok/s) | gen={} tok in {:.2}s ({:.1} tok/s, avg_acc={:.2}, ng_m8={}/{}, ng_m16={}/{}, tools={}, stream={})",
                        eff_pf_toks,
                        req.prefill_toks,
                        req.cached_prefix_toks,
                        req.prefill_s,
                        eff_pf_toks as f64 / req.prefill_s.max(1e-6),
                        req.out_ids.len(),
                        gen_s,
                        tps,
                        avg_acc,
                        req.ngram_accepted,
                        req.ngram_rounds,
                        req.ngram16_accepted,
                        req.ngram16_rounds,
                        req.creq.has_tools,
                        req.creq.stream
                    );
                    let _ = req.tx.send(StreamEv::Done {
                        full_text: full,
                        prefill_toks: req.prefill_toks,
                        gen_toks: req.out_ids.len(),
                    });
                } else {
                    active[sidx] = Some(req);
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut q4h_path = String::new();
    let mut dflash_path = "/models/qwen4-dflash2-gfx1151.q4h".to_string();
    let mut mtp_path = String::new();
    let mut tok_path = "/models/Qwen4-35B-A3B-NVFP4/tiktoken.model".to_string();
    let mut ple_dir_arg = env::var("QWEN4_PLE_DIR").unwrap_or_default();
    let mut max_tokens = 64usize;
    let mut max_seq = 4096usize;
    let mut num_slots = 4usize;
    let mut prompt: Option<String> = None;
    let mut serve_port: Option<u16> = None;
    let mut use_spec = true;
    let mut bench_prefill: Option<usize> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--q4h" => { i += 1; q4h_path = args[i].clone(); }
            "--dflash" => { i += 1; dflash_path = args[i].clone(); }
            "--mtp" => { i += 1; mtp_path = args[i].clone(); }
            "--m5" => { USE_M5.store(true, Ordering::Relaxed); }
            "--m8" => { USE_M8.store(true, Ordering::Relaxed); }
            "--tokenizer" => { i += 1; tok_path = args[i].clone(); }
            "--ple-dir" => { i += 1; ple_dir_arg = args[i].clone(); }
            "--tokens" | "--max-tokens" => { i += 1; max_tokens = args[i].parse().unwrap_or(64); }
            "--max-seq" => { i += 1; max_seq = args[i].parse().unwrap_or(4096); }
            "--slots" => { i += 1; num_slots = args[i].parse().unwrap_or(4).max(1); }
            "--prompt" => { i += 1; prompt = Some(args[i].clone()); }
            "--serve" => { i += 1; serve_port = Some(args[i].parse().unwrap_or(8732)); }
            "--no-spec" | "--no-dflash" => { use_spec = false; }
            "--bench-prefill" => { i += 1; bench_prefill = Some(args[i].parse().unwrap_or(1024)); }
            "-h" | "--help" => { q4h_path.clear(); break; }
            _ => {}
        }
        i += 1;
    }
    if q4h_path.is_empty() {
        eprintln!("Usage: qwen4_hip --q4h <model.q4h> [--mtp <mtp.q4h>] [--tokenizer <tiktoken.model>] [--ple-dir <model_dir>] [--max-seq 131072] [--slots 4] [--serve 8732] [--prompt \"...\"] [--tokens 64] [--no-spec]");
        std::process::exit(1);
    }

    let t_load = Instant::now();
    let pack = Q4hPack::load(Path::new(&q4h_path)).expect("failed to load .q4h");
    println!(
        "[qwen4-hip] Loaded {} tensors ({:.2} GiB) in {:.2}s",
        pack.index.len(),
        pack.data.as_slice().len() as f64 / (1u64 << 30) as f64,
        t_load.elapsed().as_secs_f64()
    );
    let mut engine = Qwen4HipEngine::from_q4h(HSACO, &pack, max_seq).expect("engine init failed");
    let ple_path_buf = if !ple_dir_arg.is_empty() {
        std::path::PathBuf::from(&ple_dir_arg)
    } else if let Some(parent) = Path::new(&tok_path).parent() {
        if parent.exists() { parent.to_path_buf() } else { std::path::PathBuf::from("/models/Qwen4-35B-A3B-NVFP4") }
    } else {
        std::path::PathBuf::from("/models/Qwen4-35B-A3B-NVFP4")
    };
    if ple_path_buf.exists() {
        let tp = Instant::now();
        match PleLayer1::load(&engine.module, &ple_path_buf) {
            Ok(ple) => { println!("[qwen4-hip] Layer 1 PLE n-gram table ENABLED (loaded in {:.2}s)", tp.elapsed().as_secs_f64()); engine.ple = Some(ple); }
            Err(e) => eprintln!("[qwen4-hip] PLE load warning: {e}"),
        }
    }
    let mut ws = FastWorkspace::alloc(&engine.module);

    let mut mtp: Option<MtpHip> = if use_spec && !mtp_path.is_empty() && Path::new(&mtp_path).exists() {
        let tm = Instant::now();
        match MtpHip::load(&engine.module, Path::new(&mtp_path), max_seq) {
            Ok(m) => {
                println!("[qwen4-hip] Official 1207 MTP 1-layer GPU draft engine ENABLED ({mtp_path}, loaded in {:.2}s)", tm.elapsed().as_secs_f64());
                Some(m)
            }
            Err(e) => {
                eprintln!("[qwen4-hip] MTP load error: {e}");
                None
            }
        }
    } else {
        None
    };

    // DFlash2 ON by default whenever dflash.q4h exists (unless --no-dflash or --mtp)!
    let mut dflash: Option<DFlash2Hip> = if use_spec && mtp.is_none() && Path::new(&dflash_path).exists() {
        let td = Instant::now();
        match Q4hPack::load(Path::new(&dflash_path)).and_then(|p| DFlash2Hip::load(&engine.module, p, max_seq)) {
            Ok(df) => {
                println!("[qwen4-hip] DFlash2 5-layer GPU draft engine ENABLED ({dflash_path}, loaded in {:.2}s)", td.elapsed().as_secs_f64());
                Some(df)
            }
            Err(e) => {
                eprintln!("[qwen4-hip] DFlash2 load warning: {e} (continuing with N-gram draft)");
                None
            }
        }
    } else {
        None
    };

    if let Some(n_pf) = bench_prefill {
        let dummy: Vec<u32> = (0..n_pf).map(|x| ((x * 131 + 42) % 100000) as u32).collect();
        engine.slot.reset();
        let _ = unsafe { prefill_tokens_fast(&mut engine, &mut ws, &dummy[..n_pf.min(256)]) };
        engine.slot.reset();
        let t0 = Instant::now();
        let next = unsafe { prefill_tokens_fast(&mut engine, &mut ws, &dummy) };
        let dt = t0.elapsed().as_secs_f64();
        println!("[qwen4-hip] PREFILL BENCH: {} tokens in {:.3}s = {:.1} tok/s (next_tok={})", n_pf, dt, n_pf as f64 / dt, next);

        let t_m4 = Instant::now();
        let iters = 10;
        for _ in 0..iters {
            let _ = unsafe { step_tokens_m4(&mut engine, &mut ws, &[next, next, next, next], None) };
            unsafe { commit_m4(&mut engine, &mut ws, 4); }
        }
        let m4_ms = t_m4.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        println!("[qwen4-hip] M=4 VERIFY BENCH: {:.2} ms/round (4 tok => {:.1} tok/s @ 4.0 accept, {:.1} tok/s @ 3.0 accept)", m4_ms, 4000.0 / m4_ms, 3000.0 / m4_ms);
        if let Some(df) = dflash.as_mut() {
            let t_df = Instant::now();
            for _ in 0..10 {
                let _ = unsafe { df.draft_3(&engine, &ws.fk, next, engine.slot.pos) };
            }
            let df_ms = t_df.elapsed().as_secs_f64() * 1000.0 / 10.0;
            println!("[qwen4-hip] DFLASH2 DRAFT BENCH: {:.2} ms/draft (3 candidate tokens)", df_ms);
        }
        return;
    }

    let tok = Tokenizer::load(&tok_path).expect("tokenizer load failed");
    if let Some(port) = serve_port {
        serve_http(&mut engine, &mut ws, &mut dflash, &mut mtp, &tok, port, num_slots, use_spec);
        return;
    }

    let p = prompt.unwrap_or_else(|| "What is 2 + 2? Answer in one short sentence.".to_string());
    let st = run_prompt(&mut engine, &mut ws, &mut dflash, &mut mtp, &tok, &p, max_tokens, use_spec);
    let avg_acc = if st.spec_rounds > 0 { st.spec_accepted as f64 / st.spec_rounds as f64 } else { 1.0 };
    println!("[qwen4-hip] Prompt: {p}");
    println!(
        "[qwen4-hip] Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.2}s ({:.1} tok/s) | DFlash2 rounds={} avg_accept={:.2} tok/rd (draft={:.1}ms)",
        st.prefill_toks, st.prefill_s, st.prefill_toks as f64 / st.prefill_s.max(1e-6),
        st.gen_toks, st.gen_s, if st.gen_s > 0.0 { st.gen_toks as f64 / st.gen_s } else { 0.0 },
        st.spec_rounds, avg_acc, st.dflash_ms
    );
    println!("---\n{}\n---", st.text);
}
