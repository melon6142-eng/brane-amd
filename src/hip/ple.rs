// Pure Rust std-only Layer 1 PLE (Per-Layer Embedding) for Qwen4-35B-A3B on AMD ROCm.
// Streams 16x128B FP8_E4M3 n-gram rows on-demand from the safetensors directory (zero 19 GB RAM copy!).

use super::engine::{launch_bf16_gemv, Kernels, HC_DIM, HIDDEN};
use super::fast_ops::{launch_mat_gemv_m4, launch_mat_gemv_m8, FastKernels};
use super::engine::MatWeight;
use super::weights::{scan_safetensors_dir, TensorMeta};
use super::{GpuBuf, HipFunction, HipModule, HipStream, UnifiedBuf};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
}

const PROT_READ: c_int = 1;
const MAP_SHARED: c_int = 1;
const MADV_RANDOM: c_int = 1;
const MADV_WILLNEED: c_int = 3;

pub struct PleMmap {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for PleMmap {}
unsafe impl Sync for PleMmap {}

impl Drop for PleMmap {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

const EOS_PLE: i64 = 248044;

fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b & 0x80) as u32) << 24;
    let exp = ((b >> 3) & 0x0F) as u32;
    let mant = (b & 0x07) as u32;
    if exp == 0 {
        let v = (mant as f32) * (1.0 / 512.0);
        if sign != 0 { -v } else { v }
    } else {
        f32::from_bits(sign | ((exp + 120) << 23) | (mant << 20))
    }
}

fn compute_ple_ids(
    token_id: i64,
    prev_tokens: [i64; 2],
    multipliers: [i64; 3],
    sizes: [i64; 16],
    offsets: [i64; 16],
) -> [i64; 16] {
    let mut ids = [0i64; 16];
    for h in 0..16 {
        let ngram_order = h / 8 + 2;
        let mut term = token_id.wrapping_mul(multipliers[0]);
        let cand1 = prev_tokens[1];
        if ngram_order > 1 {
            term ^= cand1.wrapping_mul(multipliers[1]);
        }
        let cand2 = if cand1 == EOS_PLE { EOS_PLE } else { prev_tokens[0] };
        if ngram_order > 2 {
            term ^= cand2.wrapping_mul(multipliers[2]);
        }
        let size = sizes[h];
        let rem = ((term % size) + size) % size;
        ids[h] = rem + offsets[h];
    }
    ids
}

fn read_bytes(meta: &TensorMeta, open: &mut HashMap<PathBuf, File>) -> Result<Vec<u8>, String> {
    let f = if let Some(f) = open.get_mut(&meta.file) {
        f
    } else {
        let f = File::open(&meta.file).map_err(|e| format!("open {}: {e}", meta.file.display()))?;
        open.insert(meta.file.clone(), f);
        open.get_mut(&meta.file).unwrap()
    };
    f.seek(SeekFrom::Start(meta.data_offset)).map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; meta.byte_len];
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

fn load_f32_buf(map: &HashMap<String, TensorMeta>, open: &mut HashMap<PathBuf, File>, key: &str) -> Result<UnifiedBuf<f32>, String> {
    let m = map.get(key).ok_or_else(|| format!("missing PLE tensor {key}"))?;
    let raw = read_bytes(m, open)?;
    let n = if m.dtype == "F32" { raw.len() / 4 } else { raw.len() / 2 };
    let mut buf = UnifiedBuf::<f32>::alloc(n);
    let dst = buf.as_mut_slice();
    if m.dtype == "F32" {
        for i in 0..n {
            dst[i] = f32::from_le_bytes([raw[i*4], raw[i*4+1], raw[i*4+2], raw[i*4+3]]);
        }
    } else {
        for i in 0..n {
            let h = u16::from_le_bytes([raw[i*2], raw[i*2+1]]);
            dst[i] = f32::from_bits((h as u32) << 16);
        }
    }
    Ok(buf)
}

fn load_bf16_buf(map: &HashMap<String, TensorMeta>, open: &mut HashMap<PathBuf, File>, key: &str) -> Result<UnifiedBuf<u16>, String> {
    let m = map.get(key).ok_or_else(|| format!("missing PLE tensor {key}"))?;
    let raw = read_bytes(m, open)?;
    let n = raw.len() / 2;
    let mut buf = UnifiedBuf::<u16>::alloc(n);
    let dst = buf.as_mut_slice();
    for i in 0..n {
        dst[i] = u16::from_le_bytes([raw[i*2], raw[i*2+1]]);
    }
    Ok(buf)
}

pub struct PleKernels {
    pub hc_combine_only: HipFunction,
    pub ple_gate: HipFunction,
    pub ple_conv_seq: HipFunction,
    pub ple_add: HipFunction,
}

impl PleKernels {
    pub fn load(m: &HipModule) -> Self {
        Self {
            hc_combine_only: m.get_fn("hc_combine_only_f32"),
            ple_gate: m.get_fn("ple_gate_f32"),
            ple_conv_seq: m.get_fn("ple_conv_seq_f32"),
            ple_add: m.get_fn("ple_add_f32"),
        }
    }
}

pub struct PleLayer1 {
    pub pk: PleKernels,
    pub multipliers: [i64; 3],
    pub sizes: [i64; 16],
    pub offsets: [i64; 16],
    pub weight_scale: f32,
    pub scale_lut: [f32; 256],
    pub shard_size: i64,
    pub shard_ptrs: Vec<*const u8>, // 128 direct mmap pointers (zero pread64 syscalls!)
    pub _mmaps: Vec<PleMmap>,
    // Layer 1 PLE weights (BF16/F32)
    pub key_proj: UnifiedBuf<u16>,   // [8192, 2048] BF16
    pub value_proj: UnifiedBuf<u16>, // [2048, 2048] BF16
    pub norm_key: UnifiedBuf<f32>,   // [8192]
    pub norm_query: UnifiedBuf<f32>, // [8192]
    pub norm_conv: UnifiedBuf<f32>,  // [8192]
    pub conv_w: UnifiedBuf<f32>,     // [8192, 4]
    // State + scratch (sized up to M=2048)
    pub conv_state: UnifiedBuf<f32>,      // [8192, 9]
    pub snap_conv_state: UnifiedBuf<f32>, // [8192, 9] for M=4 rollback!
    pub ple_vec: UnifiedBuf<f32>,         // [2048, 2048]
    pub ple_k: GpuBuf<f32>,           // [2048, 8192]
    pub ple_v: GpuBuf<f32>,           // [2048, 2048]
    pub ple_gated: GpuBuf<f32>,       // [2048, 8192]
    pub ple_normed: GpuBuf<f32>,      // [2048, 8192]
    pub ple_cb: GpuBuf<f32>,          // [2048, 8192]
    // Recent token history for prev_tokens [t-2, t-1]
    pub prev2: [i64; 2],
}

impl PleLayer1 {
    pub fn load(module: &HipModule, model_dir: &Path) -> Result<Self, String> {
        let map = scan_safetensors_dir(model_dir)?;
        let mut open = HashMap::new();
        let base = "model.language_model.layers.1.ple.";
        let emb = "model.language_model.layers.1.ple.ple_embedding.";

        let load_i64_vec = |k: &str, open: &mut HashMap<PathBuf, File>| -> Result<Vec<i64>, String> {
            let m = map.get(k).ok_or_else(|| format!("missing {k}"))?;
            let raw = read_bytes(m, open)?;
            let n = raw.len() / 8;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(i64::from_le_bytes(raw[i*8..i*8+8].try_into().unwrap()));
            }
            Ok(out)
        };

        let mv = load_i64_vec(&format!("{emb}layer_multipliers"), &mut open)?;
        let sv = load_i64_vec(&format!("{emb}ngram_heads_vocab_sizes"), &mut open)?;
        let ov = load_i64_vec(&format!("{emb}ngram_heads_offsets"), &mut open)?;
        let multipliers = [mv[0], mv[1], mv[2]];
        let mut sizes = [0i64; 16];
        let mut offsets = [0i64; 16];
        for h in 0..16 { sizes[h] = sv[h]; offsets[h] = ov[h]; }

        let ws_meta = map.get(&format!("{emb}ngram_embedding.weight_scale"))
            .ok_or("missing ngram_embedding.weight_scale")?;
        let ws_raw = read_bytes(ws_meta, &mut open)?;
        let weight_scale = if ws_meta.dtype == "F32" {
            f32::from_le_bytes(ws_raw[0..4].try_into().unwrap())
        } else {
            f32::from_bits((u16::from_le_bytes([ws_raw[0], ws_raw[1]]) as u32) << 16)
        };

        let s0_meta = map.get(&format!("{emb}ngram_embedding.shard_0.weight"))
            .ok_or("missing shard_0")?;
        let shard_size = s0_meta.shape[0] as i64;
        let mut mmaps: Vec<PleMmap> = Vec::new();
        let mut file_to_mmap: HashMap<PathBuf, usize> = HashMap::new();
        let mut shard_ptrs: Vec<*const u8> = Vec::with_capacity(128);
        let mut prewarm_ranges_by_mmap: Vec<Vec<(usize, usize)>> = Vec::new();

        for s in 0..128 {
            let k = format!("{emb}ngram_embedding.shard_{s}.weight");
            let Some(m) = map.get(&k) else { break };
            let midx = if let Some(&idx) = file_to_mmap.get(&m.file) {
                idx
            } else {
                let f = File::open(&m.file).map_err(|e| format!("open {}: {e}", m.file.display()))?;
                let flen = f.metadata().map_err(|e| e.to_string())?.len() as usize;
                let raw = unsafe { mmap(std::ptr::null_mut(), flen, PROT_READ, MAP_SHARED, f.as_raw_fd(), 0) };
                if raw.is_null() || (raw as usize) == usize::MAX {
                    return Err(format!("mmap failed for {}", m.file.display()));
                }
                let idx = mmaps.len();
                mmaps.push(PleMmap { ptr: raw as *mut u8, len: flen });
                prewarm_ranges_by_mmap.push(Vec::new());
                file_to_mmap.insert(m.file.clone(), idx);
                idx
            };
            let base_ptr = mmaps[midx].ptr as *const u8;
            shard_ptrs.push(unsafe { base_ptr.add(m.data_offset as usize) });
            prewarm_ranges_by_mmap[midx].push((m.data_offset as usize, m.byte_len));
        }

        // Prewarm 19.1 GB PLE n-gram shards into shared Linux OS page cache via 1 sequential background thread
        // (avoids multi-thread seek contention on USB/SATA drives while keeping startup instant ~0.18s!)
        if std::env::var("BRANE_NO_PLE_PREWARM").is_err() {
            let jobs: Vec<(usize, usize, Vec<(usize, usize)>)> = prewarm_ranges_by_mmap
                .into_iter()
                .enumerate()
                .map(|(midx, ranges)| (mmaps[midx].ptr as usize, mmaps[midx].len, ranges))
                .collect();
            std::thread::spawn(move || {
                let mut acc: u64 = 0;
                for (base_usize, flen, ranges) in jobs {
                    let base = base_usize as *mut u8;
                    for (off, blen) in ranges {
                        let end = (off + blen).min(flen);
                        if off < end {
                            let page_off = off & !4095usize;
                            unsafe {
                                let _ = madvise(base.add(page_off) as *mut c_void, end - page_off, MADV_WILLNEED);
                            }
                            let mut p = off;
                            while p < end {
                                acc = acc.wrapping_add(unsafe { std::ptr::read_volatile(base.add(p)) } as u64);
                                p += 4096;
                            }
                            unsafe {
                                let _ = madvise(base.add(page_off) as *mut c_void, end - page_off, MADV_RANDOM);
                            }
                        }
                    }
                }
                std::hint::black_box(acc);
            });
        }

        let mut scale_lut = [0.0f32; 256];
        for b in 0..256usize {
            scale_lut[b] = fp8_e4m3_to_f32(b as u8) * weight_scale;
        }

        let key_proj = load_bf16_buf(&map, &mut open, &format!("{base}key_proj.weight"))?;
        let value_proj = load_bf16_buf(&map, &mut open, &format!("{base}value_proj.weight"))?;
        let norm_key = load_f32_buf(&map, &mut open, &format!("{base}norm_key.weight"))?;
        let norm_query = load_f32_buf(&map, &mut open, &format!("{base}norm_query.weight"))?;
        let norm_conv = load_f32_buf(&map, &mut open, &format!("{base}norm_conv.weight"))?;
        let conv_w = load_f32_buf(&map, &mut open, &format!("{base}conv1d.weight"))?;

        let max_m = 4096usize;
        Ok(Self {
            pk: PleKernels::load(module),
            multipliers,
            sizes,
            offsets,
            weight_scale,
            scale_lut,
            shard_size,
            shard_ptrs,
            _mmaps: mmaps,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv_w,
            conv_state: UnifiedBuf::<f32>::alloc(HC_DIM * 9),
            snap_conv_state: UnifiedBuf::<f32>::alloc(HC_DIM * 9),
            ple_vec: UnifiedBuf::<f32>::alloc(max_m * HIDDEN),
            ple_k: GpuBuf::<f32>::alloc(max_m * HC_DIM),
            ple_v: GpuBuf::<f32>::alloc(max_m * HIDDEN),
            ple_gated: GpuBuf::<f32>::alloc(max_m * HC_DIM),
            ple_normed: GpuBuf::<f32>::alloc(max_m * HC_DIM),
            ple_cb: GpuBuf::<f32>::alloc(max_m * HC_DIM),
            prev2: [EOS_PLE, EOS_PLE],
        })
    }

    pub fn reset(&mut self) {
        self.conv_state.as_mut_slice().fill(0.0);
        self.prev2 = [EOS_PLE, EOS_PLE];
    }

    /// Look up PLE embedding vectors for `tokens` into `self.ple_vec[0..tokens.len(), 2048]`.
    /// Updates `self.prev2` only when `advance_prev` is true (false during M=4 speculative verify!).
    pub fn fill_ple_vecs(&mut self, tokens: &[u32], advance_prev: bool) {
        let mut p2 = self.prev2;
        let lut = &self.scale_lut;
        let ptrs = &self.shard_ptrs;
        let ssize = self.shard_size;
        let mults = self.multipliers;
        let sizes = self.sizes;
        let offs = self.offsets;
        let dst = self.ple_vec.as_mut_slice();
        for (m, &tok) in tokens.iter().enumerate() {
            let ids = compute_ple_ids(tok as i64, p2, mults, sizes, offs);
            let base = m * HIDDEN;
            for h in 0..16 {
                let gid = ids[h];
                let s_idx = (gid / ssize) as usize;
                let row = (gid % ssize) as usize;
                let src = unsafe { std::slice::from_raw_parts(ptrs[s_idx].add(row * 128), 128) };
                let out = &mut dst[base + h * 128..base + (h + 1) * 128];
                for j in 0..128 {
                    out[j] = lut[src[j] as usize];
                }
            }
            p2 = [p2[1], tok as i64];
        }
        if advance_prev {
            self.prev2 = p2;
        }
    }

    pub fn fill_ple_vecs_at(&mut self, row_offset: usize, prev2: [i64; 2], tokens: &[u32]) {
        let mut p2 = prev2;
        let lut = &self.scale_lut;
        let ptrs = &self.shard_ptrs;
        let ssize = self.shard_size;
        let mults = self.multipliers;
        let sizes = self.sizes;
        let offs = self.offsets;
        let dst = self.ple_vec.as_mut_slice();
        for (m, &tok) in tokens.iter().enumerate() {
            let ids = compute_ple_ids(tok as i64, p2, mults, sizes, offs);
            let base = (row_offset + m) * HIDDEN;
            for h in 0..16 {
                let gid = ids[h];
                let s_idx = (gid / ssize) as usize;
                let row = (gid % ssize) as usize;
                let src = unsafe { std::slice::from_raw_parts(ptrs[s_idx].add(row * 128), 128) };
                let out = &mut dst[base + h * 128..base + (h + 1) * 128];
                for j in 0..128 {
                    out[j] = lut[src[j] as usize];
                }
            }
            p2 = [p2[1], tok as i64];
        }
    }

    pub unsafe fn rollback_and_replay_slot(
        &self,
        s: &HipStream,
        row_offset: usize,
        conv_state_ptr: *mut c_void,
        snap_conv_ptr: *const c_void,
        prev2: &mut [i64; 2],
        n_acc: usize,
        accepted_tokens: &[u32; 4],
    ) {
        if n_acc < 4 {
            s.memcpy_d2d_async(conv_state_ptr, snap_conv_ptr, HC_DIM * 9 * 4);
            let mut pnm = (self.ple_normed.as_ptr() as *mut f32).add(row_offset * HC_DIM) as *mut c_void;
            let mut pcw = self.conv_w.as_ptr();
            let mut pst = conv_state_ptr;
            let mut pcb = (self.ple_cb.as_ptr() as *mut f32).add(row_offset * HC_DIM) as *mut c_void;
            let mut m_i = n_acc as c_int;
            let mut a_c: [*mut c_void; 5] = [
                (&mut pnm as *mut *mut c_void) as *mut c_void, (&mut pcw as *mut *mut c_void) as *mut c_void,
                (&mut pst as *mut *mut c_void) as *mut c_void, (&mut pcb as *mut *mut c_void) as *mut c_void,
                (&mut m_i as *mut c_int) as *mut c_void,
            ];
            self.pk.ple_conv_seq.launch((32, 1, 1), (256, 1, 1), 0, s, &mut a_c);
        }
        for &t in &accepted_tokens[..n_acc] {
            *prev2 = [prev2[1], t as i64];
        }
    }

    /// Batched Layer 1 PLE across `n_slots` active slots (each 4 tokens, padded to `m_pad = 8` or `16`).
    pub unsafe fn apply_layer1_batched_slots(
        &self,
        fk: &FastKernels,
        s: &HipStream,
        mut h_stream: *mut c_void,
        mut blk_out: *mut c_void,
        mut prev_inj: *mut c_void,
        m_pad: usize,
        n_slots: usize,
        toks_per_slot: usize,
        conv_states: &[*mut c_void],
        snap_conv_states: &[*mut c_void],
    ) {
        let mut a_cb: [*mut c_void; 3] = [
            (&mut h_stream as *mut *mut c_void) as *mut c_void,
            (&mut blk_out as *mut *mut c_void) as *mut c_void,
            (&mut prev_inj as *mut *mut c_void) as *mut c_void,
        ];
        self.pk.hc_combine_only.launch(((4 * m_pad) as u32, 1, 1), (256, 1, 1), 0, s, &mut a_cb);

        for off in (0..m_pad).step_by(8) {
            let x = (self.ple_vec.as_ptr() as *mut f32).add(off * HIDDEN) as *mut c_void;
            let yk = (self.ple_k.as_ptr() as *mut f32).add(off * HC_DIM) as *mut c_void;
            let yv = (self.ple_v.as_ptr() as *mut f32).add(off * HIDDEN) as *mut c_void;
            launch_mat_gemv_m8(fk, s, MatWeight::Bf16(self.key_proj.as_ptr()), x, yk, HC_DIM, HIDDEN);
            launch_mat_gemv_m8(fk, s, MatWeight::Bf16(self.value_proj.as_ptr()), x, yv, HIDDEN, HIDDEN);
        }

        let mut pk_p = self.ple_k.as_ptr();
        let mut pv_p = self.ple_v.as_ptr();
        let mut pnk = self.norm_key.as_ptr();
        let mut pnq = self.norm_query.as_ptr();
        let mut pnc = self.norm_conv.as_ptr();
        let mut pgd = self.ple_gated.as_ptr();
        let mut pnm = self.ple_normed.as_ptr();
        let mut a_g: [*mut c_void; 8] = [
            (&mut pk_p as *mut *mut c_void) as *mut c_void, (&mut pv_p as *mut *mut c_void) as *mut c_void,
            (&mut h_stream as *mut *mut c_void) as *mut c_void, (&mut pnk as *mut *mut c_void) as *mut c_void,
            (&mut pnq as *mut *mut c_void) as *mut c_void, (&mut pnc as *mut *mut c_void) as *mut c_void,
            (&mut pgd as *mut *mut c_void) as *mut c_void, (&mut pnm as *mut *mut c_void) as *mut c_void,
        ];
        self.pk.ple_gate.launch((4, (n_slots * toks_per_slot) as u32, 1), (256, 1, 1), 0, s, &mut a_g);

        for b in 0..n_slots {
            s.memcpy_d2d_async(snap_conv_states[b], conv_states[b], HC_DIM * 9 * 4);
            let row_off = b * toks_per_slot;
            let mut pnm_b = (self.ple_normed.as_ptr() as *mut f32).add(row_off * HC_DIM) as *mut c_void;
            let mut pcw = self.conv_w.as_ptr();
            let mut pst = conv_states[b];
            let mut pcb_b = (self.ple_cb.as_ptr() as *mut f32).add(row_off * HC_DIM) as *mut c_void;
            let mut m_t: c_int = toks_per_slot as c_int;
            let mut a_c: [*mut c_void; 5] = [
                (&mut pnm_b as *mut *mut c_void) as *mut c_void, (&mut pcw as *mut *mut c_void) as *mut c_void,
                (&mut pst as *mut *mut c_void) as *mut c_void, (&mut pcb_b as *mut *mut c_void) as *mut c_void,
                (&mut m_t as *mut c_int) as *mut c_void,
            ];
            self.pk.ple_conv_seq.launch((32, 1, 1), (256, 1, 1), 0, s, &mut a_c);
        }

        let n_active_elems = n_slots * toks_per_slot * HC_DIM;
        let mut n_tot = n_active_elems as c_int;
        let mut pcb = self.ple_cb.as_ptr();
        let mut a_a: [*mut c_void; 4] = [
            (&mut h_stream as *mut *mut c_void) as *mut c_void,
            (&mut pgd as *mut *mut c_void) as *mut c_void,
            (&mut pcb as *mut *mut c_void) as *mut c_void,
            (&mut n_tot as *mut c_int) as *mut c_void,
        ];
        self.pk.ple_add.launch((((n_active_elems + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s, &mut a_a);
    }

    pub unsafe fn snapshot(&self, s: &HipStream) {
        s.memcpy_d2d_async(self.snap_conv_state.as_ptr(), self.conv_state.as_ptr(), HC_DIM * 9 * 4);
    }

    pub unsafe fn rollback_and_replay(&mut self, s: &HipStream, n_acc: usize, accepted_tokens: &[u32]) {
        if n_acc < accepted_tokens.len() {
            s.memcpy_d2d_async(self.conv_state.as_ptr(), self.snap_conv_state.as_ptr(), HC_DIM * 9 * 4);
            let mut pnm = self.ple_normed.as_ptr();
            let mut pcw = self.conv_w.as_ptr();
            let mut pst = self.conv_state.as_ptr();
            let mut pcb = self.ple_cb.as_ptr();
            let mut m_i = n_acc as c_int;
            let mut a_c: [*mut c_void; 5] = [
                (&mut pnm as *mut *mut c_void) as *mut c_void, (&mut pcw as *mut *mut c_void) as *mut c_void,
                (&mut pst as *mut *mut c_void) as *mut c_void, (&mut pcb as *mut *mut c_void) as *mut c_void,
                (&mut m_i as *mut c_int) as *mut c_void,
            ];
            self.pk.ple_conv_seq.launch((32, 1, 1), (256, 1, 1), 0, s, &mut a_c);
        }
        for &t in &accepted_tokens[..n_acc] {
            self.prev2 = [self.prev2[1], t as i64];
        }
    }

    /// Execute Layer 1 PLE combine + gate + dilated conv + add on `h_stream[M, 8192]`!
    pub unsafe fn apply_layer1(
        &self,
        k: &Kernels,
        fk: Option<&FastKernels>,
        s: &HipStream,
        mut h_stream: *mut c_void,
        mut blk_out: *mut c_void,
        mut prev_inj: *mut c_void,
        m: usize,
    ) {
        // 1. Combine Layer 0 block_out into h_stream
        let mut a_cb: [*mut c_void; 3] = [
            (&mut h_stream as *mut *mut c_void) as *mut c_void,
            (&mut blk_out as *mut *mut c_void) as *mut c_void,
            (&mut prev_inj as *mut *mut c_void) as *mut c_void,
        ];
        self.pk.hc_combine_only.launch(((4 * m) as u32, 1, 1), (256, 1, 1), 0, s, &mut a_cb);

        // 2. Project ple_vec[M, 2048] -> ple_k[M, 8192], ple_v[M, 2048]
        if m == 1 {
            launch_bf16_gemv(k, s, self.key_proj.as_ptr(), self.ple_vec.as_ptr(), self.ple_k.as_ptr(), HC_DIM, HIDDEN);
            launch_bf16_gemv(k, s, self.value_proj.as_ptr(), self.ple_vec.as_ptr(), self.ple_v.as_ptr(), HIDDEN, HIDDEN);
        } else if m == 4 && fk.is_some() {
            let f = fk.unwrap();
            launch_mat_gemv_m4(f, s, MatWeight::Bf16(self.key_proj.as_ptr()), self.ple_vec.as_ptr(), self.ple_k.as_ptr(), HC_DIM, HIDDEN);
            launch_mat_gemv_m4(f, s, MatWeight::Bf16(self.value_proj.as_ptr()), self.ple_vec.as_ptr(), self.ple_v.as_ptr(), HIDDEN, HIDDEN);
        } else if m >= 8 && fk.is_some() {
            let f = fk.unwrap();
            let mut off = 0usize;
            while off + 8 <= m {
                let x = (self.ple_vec.as_ptr() as *mut f32).add(off * HIDDEN) as *mut c_void;
                let yk = (self.ple_k.as_ptr() as *mut f32).add(off * HC_DIM) as *mut c_void;
                let yv = (self.ple_v.as_ptr() as *mut f32).add(off * HIDDEN) as *mut c_void;
                launch_mat_gemv_m8(f, s, MatWeight::Bf16(self.key_proj.as_ptr()), x, yk, HC_DIM, HIDDEN);
                launch_mat_gemv_m8(f, s, MatWeight::Bf16(self.value_proj.as_ptr()), x, yv, HIDDEN, HIDDEN);
                off += 8;
            }
            if off + 4 <= m {
                let x = (self.ple_vec.as_ptr() as *mut f32).add(off * HIDDEN) as *mut c_void;
                let yk = (self.ple_k.as_ptr() as *mut f32).add(off * HC_DIM) as *mut c_void;
                let yv = (self.ple_v.as_ptr() as *mut f32).add(off * HIDDEN) as *mut c_void;
                launch_mat_gemv_m4(f, s, MatWeight::Bf16(self.key_proj.as_ptr()), x, yk, HC_DIM, HIDDEN);
                launch_mat_gemv_m4(f, s, MatWeight::Bf16(self.value_proj.as_ptr()), x, yv, HIDDEN, HIDDEN);
                off += 4;
            }
            for i in off..m {
                let x = (self.ple_vec.as_ptr() as *mut f32).add(i * HIDDEN) as *mut c_void;
                let yk = (self.ple_k.as_ptr() as *mut f32).add(i * HC_DIM) as *mut c_void;
                let yv = (self.ple_v.as_ptr() as *mut f32).add(i * HIDDEN) as *mut c_void;
                launch_bf16_gemv(k, s, self.key_proj.as_ptr(), x, yk, HC_DIM, HIDDEN);
                launch_bf16_gemv(k, s, self.value_proj.as_ptr(), x, yv, HIDDEN, HIDDEN);
            }
        } else {
            for i in 0..m {
                let x = (self.ple_vec.as_ptr() as *mut f32).add(i * HIDDEN) as *mut c_void;
                let yk = (self.ple_k.as_ptr() as *mut f32).add(i * HC_DIM) as *mut c_void;
                let yv = (self.ple_v.as_ptr() as *mut f32).add(i * HIDDEN) as *mut c_void;
                launch_bf16_gemv(k, s, self.key_proj.as_ptr(), x, yk, HC_DIM, HIDDEN);
                launch_bf16_gemv(k, s, self.value_proj.as_ptr(), x, yv, HIDDEN, HIDDEN);
            }
        }

        // 3. ple_gate_f32
        let mut pk_p = self.ple_k.as_ptr();
        let mut pv_p = self.ple_v.as_ptr();
        let mut pnk = self.norm_key.as_ptr();
        let mut pnq = self.norm_query.as_ptr();
        let mut pnc = self.norm_conv.as_ptr();
        let mut pgd = self.ple_gated.as_ptr();
        let mut pnm = self.ple_normed.as_ptr();
        let mut a_g: [*mut c_void; 8] = [
            (&mut pk_p as *mut *mut c_void) as *mut c_void, (&mut pv_p as *mut *mut c_void) as *mut c_void,
            (&mut h_stream as *mut *mut c_void) as *mut c_void, (&mut pnk as *mut *mut c_void) as *mut c_void,
            (&mut pnq as *mut *mut c_void) as *mut c_void, (&mut pnc as *mut *mut c_void) as *mut c_void,
            (&mut pgd as *mut *mut c_void) as *mut c_void, (&mut pnm as *mut *mut c_void) as *mut c_void,
        ];
        self.pk.ple_gate.launch((4, m as u32, 1), (256, 1, 1), 0, s, &mut a_g);

        // 4. ple_conv_seq_f32
        let mut pcw = self.conv_w.as_ptr();
        let mut pst = self.conv_state.as_ptr();
        let mut pcb = self.ple_cb.as_ptr();
        let mut m_i = m as c_int;
        let mut a_c: [*mut c_void; 5] = [
            (&mut pnm as *mut *mut c_void) as *mut c_void, (&mut pcw as *mut *mut c_void) as *mut c_void,
            (&mut pst as *mut *mut c_void) as *mut c_void, (&mut pcb as *mut *mut c_void) as *mut c_void,
            (&mut m_i as *mut c_int) as *mut c_void,
        ];
        self.pk.ple_conv_seq.launch((32, 1, 1), (256, 1, 1), 0, s, &mut a_c);

        // 5. ple_add_f32: h_stream += gated + conv
        let mut n_tot = (m * HC_DIM) as c_int;
        let mut a_a: [*mut c_void; 4] = [
            (&mut h_stream as *mut *mut c_void) as *mut c_void,
            (&mut pgd as *mut *mut c_void) as *mut c_void,
            (&mut pcb as *mut *mut c_void) as *mut c_void,
            (&mut n_tot as *mut c_int) as *mut c_void,
        ];
        self.pk.ple_add.launch((((m * HC_DIM + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s, &mut a_a);
    }

    /// Prefill fast path: uses hipBLASLt BF16 WMMA for key_proj + value_proj when m >= 32 (~0.8 ms vs ~50 ms of 512 GEMVs)!
    pub unsafe fn apply_layer1_prefill(
        &self,
        k: &Kernels,
        ws: &mut super::fast_ops::FastWorkspace,
        s: &HipStream,
        mut h_stream: *mut c_void,
        mut blk_out: *mut c_void,
        mut prev_inj: *mut c_void,
        m: usize,
    ) {
        if m < 32 || ws.blaslt.is_none() {
            self.apply_layer1(k, Some(&ws.fk), s, h_stream, blk_out, prev_inj, m);
            return;
        }
        let mut a_cb: [*mut c_void; 3] = [
            (&mut h_stream as *mut *mut c_void) as *mut c_void,
            (&mut blk_out as *mut *mut c_void) as *mut c_void,
            (&mut prev_inj as *mut *mut c_void) as *mut c_void,
        ];
        self.pk.hc_combine_only.launch(((4 * m) as u32, 1, 1), (256, 1, 1), 0, s, &mut a_cb);

        super::fast_ops::launch_mat_gemm_blaslt(
            ws, s, MatWeight::Bf16(self.key_proj.as_ptr()),
            self.ple_vec.as_ptr(), self.ple_k.as_ptr(), m, HC_DIM, HIDDEN,
        );
        super::fast_ops::launch_mat_gemm_blaslt(
            ws, s, MatWeight::Bf16(self.value_proj.as_ptr()),
            self.ple_vec.as_ptr(), self.ple_v.as_ptr(), m, HIDDEN, HIDDEN,
        );

        let mut pk_p = self.ple_k.as_ptr();
        let mut pv_p = self.ple_v.as_ptr();
        let mut pnk = self.norm_key.as_ptr();
        let mut pnq = self.norm_query.as_ptr();
        let mut pnc = self.norm_conv.as_ptr();
        let mut pgd = self.ple_gated.as_ptr();
        let mut pnm = self.ple_normed.as_ptr();
        let mut a_g: [*mut c_void; 8] = [
            (&mut pk_p as *mut *mut c_void) as *mut c_void, (&mut pv_p as *mut *mut c_void) as *mut c_void,
            (&mut h_stream as *mut *mut c_void) as *mut c_void, (&mut pnk as *mut *mut c_void) as *mut c_void,
            (&mut pnq as *mut *mut c_void) as *mut c_void, (&mut pnc as *mut *mut c_void) as *mut c_void,
            (&mut pgd as *mut *mut c_void) as *mut c_void, (&mut pnm as *mut *mut c_void) as *mut c_void,
        ];
        self.pk.ple_gate.launch((4, m as u32, 1), (256, 1, 1), 0, s, &mut a_g);

        let mut pcw = self.conv_w.as_ptr();
        let mut pst = self.conv_state.as_ptr();
        let mut pcb = self.ple_cb.as_ptr();
        let mut m_i = m as c_int;
        let mut a_c: [*mut c_void; 5] = [
            (&mut pnm as *mut *mut c_void) as *mut c_void, (&mut pcw as *mut *mut c_void) as *mut c_void,
            (&mut pst as *mut *mut c_void) as *mut c_void, (&mut pcb as *mut *mut c_void) as *mut c_void,
            (&mut m_i as *mut c_int) as *mut c_void,
        ];
        self.pk.ple_conv_seq.launch((32, 1, 1), (256, 1, 1), 0, s, &mut a_c);

        let mut n_tot = (m * HC_DIM) as c_int;
        let mut a_a: [*mut c_void; 4] = [
            (&mut h_stream as *mut *mut c_void) as *mut c_void,
            (&mut pgd as *mut *mut c_void) as *mut c_void,
            (&mut pcb as *mut *mut c_void) as *mut c_void,
            (&mut n_tot as *mut c_int) as *mut c_void,
        ];
        self.pk.ple_add.launch((((m * HC_DIM + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s, &mut a_a);
    }
}
