# brane-amd — Qwen4-35B-A3B on AMD Strix Halo (`gfx1151`)

Pure Rust + custom RDNA 3.5 (`gfx1151`) HIP kernels for serving **Qwen4-35B-A3B** with **3-Gear Dynamic `M=4 ↔ M=8 ↔ M=16` speculative decoding** (1-layer official MTP + zero-draft-cost N-gram M=8/M=16 HipGraph auto-transmission, G3/G4 mixed precision, 100% lossless full-248K target verification), **Grouped BF16 WMMA MoE + 128K Online-Softmax WMMA QSA Prefill**, OpenAI-compatible `/v1/chat/completions` + MCP tool calling, real-time SSE streaming, and **8-slot × 131K elastic concurrent context** (`10.81 GiB` idle GTT).

## 1. Prerequisites

- **GPU**: AMD Radeon 8060S / Ryzen AI Max+ (Strix Halo, `gfx1151`, 40 CUs, unified memory >= 32 GiB recommended; 64-128 GiB for full 4 x 131K serving)
- **ROCm**: ROCm 6.x / 7.x with `clang++` (AMDGPU target) and `libhipblaslt.so`
- **Rust**: `cargo` / `rustc` 1.78+
- **GPU Clock (recommended for peak throughput)**: set `/sys/class/drm/card1/device/power_dpm_force_performance_level` to `high` (adjust `card1` to match your Radeon 8060S DRM card index).

## 2. Model Files

Pre-packed `.q4h` weights and tokenizer are hosted on Hugging Face (`dubugomi/brane-amd-qwen4-35b-a3b-gfx1151`). Prepare the packed `.q4h` weights and tokenizer (or place the base model on `/dev/shm` for fast startup):

| File | Default Path | Description |
|---|---|---|
| Base model | `/dev/shm/qwen4-g34mix.q4h` | Qwen4-35B-A3B G3/G4 mixed pack (`15.56 GiB`) |
| MTP draft model | `/models/qwen4-mtp-1207-g4.q4h` | Official 1-layer MTP speculative draft head (`462 MiB`, repacked to G3 LM head at load by default) |
| Tokenizer & PLE | `/models/Qwen4-35B-A3B-NVFP4/tiktoken.model` | Qwen4 tiktoken vocabulary (its parent directory is also auto-checked for Layer 1 PLE tables, or override via `--ple-dir` / `QWEN4_PLE_DIR`) |

### Packing `.q4h` from Safetensors

If you have the original Qwen4-35B-A3B safetensors directory instead of pre-packed `.q4h` files, pack it with the included Rust CLI:

```bash
cargo run --release --bin qwen4_pack -- \
  --in /path/to/Qwen4-35B-A3B-NVFP4 \
  --out /path/to/qwen4.q4h
```

All paths can be overridden via environment variables or CLI flags.

## 3. Quickstart (Build & Serve)

```bash
git clone https://github.com/melon6142-eng/brane-amd.git
cd brane-amd

# 1. Compile gfx1151 HIP kernels (.hsaco) and release binary
./scripts/build_hip_gfx1151.sh

# 2. Launch 4-slot x 131K concurrent OpenAI + MCP server on port 8732
./scripts/serve_strix_halo.sh
```

Override defaults with environment variables:

```bash
QWEN4_Q4H=/path/to/qwen4-g34mix.q4h \
QWEN4_MTP=/path/to/qwen4-mtp-1207-g4.q4h \
QWEN4_TOK=/path/to/tiktoken.model \
QWEN4_PLE_DIR=/path/to/Qwen4-35B-A3B-NVFP4 \
PORT=8732 SLOTS=4 MAX_SEQ=131072 DRAFT_VOCAB=49152 \
./scripts/serve_strix_halo.sh
```

### Run as a Persistent Background Service (`systemd --user`)

```bash
systemd-run --user --unit=qwen4-hip-8732 --same-dir \
  -E DRAFT_VOCAB=49152 \
  ./target/release/qwen4_hip \
  --q4h /dev/shm/qwen4-g34mix.q4h \
  --mtp /models/qwen4-mtp-1207-g4.q4h \
  --tokenizer /models/Qwen4-35B-A3B-NVFP4/tiktoken.model \
  --max-seq 131072 --slots 4 --serve 8732

# Check status and logs
systemctl --user status qwen4-hip-8732.service
journalctl --user -u qwen4-hip-8732.service -f
```

## 4. OpenAI-Compatible API & Concurrency

The server binds `0.0.0.0:<PORT>` with a multi-threaded HTTP acceptor and a GPU round-robin MTP scheduler across `--slots` independent `HipGraphExec` + KV/MTP/PLE states:

- `GET /health` — returns `{"status":"ok","engine":"qwen4_hip","slots":4,"max_seq":131072,"mtp":true}`
- `GET /v1/models` — exposes model ID `qwen4-35b-a3b`
- `POST /v1/chat/completions` — supports `stream: true` (UTF-8 safe real-time SSE token streaming), `stream: false`, `tools` / `tool_choice` (OpenAI & MCP tool call format), `max_tokens`, and `temperature`

Point any OpenAI-compatible client or harness at:

- **Base URL**: `http://<host>:8732/v1`
- **Model**: `qwen4-35b-a3b`

Example JSON payload for `POST /v1/chat/completions`:

```json
{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a thread-safe LRU cache in Rust."}],
  "max_tokens": 512,
  "stream": true
}
```

## 5. CLI Flags & Environment Variables

### `qwen4_hip` CLI Flags

```text
qwen4_hip --q4h <model.q4h>
          [--mtp <mtp.q4h>]
          [--tokenizer <tiktoken.model>]
          [--ple-dir <model_dir>]
          [--max-seq 131072]
          [--slots 4]
          [--serve 8732]
          [--prompt "..."]
          [--tokens 64]
          [--no-spec]
```

### Key Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `DRAFT_VOCAB` | `248320` (full) | Truncates MTP draft LM head vocabulary for faster drafting (`49152` recommended for English/code; unset or `248320` for multilingual/Korean). Target verification always uses the full 248K vocabulary (lossless). |
| `QWEN4_PLE_DIR` | tokenizer parent dir | Directory containing Layer 1 PLE n-gram tables (optional; auto-detected from `--tokenizer` parent directory). |
| `BRANE_NO_PLE_PREWARM` | unset (`0`) | Set to `1` to skip background OS page-cache prewarming of the memory-mapped Layer 1 PLE n-gram shards. |
| `NO_G3_DRAFT_LM` | unset (`0`) | Set to `1` to keep the MTP draft LM head in G4 instead of repacking to G3 at load time. |
| `HIP_ARCH` | `gfx1151` | Target AMDGPU architecture passed to `clang++` in `build_hip_gfx1151.sh`. |
| `HIP_CLANG` | auto-detected | Explicit path to ROCm `clang++` binary. |

## 6. Verified Benchmarks (Strix Halo `gfx1151`, 40 CUs, Clock `high`, Wave-5: Fused BF16 HC Prefill + 8-Slot Single-Pass `M=16`)

Measured live on AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 128 GB unified LPDDR5X, `--slots 8 --max-seq 131072` elastic KV) with `/dev/shm/qwen4-g34mix.q4h` (`15.56 GiB`) + official 1-layer MTP (`DRAFT_VOCAB=49152`) + 3-Gear Dynamic N-gram (`M=4 ↔ M=8 ↔ M=16`, 100% lossless full-248K target verification), **8-Slot Single-Weight-Pass `M=16` (`2 tok/slot`) Batched Decode**, **Fused BF16 HyperConnections + Weight-Side FWHT-256 Prefill**, Grouped BF16 WMMA MoE, 128K Online-Softmax WMMA QSA, and `hipBLASLt` Layer 1 PLE:

### Single-Stream Decode (`C=1`, 512 tokens; Korean 192 tokens)

| Workload | Prompt TTFT | Pure Decode | End-to-End |
|---|---:|---:|---:|
| Edit (Code, 3-Gear `M4/M8/M16`) | `0.510 s` | **197.70 tok/s** | **165.43 tok/s** |
| C Doubly Linked List | `0.138 s` | **166.59 tok/s** | **159.71 tok/s** |
| Structured JSON (16-item HTTP Schema) | `0.139 s` | **143.37 tok/s** | **138.27 tok/s** |
| Rust Lock-Free Ring Buffer + LRU | `0.122 s` | **131.68 tok/s** | **127.90 tok/s** |
| English Technical Prose | `0.120 s` | **111.01 tok/s** | **108.40 tok/s** |
| Korean Technical Explanation | `0.141 s` | **77.80 tok/s** | **73.97 tok/s** |

### Multi-Stream Cross-Slot Batched Decode (`C=4` `4x4` & `C=8` Adaptive `8x2 ↔ 2x(4x4)` Auto-Gear, Distinct Salted Requests)

| Concurrency & Workload | Max TTFT | Aggregate Pure Decode | Aggregate E2E | Per-Slot Avg |
|---|---:|---:|---:|---:|
| `Edit (Code)` `C=4` | `2.03 s` | **249.32 tok/s** | **150.67 tok/s** | `51.9 tok/s` |
| `Edit (Code)` `C=8` (`2x(4x4)` auto) | `3.62 s` | **245.58 tok/s** | **156.10 tok/s** | `24.8 tok/s` |
| `C-Code` `C=4` | `0.61 s` | **217.90 tok/s** | **186.62 tok/s** | `52.8 tok/s` |
| `C-Code` `C=8` | `1.22 s` | **198.27 tok/s** | **170.66 tok/s** | `24.9 tok/s` |
| `JSON` `C=8` (`8x2` auto) | `1.22 s` | **194.74 tok/s** | **166.53 tok/s** | `24.5 tok/s` |
| `JSON` `C=4` | `0.61 s` | **183.83 tok/s** | **161.13 tok/s** | `46.1 tok/s` |
| `Prose` `C=8` (`8x2` auto) | `1.20 s` | **183.14 tok/s** | **160.88 tok/s** | `22.4 tok/s` |
| `Prose` `C=4` | `0.61 s` | **133.38 tok/s** (`145.81 sum`) | **119.20 tok/s** | `36.5 tok/s` |

### Prefill & GPU Prefix Snapshot Cache (Fused BF16 HC + Weight-Side FWHT-256 + Grouped BF16 WMMA MoE + WMMA QSA)

| Context Length | Exact Tokens | Cold Prefill (TTFT) | Warm GPU Snapshot Replay (TTFT) |
|---|---:|---:|---:|
| `~4K` Context | `4,086` | **1,887.1 tok/s** (`2.165 s`) | **59,463.2 tok/s** (`0.0687 s`, bit-exact) |
| `~16K` Context | `15,966` | **1,718.7 tok/s** (`9.290 s`) | **197,317.2 tok/s** (`0.0809 s`, bit-exact) |
| `~32K` Context | `32,436` | **1,505.0 tok/s** (`21.552 s`) | — |

### CLI Benchmark Command

```bash
DRAFT_VOCAB=49152 ./target/release/qwen4_hip \
  --q4h /dev/shm/qwen4-g34mix.q4h \
  --mtp /models/qwen4-mtp-1207-g4.q4h \
  --tokenizer /models/Qwen4-35B-A3B-NVFP4/tiktoken.model \
  --prompt "Implement a complete doubly linked list in C with insert, delete, and reverse." \
  --tokens 512
```
