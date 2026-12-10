# brane-amd — Qwen4-35B-A3B on AMD Strix Halo (`gfx1151`)

Pure Rust + custom RDNA 3.5 (`gfx1151`) HIP kernels for serving **Qwen4-35B-A3B** with 1-layer official MTP speculative decoding (G3/G4 mixed precision, lossless target verification), OpenAI-compatible `/v1/chat/completions` + MCP tool calling, real-time SSE streaming, and **4-slot × 131K concurrent context** (~16.6 GiB total resident memory).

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

## 6. Verified Benchmarks (Strix Halo `gfx1151`, 40 CUs, Clock `high`)

Measured live on AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 128 GB unified LPDDR5X, `16.6 GiB` resident across 4 × 131K slots) with `/dev/shm/qwen4-g34mix.q4h` (`15.56 GiB`) + official 1-layer MTP speculative decoding (`DRAFT_VOCAB=49152`, 100% lossless full-248K target verification, zero-spill `Occupancy=16` Wave32 HIP kernels, and `mmap` + LUT Layer 1 PLE):

### Single-Stream Decode (`C=1`, 512 tokens)

| Workload | Prompt TTFT | Pure Decode | End-to-End |
|---|---:|---:|---:|
| C Doubly Linked List | `0.148 s` | **172.6 tok/s** | **164.7 tok/s** |
| Structured JSON (16-item HTTP Schema) | `0.147 s` | **149.9 tok/s** | **144.0 tok/s** |
| Rust Lock-Free Ring Buffer + LRU | `0.129 s` | **126.1 tok/s** | **122.4 tok/s** |
| English Technical Prose | `0.124-0.127 s` | **96.2-108.4 tok/s** | **94.1-103.4 tok/s** |
| Korean Technical Explanation | `0.151 s` | **75.2 tok/s** (`88.3` full draft) | **71.3 tok/s** |

### Multi-Stream Cross-Slot Batched Decode (`M=8` / `M=16` Single-Weight-Pass Verify, 384 tok/stream)

| Concurrency & Workload | Total Gen | Max TTFT | Aggregate Pure Decode | Aggregate E2E | Per-Stream Decode |
|---|---:|---:|---:|---:|---:|
| `C=1` (1 Stream, C Code) | 384 | `0.165 s` | **169.9 tok/s** | **158.7 tok/s** | `[169.9]` |
| `C=2` (2 Streams, `M=8` Batched C Code) | 768 | `0.328 s` | **213.6 tok/s** | **196.2 tok/s** | `[106.8, 102.2]` |
| `C=4` (4 Streams, `M=16` Batched C Code) | 1,536 | `0.651 s` | **224.1 tok/s** | **205.2 tok/s** | `[59.0, 53.0, 54.9, 53.5]` |
| `C=4` (4 Streams, `M=16` Batched JSON) | 1,536 | `0.645 s` | **200.4 tok/s** | **185.3 tok/s** | `[50.0, 50.1, 49.4, 47.6]` |
| `C=4` (4 Streams, Mixed C/JSON/Rust/Prose) | 1,536 | `0.488 s` | **180.5-201.9 tok/s** | **171.1 tok/s** | `[55.8, 44.5, 54.0, 47.6]` |

### Prefill & GPU Prefix Snapshot Cache (`hipBLASLt` BF16 WMMA Full-Prefix FlashAttention)

| Context Length | Exact Tokens | Cold Prefill (TTFT) | Warm GPU Snapshot Replay (TTFT) |
|---|---:|---:|---:|
| Short Chat Prompt | `42-50` | **356-403 tok/s** (`0.124 s`) | — |
| `~4K` Context | `4,087` | **849.9 tok/s** (`4.809 s`) | **57,827.8 tok/s** (`0.0707 s`) |
| `~8K` Context | `8,136` | **839.9 tok/s** (`9.687 s`) | **106,884.5 tok/s** (`0.0761 s`) |
| `~16K` Context | `15,966` | **810.2 tok/s** (`19.705 s`) | **192,015.0 tok/s** (`0.0831 s`) |

### CLI Benchmark Command

```bash
DRAFT_VOCAB=49152 ./target/release/qwen4_hip \
  --q4h /dev/shm/qwen4-g34mix.q4h \
  --mtp /models/qwen4-mtp-1207-g4.q4h \
  --tokenizer /models/Qwen4-35B-A3B-NVFP4/tiktoken.model \
  --prompt "Implement a complete doubly linked list in C with insert, delete, and reverse." \
  --tokens 512
```
