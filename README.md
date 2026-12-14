# Inkling and Cyber-Tiel for Apple Silicon

**Chat with an AI on your Mac.** Try **Cyber-Tiel** for quick text answers. Pick **Inkling** if you also want to ask about pictures.

## What got faster?

![Time for a full math answer fell from 7.97 to 2.73 seconds on Cyber-Tiel and from 5.88 to 3.86 on Inkling. Three file follow-ups fell from 22.29 to 0.74 seconds and from 57.56 to 2.82 seconds respectively.](./docs/answer-times.png)

- **Ask a simple question.** We tried [a math question](./results/26_riemann_hypothesis.md) with quick replies turned on. Cyber-Tiel finished in **2.73 seconds** and Inkling in **3.86 seconds**. Quick replies can miss details, so check important answers.
- **Ask about the same file again.** Put the file before your question so the AI can skip reading most of it again. We timed [three follow-ups](#coding-latency-and-verified-rewrites) after the first question. Together they took **0.74 seconds** on Cyber-Tiel and **2.82 seconds** on Inkling.
- **Change one line.** Cyber-Tiel can reuse the lines that stay the same. In one repeat test, it returned the edited file in **2.59 seconds** instead of 3.98.

We timed these examples on a 36 GB M3 Max after the model had loaded. Your times may differ.

## Start chatting on your Mac

Click the Apple menu, then **About This Mac**. We recommend an M3 or newer with **36 GB of memory for Cyber-Tiel** or **32 GB for Inkling**. Allow about **25 GB of free storage** for one model and its tools.

### 1. Get ready once

Press **Command + Space**, type **Terminal**, then press **Return**. Copy one box at a time, paste it into Terminal and press **Return**.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), a tool that sets up Python for you. Then quit and reopen Terminal. Skip this box if you already have uv.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

The next box creates a folder called `MacChat`. If your Mac asks for developer tools, click **Install**, wait, then paste this box again. Skip it if you already set up `MacChat`.

```bash
git clone https://github.com/0xroyce/Inkling-2-Mini-Cyber-Optimisation.git ~/MacChat &&
cd ~/MacChat && uv sync --python 3.13
```

### 2. Pick one model to download

Copy just one box. Wait for the download to finish. You can skip this step next time.

**Cyber-Tiel** · 20.1 GB

```bash
cd ~/MacChat && .venv/bin/hf download 0xroyce/Cyber-Tiel-Coder-35B-A3B-MTPLX-Head4-FastGDN \
  --local-dir models/Cyber-Tiel-Coder-35B-A3B-MTPLX-Head4-FastGDN
```

**Inkling** · 17.2 GB

```bash
cd ~/MacChat && .venv/bin/hf download 0xroyce/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed \
  --local-dir models/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed
```

### 3. Start chatting

Run the box that matches your download. **Next time, start here.**

**Cyber-Tiel**

```bash
cd ~/MacChat && CTX_SIZE=8192 ./serve-cyber-tiel.sh --open-browser
```

**Inkling**

```bash
cd ~/MacChat && CTX_SIZE=8192 ./serve.sh --open-browser
```

Leave Terminal open. The first start can take a minute. When you see **MTPLX is ready**, a chat page should open. If it doesn’t, type `http://127.0.0.1:8000/` into your browser. Type a question and press **Return**.

> Explain the Riemann hypothesis like I'm five. Why do people care about prime numbers?

**To stop**, click Terminal and press **Control + C**. Stop one model before starting the other.

### Want a quicker reply?

In the chat page, click the **three lines** at the top if the settings are hidden. Under **Output**, set **Reasoning** to **Hide thinking**. Choose **Auto** to switch back.

For the quick replies we timed, use Terminal. On Inkling, the command also helps the model skip extra thinking. Leave the first window running, press **Command + N** in Terminal and paste this box into the new window.

```bash
cd ~/MacChat && .venv/bin/python clients/client_example.py --temperature 0 --no-thinking \
  "Explain the Riemann hypothesis like I'm five. Why do people care about prime numbers?"
```

The answer appears in the second window. Put your own question inside the quotes. Remove `--no-thinking` to try the usual setting.

---

## Benchmark details and credits

**Optimization & Benchmarks:** [0xroyce](https://github.com/0xroyce)  
**Original Cyber Model:** [`sergiogmn/Inkling-2-Mini-Cyber-GGUF`](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF) by **sergiogmn**  
**Repository:** [https://github.com/0xroyce/Inkling-2-Mini-Cyber-Optimisation](https://github.com/0xroyce/Inkling-2-Mini-Cyber-Optimisation)  
**Hugging Face Collection:** [0xroyce/Inkling-2-Mini-Cyber (Apple Silicon)](https://huggingface.co/collections/0xroyce/inkling-2-mini-cyber-apple-silicon-6b0efc9c89761023ba579e37)

End-to-end Apple Silicon inference optimization, zero-quality-loss LoRA splicing, hardware roofline profiling, and reproducible benchmarking for **sergiogmn**'s [`sergiogmn/Inkling-2-Mini-Cyber-GGUF`](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF) (itself fine-tuned on Thinking Machines Lab's 26.4B looped sparse MoE `thinkingmachines/Inkling-2-Mini`). All credit for the Cyber fine-tune belongs to **sergiogmn**.

Measured on an **Apple M3 Max (14-core CPU, 30-core GPU, 36 GB Unified Memory, 300 GB/s)**:

| Metric | LM Studio Baseline (`AP-Q3_K_XL` GGUF) | Optimized (`MTPLX 2.13.3` + 8-bit Attn + Native MTP) | Speedup |
|---|---:|---:|---:|
| **Short Decode** *(44 → 256 tok)* | 23.26 tok/s | **56.41 tok/s** | **2.43× (+142.5%)** |
| **Medium Decode** *(1.8K → 256 tok)* | 21.95 tok/s | **58.13 tok/s** | **2.65× (+164.8%)** |
| **Long Decode** *(7.1K → 256 tok)* | 20.59 tok/s | **64.51 tok/s** *(68.4 peak)* | **3.13× (+213.3%)** |
| **7.1K Cold Prefill (TTFT)** | 51.04s *(139 tok/s)* | **14.41s** *(492 tok/s)* | **3.54× faster** |
| **98%-Shared Prefix TTFT** | 3.22s | **0.31s** | **10.4× faster** |
| **Warm / SSD-Cached 7.1K TTFT** | 0.25s *(RAM only)* | **0.07s RAM / 1.31s SSD** | **719× vs. cold** |
| **Weight Precision** | 3-bit mixed GGUF (`iq3_xxs`/`q3_K`) | **Native `nvfp4` MoE + 8-bit attention** | **Higher precision** |

---

## Pre-Built Hugging Face Model Packs (No Local Splicing Needed)

All four pre-spliced Apache-2.0 Apple Silicon packs (preserving `sergiogmn`'s 20 Cyber LoRA target matrices at 8-bit) are published on Hugging Face:

| Hugging Face Repository | Size | M3 Max Decode | Best For |
|---|---:|---:|---|
| **[`0xroyce/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed`](https://huggingface.co/0xroyce/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed)** | 17.2 GB | **56.4–68.4 tok/s** | Default zero-loss tier (32–36 GB+ Macs) |
| **[`0xroyce/Inkling-2-Mini-Cyber-MTPLX-Speed-Head4`](https://huggingface.co/0xroyce/Inkling-2-Mini-Cyber-MTPLX-Speed-Head4)** | 16.3 GB | **56.5–61.4 tok/s** | Balanced (`-0.9 GB` RAM, 144/144 attn @ 8-bit) |
| **[`0xroyce/Inkling-2-Mini-Cyber-MTPLX-Bare-Speed`](https://huggingface.co/0xroyce/Inkling-2-Mini-Cyber-MTPLX-Bare-Speed)** | 16.1 GB | **51.8–61.8 tok/s** | 24 GB Macs (`-1.15 GB` RAM, 13.8s 7K TTFT) |
| **[`0xroyce/Inkling-2-Mini-Cyber-MLX-4bit`](https://huggingface.co/0xroyce/Inkling-2-Mini-Cyber-MLX-4bit)** | 15.6 GB | **29.5–32.1 tok/s** | Drop-in LM Studio GUI / `mlx-lm` |

You can also run Inkling directly from Hugging Face without the project folder.

```bash
uv tool install "mtplx>=2.13.3"
MTPLX_INKLING_PROMPT_FLASH=on mtplx serve \
  --model 0xroyce/Inkling-2-Mini-Cyber-MTPLX-Optimized-Speed \
  --generation-mode mtp --depth 3 --context-window 16384 --profile sustained --port 8000
```

---

## Optional build from scratch for Inkling

Skip this section if you downloaded a ready-made model above.

Requires **macOS on Apple Silicon** (32 GB+ Unified Memory recommended for `optimized-speed`, 24 GB+ for `bare-speed`) and [`uv`](https://docs.astral.sh/uv/).

### 1. Install, Download & Splice (~16 GiB download)

```bash
git clone https://github.com/0xroyce/Inkling-2-Mini-Cyber-Optimisation.git
cd Inkling-2-Mini-Cyber-Optimisation

# Default: zero-loss 8-bit attention + native NVFP4 MoE + 54-tensor block-8 MTP (56–68 tok/s)
./setup.sh
```

Other supported recipes:

```bash
./setup.sh --recipe speed-head4        # 8-bit attn + 4-bit MSE head/embed (up to 61.4 tok/s @ 1.8K, -0.9 GB RAM)
./setup.sh --recipe cyber-bare-speed   # 24 GB Mac tier: 4-bit non-Cyber attn/head/embed + 8-bit Cyber wo_ud (-1.15 GB RAM, 13.8s 7K TTFT)
./setup.sh --recipe optimized-quality  # BF16 attention + NVFP4 MoE + MTP (highest precision)
./setup.sh --recipe lmstudio-mlx       # Native MLX-4bit pack for LM Studio GUI (~32 tok/s)
```

> **macOS Power Mode Tip (measured +55% swing!):** On MacBook Pro with Apple Silicon, verify macOS is **not** in Low Power Mode (`pmset -g | grep powermode` should show `0` Automatic or `2` High Power — **not** `1` Low Power). We measured `powermode 1` on AC Power silently throttling the exact same model from **57.06 → 36.24 tok/s** (`42.0 → 65.1 ms/round`, `-36.5%`).

### 2. Start the Optimized Local Server

```bash
./serve.sh
```

Defaults to `http://127.0.0.1:8000` with `CTX_SIZE=16384` (safe default for 36 GB Macs; use `CTX_SIZE=8192` for strict zero-swap under heavy desktop load or `CTX_SIZE=65536` on 64 GB+ Macs), `DEPTH=3`, `MTPLX_INKLING_PROMPT_FLASH=on`, and persistent RAM + SSD prefix caching.

Endpoints exposed simultaneously:
- **Built-in Web Chat UI (with thinking blocks, vision & live telemetry):** `http://127.0.0.1:8000/`
- **OpenAI API (`/v1/chat/completions`, `/v1/responses`):** `http://127.0.0.1:8000/v1`
- **Anthropic API (`/v1/messages`):** `http://127.0.0.1:8000`

Override defaults anytime via environment variables:

```bash
PORT=8080 CTX_SIZE=32768 DEPTH=3 ./serve.sh
```

---

## Connecting Clients & Coding Agents

All launcher scripts use per-run environment overrides and **never modify your existing cloud API settings**.

| Client | Command / Config | Protocol |
|---|---|---|
| **Built-in Web UI** | Open `http://127.0.0.1:8000/` | Browser (text + vision) — **recommended** |
| **Aider** | `./clients/aider.sh` | OpenAI `/v1` (lean ~1–3K prompts) |
| **OpenCode** | `./clients/opencode.sh` | OpenAI `/v1` |
| **Codex CLI** | `./clients/codex.sh` | OpenAI `/v1/responses` |
| **Claude Code** | `./clients/claude-code.sh` | Anthropic `/v1/messages` *(experimental — **not recommended on 36 GB Macs**, see Limitations below)* |
| **Python Streaming CLI** | `python3 clients/client_example.py "Your prompt"` | OpenAI `/v1` (stdlib only) |
| **IDE / Desktop Apps** *(Zed, Cline, Roo Code, Continue, Cursor, Cherry Studio, AnythingLLM, Open WebUI)* | Base URL `http://127.0.0.1:8000/v1`, Model `inkling-2-mini-cyber-mtplx-optimized-speed`, Key `mtplx-local` | OpenAI `/v1` |

---

## Honest Limitations & Realistic Expectations

A **2.4×–3.1× speedup** on a 36 GB M3 Max (`23 → 56–68 tok/s`) makes `Inkling-2-Mini-Cyber` **very responsive for interactive chat, security Q&A, single-turn code review, and lightweight single-file edits** — **not** a drop-in local replacement for frontier cloud models inside heavy agentic coding harnesses like Claude Code.

In real-world testing on a 36 GB M3 Max, **Claude Code was not practically usable** against this local setup for four concrete reasons:

1. **Claude Code's 15K–25K token prompts vs. Inkling's ~490 tok/s prefill:**
   - Claude Code injects **15,000–25,000+ tokens** on Turn 1 (system prompt, tool schemas, workspace context) and grows rapidly to 40K+ tokens after a few file reads.
   - Because Inkling-2-Mini loops layers 6–17 **3× (48 effective passes)** with custom short convolutions and cross-pass controllers, M3 Max prefills at **`~490–513 tok/s`** (3–4× slower than non-looped MoEs). A cold 20K-token prompt takes **~40–50 seconds** before the first token arrives, and Claude Code's background helper calls (titles, summaries, subagents) compete for the single local slot and can evict the prefix cache, triggering repeated long stalls.
2. **36 GB Unified Memory swap cliff:**
   - The weights occupy **15.0–16.0 GiB** on their own. On a 36 GB Mac running macOS + browser/IDE, MTPLX itself flags `8,192` tokens as the safe machine-bound window; pushing a 20K–64K agent session + KV cache + Metal scratch buffers past ~27 GiB forces macOS swap, collapsing throughput from ~60 tok/s down to single digits or triggering HTTP `507` memory rejections.
3. **Thinking-token latency tax in multi-step tool loops:**
   - Inkling-2-Mini emits `<think>` reasoning chains before every action. Spending 800–1,500 thinking tokens before *each* read, grep, or edit at ~55–65 tok/s adds **15–30 seconds per micro-step** — turning a 6-step coding task into several minutes.
4. **3.4B-active model capability ceiling:**
   - Inference optimization accelerates tok/s without increasing intelligence. A 3.4B-active model with a Cyber LoRA (`scale=1.55`) frequently struggles with Claude Code's strict multi-tool Anthropic schema and multi-file editing discipline compared to frontier models.

### How much faster could single-user generation get?

A rough bandwidth estimate for fresh text is `300 GB/s × (depth + 1) / GB per target round`. Count the packed tensors and quantization metadata from the local safetensors headers. Assume one read per layer visit, perfect overlap of expert choices across verification rows, perfect acceptance, and free drafts and KV traffic.

| Pack | Optimistic weight traffic per round | Tokens per round | Bandwidth estimate |
|---|---|---:|---:|
| Inkling Optimized-Speed | 1.72 GB routed experts (8/128 over 48 visits) + 1.42 GB attention + 0.49 GB head | 4 | ~330 tok/s |
| Cyber-Tiel FastGDN | 0.57 GB routed experts (8/256 over 40 layers) + 0.91 GB other trunk weights + 0.29 GB head | 3 | ~510 tok/s |

These are optimistic estimates for the current MTP paths. Actual traffic depends on cache hits, routing and context length. Rejected proposals reduce how many tokens each round commits. Long verified prompt copies can exceed the assumed round width.

- Published **1,000–10,000+ tok/s** numbers come from completely different hardware and/or batching regimes:
  - **10,000+ tok/s aggregate:** Batched datacenter serving (`batch = 64–512` concurrent users) on **8× H200 / 8× B200** nodes (`38–64 TB/s` aggregate HBM3e bandwidth, `130–210×` M3 Max) with vLLM / SGLang / TensorRT-LLM, or prefill-only numbers.
  - **1,000–3,000+ tok/s single-user:** On-chip SRAM ASICs (Cerebras / Groq, `80–220 TB/s`) or multi-GPU B200 NVLink tensor-parallel deployments (`64 TB/s` + native hardware FP4 Tensor Cores).
  - **Apple Silicon scaling:** Higher-bandwidth Macs (**M3/M4/M5 Max 546–800 GB/s**, **Ultra 800+ GB/s**) scale roughly linearly with memory bandwidth (~100–130+ tok/s peak on M5 Max 128 GB).

**Practical recommendation:** Use `Inkling-2-Mini-Cyber` on Apple Silicon for **private chat, cybersecurity/engineering Q&A, offline log/code analysis, and lean single-turn edits (`./clients/aider.sh`)**. For **Claude Code on a 36 GB Mac**, switch to our **Phase 2 `Cyber-Tiel-Coder-35B-A3B-MTPLX-Head4-FastGDN` + Custom Metal Whole-MoE v7** stack below (**103–118 tok/s** live decode, **5.96s** 6.8K prefill, **18.7 GiB** loaded, **22.5 KB/tok** O(1) GDN KV growth).

---

## Phase 2: Claude Code on 36 GB Mac — `Cyber-Tiel-Coder-35B-A3B` (`103–118 tok/s` + Custom Metal Kernel)

To solve Inkling's 48-pass prefill bottleneck (~490 tok/s) and 36 GB RAM wall for **15K–25K token Claude Code sessions**, we optimized **peculiar-ragdoll**'s [`peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-MLX-oQ4e-MTP`](https://huggingface.co/peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-MLX-oQ4e-MTP) (MIT license, `Qwen3_5Moe` 35.95B total / 3B active, 30 O(1) Gated DeltaNet + 10 full-attention layers, 256 experts `top_k=8`, 42 native MTP tensors) to the M3 Max hardware roofline:

- **Pre-Built Hugging Face Pack:** **[`0xroyce/Cyber-Tiel-Coder-35B-A3B-MTPLX-Head4-FastGDN`](https://huggingface.co/0xroyce/Cyber-Tiel-Coder-35B-A3B-MTPLX-Head4-FastGDN)** (`18.25 GiB` trunk / `18.7 GiB` loaded, MIT)

### Five Stacked Apple Silicon Optimizations

1. **Zero-Day `mlx-lm`/`mtplx` Trunk-Norm Double-Shift Fix ([`scripts/fix_oq4e_mtp_pack.py`](./scripts/fix_oq4e_mtp_pack.py)):** Upstream `oQ4e-MTP` packs store already-shifted (`+1.0`) trunk norms while keeping 42 `mtp.*` tensors inside trunk shards, causing `mlx_lm.models.qwen3_5_moe.Model.sanitize()` to add `+1.0` a second time (corrupting outputs and collapsing MTP acceptance to `6.25%`). Extracting `mtp.*` into a sidecar `mtp.safetensors` restored coherent outputs and lifted `mtplx tune` to **97.5% MTP1 acceptance / 102.5 tok/s**.
2. **4-Bit MSE `lm_head` + `embed_tokens` (`Head4`, `-510 MB` RAM):** Verified via [`benchmarks/bench_a3b_metal_kernels.py`](./benchmarks/bench_a3b_metal_kernels.py): `K=2048` hits MLX's vectorized 4-bit `qmv_fast`, cutting `lm_head` latency **1.73×** (`2.19 ms → 1.27 ms`).
3. **Custom Zero-Copy Metal Whole-MoE Fusion v7 ([`scripts/oq4e_metal_moe.py`](./scripts/oq4e_metal_moe.py), [`scripts/metal_hook/sitecustomize.py`](./scripts/metal_hook/sitecustomize.py)):** `mtplx`'s built-in `MTPLX_A3B_WHOLE_MOE_FUSION` rejects `oQ4e` mixed-precision packs (8-bit `gs=128` `shared_expert` + dense BF16 router). Our custom 2-launch `mlx.fast.metal_kernel` fuses all 8 routed 4-bit `gs=64` experts (pre-scaled zero-shift `qdot4`) **plus** the 9th 8-bit `gs=128` `shared_expert` + weighted combine across all **41/41** MoE blocks (40 trunk + 1 MTP) using **+0.00 GB extra RAM** (zero-copy buffer pointers, 2 rows/simdgroup, hardware-SLC-parallel across verify rows):
   - Cold-DRAM 40-layer MoE on 20.73 GB real weights: `M=1`: `6.77 → 5.55 ms` (**1.22×**), `M=2`: `7.42 → 5.77 ms` (**1.29×**), `M=3` (`depth=2` verify): `8.92 → 7.10 ms` (**1.26×**, `-1.82 ms/step`).
4. **Lossless FR-Spec 64K Draft Head Pruning + Blocked-Sequential GDN Prefill:** Enables `MTPLX_FRSPEC_DRAFT=1` + `MTPLX_FRSPEC_VOCAB=builtin:qwen38-code-64k` + `MTPLX_FRSPEC_LEGACY=1` (prunes only the draft head `248K → 64K`, full 248K target verification = exact target distribution) and `MTPLX_GDN_BLOCKED_PREFILL=1` (~8× lower k/q DRAM traffic across all 30 GDN prefill layers).
5. **Selective 4-Bit MSE `FastGDN` (`18.7 GiB` loaded, `-1.4 GiB` footprint vs `Head4`):** Converts only the 110 large 8-bit GDN (`in_proj_qkv/z/out_proj`) and Full-Attention (`q_proj/o_proj`) projections to 4-bit MSE `gs=64` (every input dim is `2048`/`4096` → hits 4-bit `qmv_fast`) and strips 333 dead BF16 `vision_tower.*` tensors (`-852 MiB` disk), while preserving **246 sensitive modules at exact 8-bit** (`in_proj_a`, `in_proj_b`, `k_proj`, `v_proj`, `shared_expert`, `shared_expert_gate`, `mtp.safetensors`) and leaving all **256 routed experts untouched**. Cuts live verify latency from `18.67 ms → 16.33 ms` (`-2.34 ms/step`).

### Verified `Cyber-Tiel-Coder-35B-A3B` Ablation Ladder (M3 Max 36 GB, `powermode 2`, SSD cache off)

| Run | Stack | Loaded RAM | Short (220t) | 1.8K Context | Shared Prefix (0.13s TTFT) | 6.8K Context | 6.8K Cold / Warm TTFT |
|---|---|---:|---:|---:|---:|---:|---:|
| `18_cyber_tiel_35b_mtplx_d2` | Fixed sidecar `oQ4e` (`depth=2`, stock MoE) | 20.6 GiB | 86.28 tok/s | 96.19 tok/s | 84.16 tok/s | 78.69 tok/s | 6.44s / 29 ms |
| `19_cyber_tiel_35b_head4_d2` | + `Head4` (4b MSE `lm_head` + `embed`) | 20.1 GiB | 87.37 tok/s | 90.56 tok/s | 93.10 tok/s | 82.53 tok/s | 6.36s / 28 ms |
| `20_cyber_tiel_35b_head4_frspec_gdn_d2` | + Lossless FR-Spec 64K + Blocked GDN | 20.1 GiB | 91.63 tok/s | 96.78 tok/s | 98.06 tok/s | 91.39 tok/s | 6.17s / 28 ms |
| `22_cyber_tiel_35b_head4_metal_v7_frspec_gdn_d2` | + Custom Metal Whole-MoE v7 (`41/41`, +0 GB) | 20.1 GiB | 89.36 tok/s | 104.18 tok/s | 102.06 tok/s | 95.02 tok/s | 6.18s / 28 ms |
| **`24_cyber_tiel_35b_head4_fastgdn_metal_v7_frspec_d2`** | **+ Option 1A `FastGDN` (`114.8` warmup, `118.0` codegen)** | **18.7 GiB** | **104.53 tok/s** | **110.69 tok/s** *(111.5 peak)* | **108.60 tok/s** | **102.97 tok/s** *(103.1 peak)* | **5.96s / 11 ms** *(1,139 tok/s PP)* |

### Realistic 16K–22K Claude Code Multi-Turn Workload (`benchmarks/bench_claude_code_16k.py`)

- [Run 23](./results/23_cyber_tiel_35b_claude_code_16k_metal_v7.json) used Head4 with Metal v7. The first 16,533-token prompt took **18.93 s** to first token and decoded at **83.26 tok/s**. The next turns reused 16,384 and 17,408 tokens and took **1.57 s** and **1.40 s** to first token. They repeated the truncated first reply at 199 and 225 tok/s. All three stopped at the token limit.
- **20.5K–22.2K 3-Turn Session (`results/21`):** `23.50s` cold → **`1.63–1.76s` warm TTFT** (`20.5K–21.4K` cached), **`70.8–77.1 tok/s`** decode, zero new swap (`-32 MB` delta).
- **36 GB Mac Memory Note:** `serve-cyber-tiel.sh` sets `MTPLX_PREFILL_CHUNK_SIZE=512`, `MTPLX_PREFILL_CHUNK_SIZE_DENSE=512`, `MTPLX_SESSION_BANK_MAX_BYTES=1536M`, `--ssd-session-cache on`, and `--allow-swap` (default on) so heavy desktop apps + browser tabs do not trigger false-positive HTTP `507` refusals from MTPLX's conservative `2.44 GiB` flat prefill estimator. With `FastGDN` (`18.7 GiB` weights), `mtplx` gains **+1.4 GiB** of extra session-bank headroom (`5.3G` vs `3.9G`).

### Quickstart (`Cyber-Tiel-Coder-35B-A3B` + Claude Code)

```bash
# Option A: Pull pre-built FastGDN pack directly from Hugging Face
.venv/bin/hf download 0xroyce/Cyber-Tiel-Coder-35B-A3B-MTPLX-Head4-FastGDN \
  --local-dir models/Cyber-Tiel-Coder-35B-A3B-MTPLX-Head4-FastGDN

# Option B: Build locally from upstream peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-MLX-oQ4e-MTP
.venv/bin/python scripts/fix_oq4e_mtp_pack.py \
  --src-dir models/Cyber-Tiel-Coder-35B-A3B-MLX-oQ4e-MTP \
  --out-dir models/Cyber-Tiel-Coder-35B-A3B-MTPLX-Head4-FastGDN \
  --head4 --fast-gdn --strip-vision

# Terminal 1: Start server (defaults to FastGDN + Metal Whole-MoE v7 + FR-Spec 64K + Blocked GDN)
./serve-cyber-tiel.sh

# Terminal 2: Launch Claude Code (auto-detects model ID, zero changes to your cloud config)
./clients/claude-code-tiel.sh
```

---

## Coding latency and verified rewrites

### Put reusable source before the changing question

Start either server and keep it running. If you followed the guide above, open a second Terminal window and run `cd ~/MacChat` first. The Python client detects the model and sends the full UTF-8 file to `MTPLX_BASE_URL` (default `http://127.0.0.1:8000`). It reports cached tokens, first visible content and total time. The server still processes the file on the first request. Changing the file, switching models or evicting the cache can reduce reuse.

```bash
python3 clients/client_example.py --context-file scripts/fix_oq4e_mtp_pack.py --temperature 0 --no-thinking \
  "Which command-line flag removes vision weights? Return only the flag."
python3 clients/client_example.py --context-file scripts/fix_oq4e_mtp_pack.py --temperature 0 --no-thinking \
  "What is the default worker count of _quant4_mse? Return only the number."
```

[Run 25](./results/25_local_coding.json) compared four **different** questions about that source file. Each order started cold. The table measures the combined wall time for questions 2–4, including generation through the end of each stream. Both orders used greedy decoding with the same direct-answer options for each model.

| Model | Question first | File first | Follow-up speedup | Cached tokens per follow-up |
|---|---:|---:|---:|---:|
| Cyber-Tiel FastGDN | 22.29 s | 0.74 s | 30.05× | 4,864 |
| Inkling Optimized-Speed | 57.56 s | 2.82 s | 20.40× | 5,937 |

Both models gave identical, correct answers to the three follow-ups. Including the initial request, Inkling took 74.62 s vs 19.75 s (3.78×), passing all checks. Cyber-Tiel took 29.95 s vs 8.30 s. Its question-first reply to the first prompt enclosed the correct flag in backticks and failed the strict format check. These savings come from MTPLX reusing the prompt prefix. Long generated answers spend a larger fraction of their time decoding.

Use `--no-thinking` selectively. On three short tasks run twice each, `bench_answers.py` compared the API's `enable_thinking` flag alone. Cyber-Tiel passed 6/6 with reasoning enabled and 4/6 with it disabled, missing a Python slice twice. Inkling passed 4/6 with reasoning enabled and 6/6 with it disabled, repeating a number twice in the reasoning-enabled trials.

On the longer file test, Inkling hit the 64-token limit twice without a visible answer when using `enable_thinking=false` alone. For a matching local Inkling pack, the client's `--no-thinking` option and the graded coding benchmark also apply a `-100` logit bias to the tokenizer's `<|content_thinking|>` marker. This changes sampling and can slow long replies by disabling fused round replay. Other models or missing local tokenizers get only `enable_thinking=false`. Omitting the client flag preserves the server default.

### Cyber-Tiel full-file rewrites

If you used the guide above, stop the chat with **Control + C** and start it again with this command.

```bash
cd ~/MacChat && REWRITE=1 ./serve-cyber-tiel.sh --open-browser
```

For a different project folder, run `REWRITE=1 ./serve-cyber-tiel.sh` from that folder. This opt-in mode asks MTPLX to propose up to 255 tokens after an exact 16-token prompt match. The target model verifies proposals. Fuzzy matching and artificial stream pacing are off. Requests that rarely copy long spans can waste work, and changing verification widths can change greedy outputs. Use the default launcher for general chat.

For a one-line port change in `benchmarks/run_mtplx_bench.py`, the initial comparison measured 216.06 vs 341.30 tokens/s. A repeat on AC power reversed the run order and measured **229.49 vs 350.49 tokens/s (1.53×)**. Each mean includes one cold prompt and one warm prompt. Every rewrite produced the same 897-token result, matching the edited script except for the final newline. The repeat's cold request fell from 5.78 s to 4.37 s and the warm request from 3.98 s to 2.59 s.

On fresh text in the AC repeat, the same switch moved short decode from 77.02 to 78.54 tokens/s and medium decode from 78.56 to 75.33 tokens/s. The reasoning hashes changed. Both fresh-text tests hit 256 tokens before any answer content, so they measure throughput only.

### Reproduce the comparisons

Run 25 used a 36 GiB M3 Max in Low Power Mode with memory pressure, MTPLX 2.13.3 and MLX 0.32.2. The initial baseline started on battery and later runs started on AC. These small samples are specific to this machine and workload. The earlier high-power measurements have different conditions.

```bash
# Terminal 1. Start one server at a time. Restart before each lookup test.
export MTPLX_CCOPY_PROF=1 MTPLX_COMPILED_VERIFY_STATS=1
CTX_SIZE=8192 ./serve-cyber-tiel.sh --ssd-session-cache off
# Or use CTX_SIZE=8192 ./serve.sh --ssd-session-cache off for Inkling.

# Terminal 2. Use a fresh output name per model and configuration.
python3 benchmarks/bench_coding.py --suite lookup --out results/lookup.json
python3 benchmarks/bench_answers.py --out results/answers.json
python3 benchmarks/bench_coding.py --suite decode --out results/default-decode.json
# Restart Cyber-Tiel with REWRITE=1 and repeat the decode suite.
python3 benchmarks/bench_coding.py --suite decode --out results/rewrite-decode.json
```

## Verified Benchmark Evidence

The historical quick suite uses deterministic prompts (`temperature=0`, `seed=42`, `max_tokens=256`) via [`benchmarks/bench_api.py`](./benchmarks/bench_api.py). TTFT includes reasoning. All 16 trials in runs 11 and 24 stopped at the token limit with zero answer characters. New runs also record `first_content_s`, which is null if no nonblank answer arrived. Regenerate the comparison table with the following command.

```bash
python3 benchmarks/compare.py \
  results/01_lmstudio_baseline.json \
  results/03_llama_server_tuned.json \
  results/04_llama_server_dspark_n3.json \
  results/06_lmstudio_mlx_mtp.json \
  results/07_mtplx_cyber_ar.json \
  results/08_mtplx_cyber_mtp_default.json \
  results/11_mtplx_cyber_d3_flash.json \
  results/17_mtplx_cyber_speed_head4_d3_flash.json \
  results/16_mtplx_cyber_bare_speed_d3_flash.json
```

### 1. End-to-End Decode Throughput (tok/s)

| Run | Runtime & Quantization | Size | Short (44t) | Medium (1.8Kt) | Shared Prefix (1.8Kt) | Long (7.1Kt) | vs. Baseline |
|---|---|---:|---:|---:|---:|---:|---:|
| `01_lmstudio_baseline` | LM Studio `llama.cpp@2.83.0` (`AP-Q3_K_XL` 3-bit, `parallel=4`) | 14.3 GB | 23.26 | 21.95 | 21.80 | 20.59 | baseline |
| `03_llama_server_tuned` | `llama-server 1.1.0 b12774` (`AP-Q3_K_XL`, `-fa on -np 1 --cache-reuse 256`) | 14.3 GB | 23.88 | 23.51 | 23.38 | 22.23 | +2.7% to +8.0% |
| `04_llama_server_dspark_n3` | `llama-server 1.1.0` + `DSpark Q8_0` (`--spec-type draft-dspark`, `n_max=3`) | 15.0 GB | 16.23 | 18.75 | 15.96 | 20.02 | -2.8% to -30.2% |
| `06_lmstudio_mlx_mtp` | LM Studio `mlx-llm@1.15.2` (4-bit attn MLX, **0 MTP tensors**) | 15.6 GB | 32.07 | 30.46 | 30.30 | 29.54 | +37.9% to +43.5% |
| `07_mtplx_cyber_ar` | `mtplx 2.13.3` AR (**8-bit attn** + native `nvfp4` MoE, 38 Metal kernels) | 17.2 GB | 42.53 | 40.91 | 40.85 | 39.83 | +82.8% to +93.4% |
| `08_mtplx_cyber_mtp_default` | `mtplx 2.13.3` + 54-tensor block-8 MTP (`depth=3`) | 17.2 GB | 55.02 | 57.59 | 54.60 | 62.31 *(68.2 peak)* | +136.5% to +202.6% |
| **`11_mtplx_cyber_d3_flash`** | **`mtplx 2.13.3` Optimized-Speed (`8b attn/head`, `D3`, `PROMPT_FLASH=on`)** | **17.2 GB** | **56.41** | **58.13** | **54.59** | **64.51 *(68.4 peak)*** | **2.43×–3.13×** |
| `17_mtplx_cyber_speed_head4_d3_flash` | `mtplx 2.13.3` Speed-Head4 (`8b attn`, `4b MSE head/embed`, `D3`) | 16.3 GB | **56.54** | **60.73 *(61.4 peak)*** | 53.50 | 60.02 *(62.1 peak)* | **2.43×–2.91×** |
| `16_mtplx_cyber_bare_speed_d3_flash` | `mtplx 2.13.3` Cyber-Bare-Speed (`4b MSE non-Cyber`, `8b Cyber wo_ud`, `D3`) | **16.1 GB** | 51.77 | 57.72 | **59.95** | 58.27 *(61.8 peak)* | **2.23×–2.83×** |

### 2. Prefill & Prefix-Cache Latency (TTFT)

| Run | 1.8K Cold TTFT | 98%-Shared Prefix TTFT | 7.1K Cold TTFT (PP tok/s) | 7.1K Warm / SSD TTFT |
|---|---:|---:|---:|---:|
| `01_lmstudio_baseline` | 9.86s | 3.22s | 51.04s (139 t/s) | 0.25s / — |
| `03_llama_server_tuned` | 8.85s | 2.85s | 37.03s (192 t/s) | 0.24s / — |
| `06_lmstudio_mlx_mtp` | 4.17s | 4.12s *(no prefix cache)* | 15.39s (461 t/s) | 15.56s / — |
| **`11_mtplx_cyber_d3_flash`** | **3.66s (2.69×)** | **0.31s (10.4×)** | **14.41s (492 t/s, 3.54×)** | **0.07s / 1.31s SSD** |
| `16_mtplx_cyber_bare_speed_d3_flash` | **3.64s (2.71×)** | **0.32s (10.0×)** | **13.82s (513 t/s, 3.69×)** | **0.07s / —** |

### 3. M3 Max Metal MoE Roofline Microbenchmark

Measured directly via [`benchmarks/bench_metal_kernels.py`](./benchmarks/bench_metal_kernels.py) using Inkling-2-Mini's exact MoE geometry (`hidden=2304`, `moe_inter=1152`, `128` experts, `top_k=8`, `48` looped layer passes):

| Format | `B=1` Latency / Layer | 48-Pass MoE Total | Implied Single-Token MoE Ceiling | `B=4` Verify Cost (`B=4 / B=1`) |
|---|---:|---:|---:|---:|
| `nvfp4_gs16` *(native)* | 0.397 ms | 19.03 ms | **52.5 tok/s** | **2.05×** |
| `mxfp4_gs32` | 0.360 ms | 17.27 ms | 57.9 tok/s | 2.01× |
| `affine_4b_gs64` | 0.353 ms | 16.93 ms | 59.1 tok/s | 1.98× |
| `affine_4b_gs128` | 0.342 ms | 16.40 ms | 61.0 tok/s | 1.91× |

### 4. M3 Max MTP Draft-Depth Curve (`results/10_mtplx_depth_sweep.json`)

Novel non-repetitive decode prompt (`256` tokens, greedy):

| Depth | `D1` | `D2` | **`D3` (Optimal)** | `D4` | `D5` | `D6` | `D7` | `auto` (`DepthByYield`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Decode (tok/s)** | 52.31 | 52.36 | **57.06** | 53.02 | 50.11 | 44.95 | 40.97 | 52.95 |

---

## Engineering Findings: What Worked vs. What Didn't

1. **Why LM Studio GGUF was stuck at 20–23 tok/s & 51s prefill:** `AP-Q3_K_XL` relies on mixed 3-bit (`iq3_xxs`/`iq3_s`/`q3_K`) Metal shaders and older `llama.cpp` prefill paths, plus LM Studio defaulted to `parallel=4`. Upgrading to `llama.cpp 1.1.0 b12774` with `-fa on -np 1 --cache-reuse 256` gained `+8%` decode and `1.38×` faster 7K prefill (`results/02_llamabench_sweep.json`, `results/03_llama_server_tuned.json`), hitting the GGUF ceiling at ~24.4 tok/s.
2. **Why `DSpark` speculative decoding slowed `llama.cpp` down (-10% to -30%):** Even with 57.5–65.9% token acceptance, verifying 3–4 tokens simultaneously across a **128-expert sparse MoE** activates ~2.5–3× more distinct experts per pass across 48 looped layers, saturating the 300 GB/s bus faster than `llama.cpp`'s speculative verification pays back (`results/04_llama_server_dspark_n3.json`).
3. **Why LM Studio MLX stalled at 32 tok/s:** `lmstudio-community/Inkling-2-Mini-MLX-4bit` stripped all 54 `mtp.safetensors` drafter tensors (`mtp_tensors_present: 0`) and had no cross-request prefix KV cache (`4.12s` on shared prefix).
4. **How `MTPLX 2.13.3` broke past the 52.5 tok/s single-token MoE ceiling to 56–68 tok/s:**
   - 38 custom Inkling Metal kernels pushed pure AR (`07_mtplx_cyber_ar`) to **42.5 tok/s** (`23.5 ms/tok`, leaving only ~4.5 ms outside MoE across 48 passes).
   - Preserving all **54 `mtp.safetensors` block-8 Markov drafter tensors** at `depth=3` verifies `B=4` tokens in ~1.98× the MoE time while sharing dense attention, router, and `unembed` reads — lifting decode to **56.4–68.4 tok/s** with zero quality loss.
   - Tested and rejected experimental knobs that regressed 7K decode on 36 GB RAM: `MTPLX_INKLING_ROUND_COMMIT=1`, `MTPLX_INKLING_ATTEND_C=1` (`results/15`), and `MTPLX_INKLING_DRAFT_TABLE` (`results/14`).
5. **Zero-quality-loss splice verification & why naive 4-bit breaks Cyber LoRA:**
   - [`scripts/splice_cyber_mtplx.py`](./scripts/splice_cyber_mtplx.py) applies `sergiogmn`'s exact 6.6 MiB rank-16 LoRA (`layers 4..23 attn.wo_ud`, `alpha=32`, `r=16`, `scale=1.55` → effective scale `3.10`) directly to the 20 8-bit `wo_ud` matrices while keeping all 128 native `nvfp4` MoE experts, vision tower, and 54 MTP tensors **100% bit-identical**.
   - Measured splice fidelity across all 20 layers at 8-bit: **`amp_ratio = 0.9967–0.9995`**, cosine similarity **`0.80–0.92`** (`q_err/‖ΔW‖ = 0.44–0.76`). By contrast, naive 4-bit MSE re-quantization of `wo_ud` produces quantization noise **`5.0×–8.6×` larger than `‖ΔW‖`**, collapsing LoRA cosine down to **`0.16–0.23`**.
   - Greedy (`temp=0`) outputs matched pure AR (`07_mtplx_cyber_ar`) character-for-character on **4/4 cases** (`12_mtplx_cyber_d3_flash_dh4`) and **3/4 cases** (`11_mtplx_cyber_d3_flash`, single-word tie-break in `<think>` after 7K tokens).
6. **Why the 4-bit attention variant stayed near 56–68 tok/s on M3 Max:**
   - [`scripts/convert_cyber_bare_speed.py`](./scripts/convert_cyber_bare_speed.py) builds both **`Speed-Head4`** (`16.32 GB`, all 144 attention matrices kept at 8-bit, only `embed` + `unembed` quantized to 4-bit MSE) and **`Cyber-Bare-Speed`** (`16.06 GB`, 126 matrices at 4-bit MSE, all 20 Cyber `wo_ud` preserved at 8-bit).
   - Microbenchmarking MTPLX's fused Metal kernels explains why 4-bit attention yields only ~2–3.5% faster GPU rounds (`42.0 → 40.9 ms` short, `46.9 → 45.2 ms` 7.1K) instead of a large decode jump: Inkling's `hidden_size = 2304` divides by `256` (hitting MLX's vectorized `qmv_fast` at **8-bit**) but **not `512`** (missing `qmv_fast` at **4-bit**), so `B=4` verify latency is identical (`unembed`: `2.565` vs `2.567 ms`; `wq_du`: `0.404` vs `0.406 ms`), and the unchanged 48-pass `nvfp4` MoE trunk dominates ~80% of round time. Meanwhile, 4-bit attention slightly shifts target logits relative to the BF16 drafter (`46–70%` → `38–62%` acceptance).
   - **Takeaway:** **`Optimized-Speed`** (`11_mtplx_cyber_d3_flash`, 58.4 tok/s mean / 68.4 peak) is the best all-around tier on 32–36 GB+ Macs; **`Speed-Head4`** (`17`, `-0.9 GB` RAM, 60.7 tok/s @ 1.8K) and **`Cyber-Bare-Speed`** (`16`, `-1.15 GB` RAM, 13.82s 7.1K TTFT, 59.95 tok/s shared-prefix) are ideal when RAM is tight (24 GB Macs) while preserving 8-bit Cyber LoRA fidelity.
7. **macOS Power Mode trap (`powermode 1` vs `2`):** Back-to-back control checks caught macOS Low Power Mode on AC (`pmset -g` → `powermode 1`) silently throttling the exact same model by **1.55×** (`57.06 → 36.24 tok/s`, `42.0 → 65.1 ms/round`). Always verify Energy Mode is set to **Automatic (`0`)** or **High Power (`2`)** when benchmarking or serving locally.

---

## Repository Layout

```text
.
├── setup.sh                      # One-command env sync, download & Cyber LoRA splice (Inkling)
├── serve.sh                      # Peak 56–68 tok/s Inkling MTPLX server (Web UI + OpenAI + Anthropic)
├── serve-cyber-tiel.sh           # Peak 103–118 tok/s Cyber-Tiel-35B-A3B server (Custom Metal MoE v7 + FR-Spec + FastGDN)
├── clients/
│   ├── claude-code-tiel.sh       # Launch Claude Code against Cyber-Tiel-35B-A3B (auto-detects model ID)
│   ├── claude-code.sh            # Launch Claude Code against Inkling-2-Mini-Cyber
│   ├── codex.sh                  # Launch Codex CLI (OpenAI /v1/responses)
│   ├── opencode.sh               # Launch OpenCode (OpenAI /v1)
│   ├── aider.sh                  # Launch Aider (OpenAI /v1)
│   └── client_example.py         # Zero-dependency Python streaming client
├── scripts/
│   ├── oq4e_metal_moe.py         # Custom zero-copy Apple Silicon Metal Whole-MoE Fusion v7 kernel (41/41 blocks)
│   ├── serve_tiel_metal.py       # Non-invasive MTPLX launcher injecting Metal Whole-MoE v7 via sitecustomize
│   ├── metal_hook/sitecustomize.py # Subprocess-safe lazy import hook for mtplx.runtime.load
│   ├── fix_oq4e_mtp_pack.py      # Sidecar MTP extractor (fixes trunk double-shift) + --head4 / --fast-gdn / --strip-vision
│   ├── download_pack.py          # Downloads Cyber LoRA adapter + chosen MTPLX/MLX base pack
│   ├── splice_cyber_mtplx.py     # Cyber LoRA -> MTPLX pack splicer (8-bit/BF16 wo_ud)
│   ├── convert_cyber_bare_speed.py # Local MSE-optimal converter for Speed-Head4 & Cyber-Bare-Speed (preserves 8-bit Cyber wo_ud)
│   ├── splice_cyber_mlx.py       # Cyber LoRA -> LM Studio MLX-4bit splicer
│   └── build_draft_table.py      # BPE frequency draft-vocab table generator (experimental)
├── benchmarks/
│   ├── bench_api.py              # Streaming API throughput and time to first answer content
│   ├── bench_answers.py          # Reasoning on/off with strict short-answer checks
│   ├── bench_coding.py           # File-first reuse, fresh decode and verified rewrite tests
│   ├── bench_claude_code_16k.py  # Realistic 16K–22K multi-turn Claude Code + swap benchmark
│   ├── bench_a3b_metal_kernels.py # M3 Max Qwen3.5-35B-A3B Metal roofline microbenchmark
│   ├── proto_metal_moe.py        # Standalone custom Metal MoE prototype benchmark (242.8 GB/s)
│   ├── bench_metal_kernels.py    # M3 Max Metal mx.gather_qmm MoE roofline microbenchmark (Inkling)
│   ├── compare.py                # Side-by-side Markdown comparison generator
│   ├── run_mtplx_bench.py        # Managed mtplx serve benchmark runner
│   ├── run_server_bench.py       # Managed llama-server benchmark runner
│   ├── sweep_llamabench.py       # llama-bench Metal flag sweep
│   ├── sweep_dspark.py           # llama.cpp DSpark draft-length sweep
│   └── sweep_mtplx_knobs.py      # MTPLX depth (D1–D7, auto) & fast-path sweep
└── results/                      # Saved JSON benchmark telemetry for every run (01–26)
```

---

## Credits & License

- **Original Inkling Cyber Model & Fine-Tune:** **sergiogmn** — [`sergiogmn/Inkling-2-Mini-Cyber-GGUF`](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF) *(all credit for the Inkling Cyber fine-tune and adapter goes to sergiogmn)*
- **Original Cyber-Tiel-Coder Model:** **peculiar-ragdoll** — [`peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-MLX-oQ4e-MTP`](https://huggingface.co/peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-MLX-oQ4e-MTP) (MIT, based on Huihui's 35B-A3B architecture)
- **Upstream Foundation Model (Inkling):** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines Lab, Apache-2.0)
- **Apple Silicon Optimization, Custom Metal Whole-MoE Kernel, Splicing & Benchmarks:** [0xroyce](https://github.com/0xroyce)
- **Apple Silicon MTP Runtime & Base Packs:** [`youssofal/MTPLX`](https://github.com/youssofal/MTPLX), `mlx-lm`, & `Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed`
- **GGUF / LM Studio Baselines:** [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), and `lmstudio-community/Inkling-2-Mini-MLX-4bit`
- **License:** [Apache-2.0](./LICENSE) *(upstream `Cyber-Tiel-Coder-35B-A3B` weights carry MIT)*
