# Ling-3.3-flash (FITQ 2.0 2.5 bpw (`fq2p5`) + Official DSpark, 256K Context + Vision) on 2x NVIDIA DGX Spark

**[Live Telemetry Dossier (`20261226-115909-logic`)](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/20261226-115909-logic/)** | **[10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/)** | **[Hugging Face Weights (`178.01 GiB`)](https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw)** | **[TensorFold CUDA PR #12050](https://github.com/ashhart/TensorFold/pull/12050)** | **[Official Lossless Baseline](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/)**

Run the **550B-parameter (`inclusionAI/Ling-3.3-flash`, hybrid KDA + MLA + BailingCSAIndexer + 512-expert MoE + Qwen3-MoE-ViT vision)** model paired with the official **BF16 DSpark drafter** (`inclusionAI/Ling-3.3-flash-dspark`, 3-layer MLA SWA-2048 + 128E top-4 MoE + rank-256 Markov head, `block_size=5`) across two **NVIDIA DGX Spark (GB10 SM12.1, 2x 128 GB unified)** nodes over **dual-rail 200 GbE ConnectX-7 RoCE RDMA** using **TensorFold native CUDA** ([PR #12050](https://github.com/ashhart/TensorFold/pull/12050), stacked on [PR #11920](https://github.com/ashhart/TensorFold/pull/11920)).

## At a Glance (`20261226-115909-logic` on 2x NVIDIA DGX Spark)

| Metric | Verified Result | Details |
|---|---:|---|
| **Checkpoint & Pinned Weight SHA** | **`178.01 GiB`** | [`BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw`](https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw) @ `82d36bfa6711` (`177.92 GiB` weights, universal FP8 backbone) |
| **Official Drafter** | **BF16 DSpark** | [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) (clean weights `5f452e1905d3`, config `209b980dcb8f`, `block_size=5`) |
| **Engine PR & Commit** | **PR `#12050` (`f4116db4ef`)** | [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold) `pr/ling33-cuda-dspark-quant` (measured run commit `b73f0d4996`) |
| **Cluster Residency / Free RAM** | **`101.33 GiB` / Rank (`10.0` / `13 GiB` free)** | `262,144`-token context (`3.02 GiB` KV per stream), Qwen3-MoE-ViT vision tower, DSpark drafter, TP=2 RoCE RDMA |
| **Speculative Decode** | **`30.6 tok/s` (`2.22x`)** | vs `13.8 tok/s` plain (`35.2` code, `36.8` structured), **`4/4` EXACT** greedy parity, `3.21 tok/rnd`, `56%` accept, `104.9 ms/rnd` |
| **Cold Prefill (`4.1K / 16.4K / 32.8K`)** | **`178.6 / 149.2 / 157.2 tok/s (4.1K / 16.4K / 32.8K)`** | 4,143 tok: 178.6 tok/s (23.19s); 16,430 tok: 149.2 tok/s (110.15s); 32,813 tok: 157.2 tok/s (208.69s) |
| **Logic Gate (Thinking Off / On)** | **`10/10 (100.0%) @ 29.5 tok/s` / `10/10 (100.0%) @ 25.7 tok/s (0 leaks)`** | Zero truncations, zero `<think>` leaks |
| **MMLU-57 / GSM8K-50 (Thinking Off)** | **`50/57 (87.7%) @ 27.6 tok/s` / `48/50 (96.0%) @ 37.1 tok/s`** | Official lossless FP8 + DSpark baseline: `51/57` MMLU, `50/50` GSM8K |
| **Built-in Vision (`Qwen3-MoE-ViT`)** | **`6/6 (100.0%) @ 21.0 tok/s (14.8s)`** | Native multimodal image inputs |
| **Structured / Tools / Agentic** | **`18/18` (`12/12` parity) / `5/5` / PASS** | Hermes multi-turn agentic: PASS (602.4s, 6 replies, 4/4 modules, 0 repeats, T1 182.9 tok/s) |

## Official Lossless vs 2.5 bpw Comparison

| Configuration | Hardware | Context | Spec Decode | Plain Decode | Prefill (4K / 16K / 32K) | Logic (Off / On) | MMLU | GSM8K | Vision | Struct / Tools |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| [Official FP8 + DSpark](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/) | 2x M5 Ultra 512 GB | 1M | 35.1 tok/s (`3.55x`) | 9.9 tok/s | 194 / 192 / 191 tok/s | 10/10 / 10/10 | 51/57 | 50/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + DSpark](https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-2x-dgx-sparks) | 2x DGX Spark 128 GB | 256K | 33.0 tok/s (`2.23x`) | 14.8 tok/s | 550 / 412 / 336 tok/s | 10/10 / 10/10 | 51/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + DSpark](https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-2x-dgx-sparks) | 2x DGX Spark 128 GB | 256K | 30.6 tok/s (`2.22x`) | 13.8 tok/s | 179 / 149 / 157 tok/s | 10/10 / 10/10 | 50/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + DSpark](https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-m5-ultra) | 1x M5 Ultra 512 GB | 1M | 47.0 tok/s (`3.09x`) | 15.2 tok/s | 998 / 1,015 / 975 tok/s | 9/10 / 10/10 | 50/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + DSpark](https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-m5-ultra) | 1x M5 Ultra 512 GB | 1M | 48.6 tok/s (`3.47x`) | 14.0 tok/s | 740 / 743 / 722 tok/s | 10/10 / 10/10 | 50/57 | 49/50 | 6/6 | 18/18 / 5/5 |

## Quantization and Architecture Notes

Routed MoE experts (layers 4..71, 512 experts/layer, 546B routed weights) are quantized from the official lossless FP8 checkpoint (`inclusionAI/Ling-3.3-flash` @ `dc830a57e4d0`) to FITQ 2.0 2.5 bpw (`fq2p5` trellis with signed `fitq_manifest.json`). Dense layers 0..3, KDA/MLA/CSA attention projections, BailingCSAIndexer weights, and shared experts are preserved verbatim in official FP8 E4M3 block-128; embeddings, `lm_head`, and the Qwen3-MoE-ViT vision tower remain lossless BF16. Because Metal natively dequantizes FP8 block-128 backbone tensors to BF16 at load (`TF_LING_BACKBONE=bf16`), this single 178.01 GiB universal checkpoint serves both 2x NVIDIA DGX Spark (CUDA SM12.1) and 1x Apple M5 Ultra 512 GB (Metal 4 NAX).

On 2x NVIDIA DGX Spark (128 GB unified memory per node), `--context 262144` keeps Rank 0 at ~`10.0 GiB` free RAM and Rank 1 at ~`13 GiB` free RAM with zero OOM pressure across all qualification benchmarks.

## Quick Start

### 1. Download Pinned Weights (`178.01 GiB`) and Official DSpark Drafter on Both Nodes

```bash
hf download BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw \
  --revision 82d36bfa6711343debc5cc8e326954f05d8c3560 \
  --local-dir ~/models/Ling-3.3-flash-FITQ2-2.5bpw

# Download official DSpark clean weights and config
hf download inclusionAI/Ling-3.3-flash-dspark \
  --revision 5f452e1905d30e78829b2fb0b3bdd9ad461c80db \
  --local-dir ~/models/Ling-3.3-flash-dspark
hf download inclusionAI/Ling-3.3-flash-dspark config.json \
  --revision 209b980dcb8f \
  --local-dir ~/models/Ling-3.3-flash-dspark
```

### 2. Build TensorFold Native CUDA SM12.1 (`Zig 0.17.0` + CUDA 13) on Rank 0 and Sync to Rank 1

```bash
git clone --branch pr/ling33-cuda-dspark-quant --single-branch \
  https://github.com/cantkow/TensorFold.git ~/TensorFold
cd ~/TensorFold
git checkout f4116db4ef
zig build native -Dnvcc="$(command -v nvcc)" -Dsm=121 -Doptimize=ReleaseFast
mkdir -p ~/bin && cp zig-out/native/bin/tensorfold-native ~/bin/tensorfold-native
scp ~/bin/tensorfold-native 10.0.0.30:~/bin/tensorfold-native
```

### 3. Launch Both Ranks Over 200 GbE RoCE RDMA (`0.0.0.0:8888`)

Set `MASTER_IP`, `WORKER_SSH`, `NCCL_IFACE`, and `ROCE_HCAS` in [serve_2xspark.sh](serve_2xspark.sh) (or override via environment variables) to match your QSFP link, then launch from Rank 0:

```bash
git clone https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-2x-dgx-sparks.git
cd ling-33-flash-fitq2-2p5bpw-2x-dgx-sparks
TENSORFOLD_API_KEY="apikey" ./serve_2xspark.sh up 8888
TENSORFOLD_API_KEY="apikey" ./serve_2xspark.sh status 8888
```

### 4. Query the Server (OpenAI-Compatible API)

```bash
curl -sS http://<rank0-ip>:8888/v1/chat/completions \
  -H "Authorization: Bearer apikey" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Ling-3.3-flash-FITQ2-2.5bpw-fp8bb",
    "messages": [{"role": "user", "content": "Explain how DSpark speculative decoding pairs with hybrid KDA+MLA MoE inference in 3 bullets."}],
    "max_tokens": 512
  }'
```

## Qualification Results (`recipe-harness`)

### 10-question logic gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/) | [Run `20261226-115909-logic` Dossier](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/20261226-115909-logic/)

- **Thinking Off** (`max_tokens=16,384`): **10/10 (100.0%)** | **29.5 tok/s** | 7,015 completion tokens | 237.4s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **25.7 tok/s** | 8,066 completion tokens | 18,360 reasoning chars | 314.1s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 31.5 tok/s, 64.59s, 2,034 tok) | **PASS** (`3`, 21.0 tok/s, 64.58s, 1,354 tok, 4,772c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 26.3 tok/s, 19.32s, 508 tok) | **PASS** (`C`, 26.7 tok/s, 24.88s, 664 tok, 1,291c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 27.1 tok/s, 30.59s, 828 tok) | **PASS** (`Bob`, 26.8 tok/s, 50.14s, 1,342 tok, 3,362c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 30.6 tok/s, 28.44s, 869 tok) | **PASS** (`Delta`, 29.2 tok/s, 24.17s, 706 tok, 737c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 30.8 tok/s, 11.64s, 358 tok) | **PASS** (`25`, 28.1 tok/s, 9.46s, 266 tok, 537c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 30.9 tok/s, 10.79s, 334 tok) | **PASS** (`23`, 29.4 tok/s, 17.58s, 516 tok, 769c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 33.5 tok/s, 13.72s, 459 tok) | **PASS** (`68`, 30.9 tok/s, 23.75s, 733 tok, 1,134c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 28.0 tok/s, 29.20s, 818 tok) | **PASS** (`21`, 22.5 tok/s, 53.05s, 1,194 tok, 3,484c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 26.0 tok/s, 9.47s, 246 tok) | **PASS** (`58`, 28.1 tok/s, 31.27s, 879 tok, 1,274c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 28.5 tok/s, 19.65s, 561 tok) | **PASS** (`100`, 27.1 tok/s, 15.18s, 412 tok, 1,000c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/dedup-invariant/) |

### speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **30.6 tok/s** vs Undrafted **13.8 tok/s** (**2.22x** speedup) | Greedy parity **4/4** exact | Engine **3.21 tok/round**, 56% accepted

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 24.1 | 14.6 | **1.65x** | 0.34s | **EXACT** (`b0b9f88d8fd9`) |
| `code` | 35.2 | 14.6 | **2.41x** | 0.36s | **EXACT** (`edc38ca62bd1`) |
| `structured` | 36.8 | 13.5 | **2.73x** | 0.39s | **EXACT** (`813eb19173d3`) |
| `list` | 26.1 | 12.4 | **2.10x** | 0.52s | **EXACT** (`f6e132c9a9e4`) |

### built-in vision check

- **Built-in Vision Check**: **6/6 (100.0%)** | **21.0 tok/s** | 311 completion tokens | 14.8s total

| # | Case | Dimension | Expected | Result |
|---:|---|---|---|---|
| 1 | `color-shape` | Color and shape recognition | `red circle` | **PASS** (`red circle`, 15.8 tok/s, 1.78s, 28 tok) |
| 2 | `ocr-code` | Verbatim alphanumeric OCR | `CODE-4829` | **PASS** (`CODE-4829`, 13.1 tok/s, 1.29s, 17 tok) |
| 3 | `object-count` | Visual object counting | `5` | **PASS** (`5`, 26.6 tok/s, 2.67s, 71 tok) |
| 4 | `spatial-layout` | Spatial localization (left vs right) | `triangle` | **PASS** (`triangle`, 19.1 tok/s, 2.62s, 50 tok) |
| 5 | `multi-image-compare` | Multi-image OCR + arithmetic | `164` | **PASS** (`164`, 20.7 tok/s, 3.05s, 63 tok) |
| 6 | `chart-bar-max` | Chart / bar height comparison | `B` | **PASS** (`B`, 24.0 tok/s, 3.42s, 82 tok) |

### checks

| Check | Result |
|---|---|
| agentic-hermes | right; 6 replies, 4/4 trail modules read, 0 repeat reads, longest identical run 1, peak prompt 24014 tokens; turn1 13165 tok @ 182.9 tok/s (71.983s), warm cache 0.0% (avg ttft 105.18s), 602.4 s |
| gsm8k | gsm8k (thinking off): 48/50 (96.0%); 0 errors, 1 cut, 37.1 tok/s (330s) |
| mmlu | mmlu (thinking off): 50/57 (87.7%, 57 subj x 1); 0 errors, 2 cut, 27.6 tok/s (642s) |
| prefill | 4143 tokens 178.6 tok/s (23.194 s), 16430 tokens 149.2 tok/s (110.146 s), 32813 tokens 157.2 tok/s (208.685 s) |
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## WebGL2 GPU Demos, Torchlight Depths & 3D Voxel Suites

All five core WebGL2 GPU shaders (`demo-suite`), the self-playing 3D isometric game (`torchlight-depths`), and all three 3D voxel scenes (`voxel`, `voxel-coral`, `voxel-demo94`) were measured in both Thinking Off (`direct`) and Thinking On (`thinking`) modes and published to [`recipes.c21r.com`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/).

| Suite / Scene | Run | First-Shot Pass | Rendered | Notes & Live Link |
|---|---|---:|---:|---|
| `black-hole-lensing` | [`20261226-135712-demo-suite`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/20261226-135712-demo-suite/) | 0/2 | **1/2** | Thinking rendered on repair 2/2 (32.8 tok/s), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/black-hole-lensing.thinking.scene.html) |
| `fractal-golden-cathedral` | `20261226-135712-demo-suite` | 0/2 | **1/2** | Thinking rendered (50.3 tok/s), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/fractal-golden-cathedral.thinking.scene.html) |
| `gpu-curl-particles` | `20261226-135712-demo-suite` | 0/2 | **1/2** | Direct rendered (73.7 tok/s), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/gpu-curl-particles.direct.scene.html) |
| `chrome-glass-kinetics` | `20261226-135712-demo-suite` | 0/2 | **2/2** | Both modes rendered (48.6 tok/s avg), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/chrome-glass-kinetics.thinking.scene.html) |
| `navier-stokes-cymatics` | `20261226-135712-demo-suite` | 0/2 | 0/2 | 34.5 tok/s avg (JS/harness error) |
| `torchlight-depths` | [`20261226-193050-torchlight-depths`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/20261226-193050-torchlight-depths/) | 0/2 | **2/2** | Thinking 60.3 FPS (dist 46.39), Direct 53.2 FPS (dist 21.25), [Play Live](https://recipes.c21r.com/demos/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/torchlight-depths.thinking.scene.html) |
| `terraced-aqueduct-glasshouse` | [`20261226-212417-voxel`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/20261226-212417-voxel/) | 0/2 | **2/2** | Both modes `zfight=0px`, direct `dup=0` (31.3 tok/s avg), [3D Scene](https://recipes.c21r.com/voxel/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/terraced-aqueduct-glasshouse.thinking.scene.html) |
| `sunken-coral-metro` | [`20261226-220126-voxel-coral`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/20261226-220126-voxel-coral/) | 0/2 | **1/2** | Thinking rendered (30.1 tok/s), [3D Scene](https://recipes.c21r.com/voxel/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/sunken-coral-metro.thinking.scene.html) |
| `second-voxelity-94` | [`20261226-235215-voxel-demo94`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/20261226-235215-voxel-demo94/) | 0/2 | 0/2 | 27.6 tok/s avg (GLSL compile error) |

## Related Links

- **Live Target Dossier:** https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/
- **Ling-3.3-flash Family Hub & Live Demos:** https://recipes.c21r.com/models/ling-3-3-flash/ | [WebGL2 Demos](https://recipes.c21r.com/modalities/demos/) | [3D Voxels](https://recipes.c21r.com/modalities/voxel/) | [3D Games](https://recipes.c21r.com/modalities/games/)
- **Universal Weights (Hugging Face):** https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw
- **Single-Node Apple M5 Ultra 512 GB Recipe:** https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-m5-ultra
- **2x DGX Spark EXL3 2.5 bpw (`mul1`) Recipe:** https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-2x-dgx-sparks
- **Official Lossless FP8 Reports:** [Plain](https://recipes.c21r.com/target/ling-33-flash-fp8-2x-m5-ultra-rdma/) | [With DSpark](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/)
