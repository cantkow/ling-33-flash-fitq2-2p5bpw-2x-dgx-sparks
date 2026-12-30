# Ling-3.3-flash (FITQ 2.0 2.5 bpw (`fq2p5`) + Official DSpark, 256K Context + Vision) on 2x and 4x NVIDIA DGX Spark

**[2x Spark Dense4 Live Dossier (`20261230-152246-logic`)](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/20261230-152246-logic/)** | **[4x Spark Live Dossier (`20261228-023354-logic`)](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/20261228-023354-logic/)** | **[2x Spark FP8-Backbone Dossier (`20261228-030120-logic`)](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/20261228-030120-logic/)** | **[HF Dense4 Weights (`171.82 GiB`)](https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw)** | **[HF FP8-Backbone Weights (`178.01 GiB`)](https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw)** | **[Official Lossless Baseline](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/)**

Run the **550B-parameter (`inclusionAI/Ling-3.3-flash`, hybrid KDA + MLA + BailingCSAIndexer + 512-expert MoE + Qwen3-MoE-ViT vision)** model paired with the official **BF16 DSpark drafter** (`inclusionAI/Ling-3.3-flash-dspark`, 3-layer MLA SWA-2048 + 128E top-4 MoE + rank-256 Markov head, `block_size=5`) across **2x or 4x NVIDIA DGX Spark (GB10 SM12.1, 128 GB unified per node)** over **dual-rail 200 GbE ConnectX-7 RoCE RDMA** using **TensorFold native CUDA** ([`feat/ling33-cuda-4xspark-perf`](https://github.com/cantkow/TensorFold/tree/feat/ling33-cuda-4xspark-perf) @ `a461b5467a`, built on [PR #12050](https://github.com/ashhart/TensorFold/pull/12050)).

## At a Glance (Engine Commit `a461b5467a`)

| Metric | 4x DGX Spark (`TP=4/EP=4`, `16 GiB` Cache) | 2x DGX Spark (`TP=2/EP=2`, `0 GiB` Cache) |
|---|---|---|
| **Live Dossier** | [`20261228-023354-logic`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/20261228-023354-logic/) | [`20261228-030120-logic`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/20261228-030120-logic/) |
| **Checkpoint & Pinned SHA** | [`BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw`](https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw) @ `82d36bfa6711` (`178.01 GiB`) | Same universal checkpoint (`178.01 GiB`) |
| **Official Drafter** | [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) (`5f452e1905d3`, config `209b980dcb8f`, `block_size=5`) | Same official BF16 DSpark drafter |
| **Cluster Residency / Free RAM** | **`54.85 GiB` / Rank (`51` to `55 GiB` free)**, `167.8s` load, `16 GiB` prompt cache | **`101.36 GiB` / Rank (`10` to `11 GiB` free)**, `304.3s` load, `0 GiB` prompt cache |
| **Speculative Decode (DSpark)** | **`50.4 tok/s` (`2.28x`)** vs `22.1` plain (`59.2` struct, `54.8` code, `65.3 ms/rnd`), **`4/4` EXACT** | **`35.8 tok/s` (`2.27x`)** vs `15.8` plain (`42.3` struct, `37.7` code, `94.1 ms/rnd`; up from `30.6` / `13.8`), **`4/4` EXACT** |
| **Cold Prefill (`4.1K / 16.4K / 32.8K`)** | **`786.5 / 778.6 / 761.9 tok/s`** (`5.26s / 21.11s / 43.07s`) | **`599.1 / 480.9 / 386.1 tok/s`** (`6.91s / 34.17s / 84.98s`; **2.46x to 3.35x** vs baseline `178.6 / 149.2 / 157.2`) |
| **Hermes Multi-Turn Agentic** | **PASS (`34.3s`)**, `88.3%` warm cache, `3.07s` avg TTFT, T1 `818.3 tok/s` | **PASS (`259.8s`)**, `0.0%` cache, `46.21s` avg TTFT, T1 `501.4 tok/s` (**2.32x** faster vs baseline `602.4s`) |
| **Logic Gate (Thinking Off / On)** | **`10/10` (`45.3 tok/s`) / `10/10` (`43.1 tok/s`, `0` leaks)** | **`10/10` (`31.6 tok/s`) / `10/10` (`24.7 tok/s`, `0` leaks)** |
| **MMLU-57 / GSM8K-50 (Thinking Off)** | **`51/57 (89.5%)` @ `39.2` / `49/50 (98.0%)` @ `49.8 tok/s`** | **`50/57 (87.7%)` @ `28.0` / `50/50 (100.0%)` @ `33.5 tok/s`** |
| **Built-in Vision (`Qwen3-MoE-ViT`)** | **`6/6 (100.0%)` @ `41.5 tok/s` (`8.8s`)** | **`6/6 (100.0%)` @ `19.7 tok/s` (`23.1s`)** |
| **Structured / Tools** | **`18/18` (`12/12` parity) / `5/5`** | **`18/18` (`12/12` parity) / `5/5`** |

Notes on `a461b5467a`: Tensor Core FITQ2 MMA prefill (`fitq2_mma`), Tensor Core CSA MMA, fused KDA/MLP projections, and graphed DSpark RoCE raise 2x DGX Spark FITQ2 cold prefill by **2.46x to 3.35x** (`178.6 / 149.2 / 157.2` to `599.1 / 480.9 / 386.1 tok/s`) and decode by **+17.0%** (`30.6` to `35.8 tok/s` drafted, `13.8` to `15.8 tok/s` plain). Scaling to 4x DGX Spark (`TP=4/EP=4`, `16 GiB` prompt cache) reaches **`50.4 tok/s`** speculative decode (`59.2` structured, `54.8` code), **`786.5 / 778.6 / 761.9 tok/s`** prefill, **`34.3s`** Hermes agentic, **`10/10`** logic off+on, **`51/57`** MMLU, and **`49/50`** GSM8K.

## Official Lossless vs 2.5 bpw Comparison

| Configuration | Hardware | Context | Spec Decode | Plain Decode | Prefill (4K / 16K / 32K) | Agentic | Logic (Off / On) | MMLU | GSM8K | Vision | Struct / Tools |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| [Official FP8 + DSpark](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/) | 2x M5 Ultra 512 GB | 1M | 35.1 tok/s (`3.55x`) | 9.9 tok/s | 194 / 192 / 191 tok/s | 139.9s | 10/10 / 10/10 | 51/57 | 50/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + DSpark (4x)](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/) | 4x DGX Spark 128 GB | 256K | **50.4 tok/s (`2.28x`)** | **22.1 tok/s** | 787 / 779 / 762 tok/s | **34.3s** | 10/10 / 10/10 | 51/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + DSpark (4x)](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/) | 4x DGX Spark 128 GB | 256K | 46.4 tok/s (`2.39x`) | 19.4 tok/s | 732 / **852 / 856 tok/s** | 36.4s | 9/10 / 10/10 | 49/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + DSpark (2x)](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/) | 2x DGX Spark 128 GB | 256K | 35.8 tok/s (`2.27x`) | 15.8 tok/s | 599 / 481 / 386 tok/s | 259.8s | 10/10 / 10/10 | 50/57 | **50/50** | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + 4 bpw Dense + DSpark (2x)](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/20261230-160927-logic/) | 2x DGX Spark 128 GB | 256K | **37.6 tok/s (`1.99x`)** | **18.9 tok/s** | 535 / 454 / 420 tok/s | 283.5s | 10/10 / 10/10 | 51/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + 4 bpw Dense + DSpark (2x)](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/20261230-152246-logic/) | 2x DGX Spark 128 GB | 256K | 31.5 tok/s (`1.71x`) | 18.4 tok/s | 523 / 483 / 457 tok/s | 321.2s | 9/10 / 10/10 | 51/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + DSpark (2x)](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/) | 2x DGX Spark 128 GB | 256K | 29.8 tok/s (`2.10x`) | 14.2 tok/s | 545 / 470 / 446 tok/s | 276.6s | 10/10 / 10/10 | **52/57** | 48/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + 4 bpw Dense + DSpark](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-m5-ultra-512/20261230-133516-logic/) | 1x M5 Ultra 512 GB | 1M | **53.2 tok/s (`2.30x`)** | **23.1 tok/s** | **1,020 / 1,054 / 1,019 tok/s** | **29.9s** | 10/10 / 10/10 | 50/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + 4 bpw Dense + DSpark](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-m5-ultra-512/20261230-135047-logic/) | 1x M5 Ultra 512 GB | 1M | 45.1 tok/s (`2.22x`) | 20.3 tok/s | 671 / 681 / 667 tok/s | 41.4s | 10/10 / 10/10 | 50/57 | **50/50** | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + DSpark](https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-m5-ultra) | 1x M5 Ultra 512 GB | 1M | 47.0 tok/s (`3.09x`) | 15.2 tok/s | 998 / 1,015 / 975 tok/s | 31.7s | 9/10 / 10/10 | 50/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + DSpark](https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-m5-ultra) | 1x M5 Ultra 512 GB | 1M | 48.6 tok/s (`3.47x`) | 14.0 tok/s | 740 / 743 / 722 tok/s | 37.3s | 10/10 / 10/10 | 50/57 | 49/50 | 6/6 | 18/18 / 5/5 |

## Dense 4.0 bpw Backbone Variant on 2x DGX Spark (`20261230-152246-logic`)

Quantizing `579` dense/attention/shared projections to FITQ 2.0 4.0 bpw (`fq4`, `rot_in=128, rot_out=128`) plus `42` `plain8` projections (`kv_a`, `b_proj`) drops 2x DGX Spark residency from `101.36` to **`97.87 GiB` per rank** (`294.9s` load) and lifts 2x Spark plain decode from `15.8` to **`18.4 tok/s` (+16.5%)** and 32K cold prefill from `386.1` to **`456.5 tok/s` (+18.2%, `523.3 / 483.3 / 456.5 tok/s`)**, with **`31.5 tok/s`** speculative decode (`1.71x`, `36.7` struct, `34.5` code, `29.6` list, `25.2` prose, `4/4` EXACT, `3.28 tok/rnd`, `57%` accept, `104.2 ms/rnd`), `9/10` logic off (`30.9 tok/s`, missed `adversarial-pigeonhole`) / **`10/10` on (`26.5 tok/s`, `0` leaks)**, **`51/57` MMLU (`23.3 tok/s`)**, `48/50` GSM8K (`26.1 tok/s`), `321.2s` Hermes agentic (`274.9 tok/s` T1), **`6/6` vision (`27.3 tok/s`)**, `18/18` structured (`12/12` parity), and `5/5` tools.

- **Live Dossier & Logic Gate:** [`20261230-152246-logic`](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/20261230-152246-logic/) | [10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/)
- **Pinned Weights:** [`BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw`](https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw) @ `de9b009509b873cd9b6adf829a2f2c4d599c4897` (`171.82 GiB`)
- **Engine Branch:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/ling33-dense4-cuda) `feat/ling33-dense4-cuda` (`f829d19029`, 128-aligned FITQ2 dense TP slicing, coalesced `fq4` decoder, 6-row verify tile, Tensor Core BF16 MMA prefill)

```bash
hf download BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw \
  --revision de9b009509b873cd9b6adf829a2f2c4d599c4897 \
  --local-dir ~/models/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw

git clone --branch feat/ling33-dense4-cuda --single-branch \
  https://github.com/cantkow/TensorFold.git ~/TensorFold
cd ~/TensorFold && git checkout f829d19029
zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=ReleaseFast

MODEL="$HOME/models/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw" \
NAME="Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw" \
TENSORFOLD_API_KEY="apikey" ./serve_2xspark.sh up 8888
```

## Quantization and Architecture Notes

Routed MoE experts (layers 4..71, 512 experts/layer, 546B routed weights) are quantized from the official lossless FP8 checkpoint (`inclusionAI/Ling-3.3-flash` @ `dc830a57e4d0`) to FITQ 2.0 2.5 bpw (`fq2p5` trellis with signed `fitq_manifest.json`). Dense layers 0..3, KDA/MLA/CSA attention projections, BailingCSAIndexer weights, and shared experts are preserved verbatim in official FP8 E4M3 block-128; embeddings, `lm_head`, and the Qwen3-MoE-ViT vision tower remain lossless BF16. Because Metal natively dequantizes FP8 block-128 backbone tensors to BF16 at load (`TF_LING_BACKBONE=bf16`), this single 178.01 GiB universal checkpoint serves 2x DGX Spark, 4x DGX Spark, and 1x Apple M5 Ultra 512 GB.

- **2x DGX Spark (`TP=2/EP=2`):** `--context 262144 --prompt-cache-gib 0` keeps each node at ~`101.36 GiB` residency and `10` to `11 GiB` free RAM while using Expert Parallelism (`EP=2`, 256 uncut experts per rank).
- **4x DGX Spark (`TP=4/EP=4`):** `--context 262144 --prompt-cache-gib 16` drops residency to `54.85 GiB` per node with `51` to `55 GiB` free RAM per node, enabling a 16 GiB prompt cache (`88.3%` warm cache hit rate on Hermes multi-turn agentic) and `50.4 tok/s` speculative decode.

## Quick Start

### 1. Download Pinned Weights (`178.01 GiB`) and Official DSpark Drafter (All Nodes or Shared NFS)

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

### 2. Build TensorFold Native CUDA SM12.1 (`Zig 0.17.0` + CUDA 13) on Rank 0 and Sync to Workers

```bash
git clone --branch feat/ling33-cuda-4xspark-perf --single-branch \
  https://github.com/cantkow/TensorFold.git ~/TensorFold
cd ~/TensorFold
git checkout a461b5467a
zig build native -Dnvcc="$(command -v nvcc)" -Dsm=121 -Doptimize=ReleaseFast
mkdir -p ~/bin && cp zig-out/native/bin/tensorfold-native ~/bin/tensorfold-native
# Sync to worker nodes (10.0.0.30 for 2x; add 10.0.0.40 10.0.0.50 for 4x)
for h in 10.0.0.30 10.0.0.40 10.0.0.50; do
  scp ~/bin/tensorfold-native "$h":~/bin/tensorfold-native
done
```

### 3. Launch Over 200 GbE RoCE RDMA (`0.0.0.0:8888`)

Set `MASTER_IP`, `WORKER_SSH` (or `WORKERS_SSH`), `NCCL_IFACE`, and `ROCE_HCAS` to match your QSFP fabric, then launch from Rank 0:

```bash
git clone https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-2x-dgx-sparks.git
cd ling-33-flash-fitq2-2p5bpw-2x-dgx-sparks

# 4x DGX Spark (TP=4/EP=4, 16 GiB prompt cache):
TENSORFOLD_API_KEY="apikey" ./serve_4xspark.sh up 8888
TENSORFOLD_API_KEY="apikey" ./serve_4xspark.sh status 8888

# Or 2x DGX Spark (TP=2/EP=2, 0 GiB prompt cache):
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

## Qualification Results: 4x DGX Spark (`20261228-023354-logic`)

Live interactive results: [10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/) | [Run `20261228-023354-logic` Dossier](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/20261228-023354-logic/)

### 10-question logic gate (4x Spark, Thinking Off vs Thinking On)

- **Thinking Off** (`max_tokens=16,384`): **10/10 (100.0%)** | **45.3 tok/s** | 7,478 completion tokens | 165.0s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **43.1 tok/s** | 9,321 completion tokens | 23,912 reasoning chars | 216.1s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 47.4 tok/s, 47.76s, 2,266 tok) | **PASS** (`3`, 38.4 tok/s, 40.65s, 1,561 tok, 5,587c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 46.3 tok/s, 9.12s, 422 tok) | **PASS** (`C`, 48.4 tok/s, 13.04s, 631 tok, 1,315c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 34.1 tok/s, 27.36s, 933 tok) | **PASS** (`Bob`, 53.5 tok/s, 27.20s, 1,455 tok, 2,960c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 33.2 tok/s, 23.75s, 789 tok) | **PASS** (`Delta`, 47.9 tok/s, 11.43s, 548 tok, 1,456c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 61.3 tok/s, 5.84s, 358 tok) | **PASS** (`25`, 51.4 tok/s, 6.32s, 325 tok, 537c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 56.8 tok/s, 5.93s, 337 tok) | **PASS** (`23`, 48.5 tok/s, 13.51s, 655 tok, 1,281c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 59.2 tok/s, 6.49s, 384 tok) | **PASS** (`68`, 52.8 tok/s, 14.20s, 749 tok, 1,280c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 51.1 tok/s, 29.79s, 1,523 tok) | **PASS** (`21`, 38.2 tok/s, 54.62s, 2,086 tok, 6,923c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 52.0 tok/s, 4.48s, 233 tok) | **PASS** (`58`, 45.3 tok/s, 19.24s, 871 tok, 1,255c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 52.1 tok/s, 4.47s, 233 tok) | **PASS** (`100`, 27.8 tok/s, 15.85s, 440 tok, 1,318c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/dedup-invariant/) |

### speculative decoding and checks (4x Spark)

- **Speculative Decoding**: Drafted **50.4 tok/s** vs Undrafted **22.1 tok/s** (**2.28x** speedup) | Greedy parity **4/4** exact | Engine **3.29 tok/round**, 58% accepted, **65.3 ms/round**

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 40.1 | 22.2 | **1.81x** | 0.21s | **EXACT** (`8b51909761b5`) |
| `code` | 54.8 | 22.1 | **2.48x** | 0.26s | **EXACT** (`d5cff3107f77`) |
| `structured` | 59.2 | 22.2 | **2.67x** | 5.09s | **EXACT** (`813eb19173d3`) |
| `list` | 47.6 | 22.0 | **2.16x** | 0.27s | **EXACT** (`eef97a6fa45e`) |

| Check | Result |
|---|---|
| agentic-hermes | right; 6 replies, 4/4 trail modules read, 0 repeat reads, longest identical run 1, peak prompt 23962 tokens; turn1 13113 tok @ 818.3 tok/s (16.025s), warm cache 88.3% (avg ttft 3.07s), 34.3 s |
| gsm8k | gsm8k (thinking off): 49/50 (98.0%); 0 errors, 0 cut, 49.8 tok/s (225s) |
| mmlu | mmlu (thinking off): 51/57 (89.5%, 57 subj x 1); 0 errors, 3 cut, 39.2 tok/s (438s) |
| prefill | 4140 tokens 786.5 tok/s (5.264 s), 16432 tokens 778.6 tok/s (21.105 s), 32812 tokens 761.9 tok/s (43.068 s) |
| vision | 6/6 (100.0%), 41.5 tok/s, 367 completion tokens, 8.8s total |
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## Qualification Results: 2x DGX Spark (`20261228-030120-logic`)

Live interactive results: [10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/) | [Run `20261228-030120-logic` Dossier](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/20261228-030120-logic/)

### 10-question logic gate (2x Spark, Thinking Off vs Thinking On)

- **Thinking Off** (`max_tokens=16,384`): **10/10 (100.0%)** | **31.6 tok/s** | 10,167 completion tokens | 322.2s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **24.7 tok/s** | 8,604 completion tokens | 22,859 reasoning chars | 347.7s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 33.8 tok/s, 39.68s, 1,343 tok) | **PASS** (`3`, 22.3 tok/s, 103.94s, 2,317 tok, 8,903c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 31.1 tok/s, 18.91s, 589 tok) | **PASS** (`C`, 27.7 tok/s, 24.26s, 672 tok, 1,285c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 32.4 tok/s, 30.22s, 978 tok) | **PASS** (`Bob`, 26.2 tok/s, 20.00s, 523 tok, 1,540c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 32.8 tok/s, 28.67s, 939 tok) | **PASS** (`Delta`, 29.7 tok/s, 19.78s, 588 tok, 1,400c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 29.6 tok/s, 11.91s, 353 tok) | **PASS** (`25`, 32.4 tok/s, 9.03s, 293 tok, 363c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 32.8 tok/s, 9.94s, 326 tok) | **PASS** (`23`, 33.5 tok/s, 16.65s, 558 tok, 845c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 33.4 tok/s, 10.98s, 367 tok) | **PASS** (`68`, 21.5 tok/s, 31.46s, 675 tok, 1,080c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 34.7 tok/s, 129.23s, 4,487 tok) | **PASS** (`21`, 20.3 tok/s, 81.16s, 1,649 tok, 5,392c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 10.0 tok/s, 23.18s, 231 tok) | **PASS** (`58`, 32.5 tok/s, 30.01s, 976 tok, 1,243c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 28.4 tok/s, 19.50s, 554 tok) | **PASS** (`100`, 31.0 tok/s, 11.38s, 353 tok, 808c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/dedup-invariant/) |

### speculative decoding and checks (2x Spark)

- **Speculative Decoding**: Drafted **35.8 tok/s** vs Undrafted **15.8 tok/s** (**2.27x** speedup) | Greedy parity **4/4** exact | Engine **3.37 tok/round**, 58% accepted, **94.1 ms/round**

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 27.7 | 15.5 | **1.79x** | 0.25s | **EXACT** (`c5d8b00fa77a`) |
| `code` | 37.7 | 16.0 | **2.36x** | 0.32s | **EXACT** (`edc38ca62bd1`) |
| `structured` | 42.3 | 15.7 | **2.69x** | 0.28s | **EXACT** (`813eb19173d3`) |
| `list` | 35.6 | 15.8 | **2.25x** | 1.32s | **EXACT** (`3074ac65829b`) |

| Check | Result |
|---|---|
| agentic-hermes | right; 6 replies, 4/4 trail modules read, 0 repeat reads, longest identical run 1, peak prompt 23938 tokens; turn1 13089 tok @ 501.4 tok/s (26.103s), warm cache 0.0% (avg ttft 46.21s), 259.8 s |
| gsm8k | gsm8k (thinking off): 50/50 (100.0%); 0 errors, 0 cut, 33.5 tok/s (356s) |
| mmlu | mmlu (thinking off): 50/57 (87.7%, 57 subj x 1); 0 errors, 2 cut, 28.0 tok/s (555s) |
| prefill | 4140 tokens 599.1 tok/s (6.91 s), 16431 tokens 480.9 tok/s (34.167 s), 32812 tokens 386.1 tok/s (84.98 s) |
| vision | 6/6 (100.0%), 19.7 tok/s, 455 completion tokens, 23.1s total |
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## WebGL2 GPU Demos, Torchlight Depths & 3D Voxel Suites (2x Spark)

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

- **Live 2x Spark Dense4 Target Dossier:** https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/
- **Live 4x Spark Target Dossier:** https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/
- **Live 2x Spark Target Dossier (FP8 Backbone):** https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/
- **Ling-3.3-flash Family Hub & Live Demos:** https://recipes.c21r.com/models/ling-3-3-flash/ | [WebGL2 Demos](https://recipes.c21r.com/modalities/demos/) | [3D Voxels](https://recipes.c21r.com/modalities/voxel/) | [3D Games](https://recipes.c21r.com/modalities/games/)
- **Dense4 Weights (Hugging Face):** https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw-dense4bpw
- **Universal FP8-Backbone Weights (Hugging Face):** https://huggingface.co/BobClawblaw/Ling-3.3-flash-FITQ2-2.5bpw
- **Single-Node Apple M5 Ultra 512 GB Recipe:** https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-m5-ultra
- **2x/4x DGX Spark EXL3 2.5 bpw (`mul1`) Recipe:** https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-2x-dgx-sparks
- **Official Lossless FP8 Reports:** [Plain](https://recipes.c21r.com/target/ling-33-flash-fp8-2x-m5-ultra-rdma/) | [With DSpark](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/)
