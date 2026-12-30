# attn11 benchmarks

Hot-path timings for the default model (V=25, C=32, F=128, T=16, nh=4, NL=3;
39 488 params), x86_64 Linux. Reproduce with `cyrius build tests/attn11.bcyr
build/bench && ./build/bench`.

## Method

`tests/attn11.bcyr` times each op with `now_ns()` (a `clock_gettime`
CLOCK_MONOTONIC_RAW syscall) deltas around N-iteration loops (N = 200–2000), so
the ~120 ns/call clock overhead amortizes to nothing. Numbers are stable to
within a few percent across runs.

## Where the time goes (baseline)

A forward pass is **matmul-dominated**: the MLP's two linears are ~49%,
attention's Q/K/V/O projections ~29%, the tied LM head ~1.5% — together ~80% is
`linear_fwd`. GELU's `f64_tanh` is the largest non-matmul cost (~16%); LayerNorm
and softmax are negligible. Backward is ~1.9× forward and even more
matmul-bound (`linear_bwd` computes both `dx` and `dW`). Per scalar FMA the
software-float floor is ~3.6 ns (an `f64_mul` + `f64_add` builtin pair).

## SIMD vectorization (0.4.0)

The matmul inner loops were vectorized 4-wide over the contiguous output
dimension using the packed builtin `f64v_fmadd` (memory accumulators; a scalar
tail handles dimensions not a multiple of 4). On this toolchain `f64v_fmadd`
lowers to `mulpd`+`addpd` — it rounds identically to scalar `f64_mul`+`f64_add`
(verified 100 000/100 000 random cases, pinned by `test_simd_contract`).

Numerics, precisely:

- **AXPY paths** — forward `y`, `dW`, and the attention AV/`dQ`/`dK`/`dV`
  accumulations preserve the exact scalar reduction order, so they are
  **bit-identical** to the scalar build (`linear_fwd` matches a scalar reference
  with 0 bit-differences across 5 shapes, including non-multiple-of-4 tails).
- **DOT paths** — `dx` and the attention scores/`dP` use 4-lane partial sums +
  a tree reduction, so their summation *order* differs from a sequential scalar
  dot; results match only within floating-point rounding (~1e-16, far inside the
  grad-check tolerance).

Either way, **gradients are unchanged** (the grad-check suite passes for head
dims 6/8/10 and the production sizes) and training converges identically. GELU
(`f64_tanh`) and Adam are not vectorized (no packed transcendental; Adam is <1%
of a step).

| op | 0.3.0 scalar (ns) | 0.4.0 SIMD-4 (ns) | speedup |
|----|-------------------|-------------------|---------|
| `linear_fwd` T×C×F   | 242 719   | 62 517    | **3.88×** |
| `model_forward`      | 2 829 841 | 1 355 030 | 2.09× |
| `model_backward`     | 5 387 111 | 2 230 614 | 2.42× |
| fwd+bwd step         | 8 251 254 | 3 639 374 | 2.27× |
| `adam_step` (per opt step) | 773 842 | 776 688 | — (not vectorized) |
| **tokens/sec** (b=16) | **1 939** | **4 396** | **2.27×** |

A default 2000-step run drops from ~262 s of model compute to ~115 s.

## KV-cached generation + GQA (0.7.0)

Generation was the remaining O(T·rows) path: the 0.6.0 sampler recomputed the
full window for every token. 0.7.0 adds per-layer K/V caches and a single-row
cached forward (bit-identical to the uncached reference — see
`docs/architecture/003`); a full window context-shifts (drop oldest T/2,
re-prime) instead of sliding per token (ADR 0005). Greedy decode, 500 tokens,
default config:

| path | ns/token | tokens/sec |
|------|----------|------------|
| uncached (window forward per token) | 1 050 579 | 951 |
| **KV-cached** (row per token + amortized re-prime) | **170 392** | **5 868 (6.16×)** |

GQA (`n_kv_heads`) makes the cache size a knob — and trims the K/V projection
compute (default config; MQA = `nkv 1`):

| nkv | KV cache bytes | fwd+bwd step (ns) | gen cached (ns/tok) |
|-----|----------------|-------------------|---------------------|
| 4 (MHA, default) | 24 576 | 3 680 703 | 170 392 |
| 2 (GQA)          | 12 288 | —         | —       |
| 1 (MQA)          |  6 144 | 3 456 801 | 164 282 |

At ctx 16 the cached path is re-prime-bound (a window recompute every 8
tokens), so the speedup grows with context length — measured next.

## The `--preset` config + BPE training cost (0.7.1)

The M7 `--preset` (ctx 64 / d_model 64 / 8 heads / 4 layers; 205 760 params
at the embedded corpus) confirms the prediction above: at T=64 the
context-shift re-prime amortizes over 32 tokens instead of 8, and the
uncached reference simultaneously gets more expensive, so the cached
advantage widens from 6.2× to **23×** (greedy, 200 tokens, x86_64, pin
6.1.34):

| config | path | ns/token | tokens/sec |
|--------|------|----------|------------|
| default (ctx 16) | uncached | 1 068 001 | 936 |
| default (ctx 16) | KV-cached | 174 689 | 5 724 (**6.1×**) |
| preset (ctx 64) | uncached | 15 564 530 | 64 |
| preset (ctx 64) | KV-cached | **672 747** | **1 486 (23.1×)** |

Preset training: fwd+bwd step 65.0 ms → ~984 tok/s (b=16) — ~17.6× the
default config's step cost for 5.2× the params and 4× the context (the
attention T²-terms and the wider matmuls compound).

BPE merge training (`--bpe K`, 0.7.1) is a one-shot pre-training cost:
**~110 ms** for a 256 KB corpus at K=128 (`bpe_learn 256KB K=128` in the
bench) — negligible against minutes of training. Default-config training
numbers are unchanged from 0.6.0 within noise (fwd+bwd ~3.7 ms, ~4 350
tok/s b=16).

History is tracked in [`bench-history.csv`](../bench-history.csv).

## MLA latent KV-cache decode (1.2.1, M12.2)

MLA (`--attn-kind mla`, ADR 0007) stores ONE low-rank latent `c` (`d_c` per
token per layer) as the persistent decode cache instead of full per-head K/V,
up-projecting to K/V on read — bit-identical to the uncached reference
(`test_kv_mla`, both arches). The compression is the headline; at the default
config (NL=3, T=16, C=32, hd=8), d_c = 16 (= C/2):

| cache kind            | total bytes | vs MHA |
|-----------------------|-------------|--------|
| MHA full K/V (nkv=4)  | 24 576      | 1.0×   |
| GQA (nkv=2)           | 12 288      | 2.0×   |
| MQA full K/V (nkv=1)  | 6 144       | 4.0×   |
| **MLA latent** (d_c=16) | **6 144** | **4.0×** |

MLA reaches MQA's footprint (4× under MHA) but keeps **full heads** — d_c is the
single knob (d_c = 8 → 3 072, 8× under MHA). Greedy decode, default config:

| path | ns/token | tokens/sec |
|------|----------|------------|
| uncached MLA (window forward per token) | ~951 700 | ~1 050 |
| **latent-cache** (row per token + amortized re-prime) | **~206 100** | **~4 852 (~4.6×)** |

The ~4.6× is from not recomputing the window per token; it is **not** at
MHA-cached parity because the reference re-up-projects the cached latents to K/V
each step. Absorbing `W_UK` into `W_Q` (attend latents directly) is the compute
optimization (and a further memory win) — future work, since it reorders the
accumulation and needs its own bit-identity story. Full trail:
[experiments.md X006](development/experiments.md).

## Coupled RoPE overhead (1.2.2, M12 increment 4)

`--pos-kind rope` rotates Q/K by absolute position inside every attention. The
rotation is parameter-free but adds, per dimension-pair, a Maclaurin `cos`/`sin`
of the base angle plus a binary-exponentiation to the position (the portable
trig path — `f64_sin`/`f64_cos` are x86-only; see
[architecture/005](architecture/005-rope-portable-trig.md)). Default config,
vs the learned-abs baseline:

| path                     | learned-abs | rope     | overhead |
|--------------------------|-------------|----------|----------|
| fwd+bwd step             | ~3.53 ms    | ~3.61 ms | **+2.3%** |
| gen cached (ns/token)    | ~163 000    | ~179 000 | **+10%**  |

The training step barely moves (~2%; attention's rotation is small against the
matmuls); cached decode pays ~10%/token. The cached-vs-uncached bit-identity
contract is unaffected (`test_kv_rope`). Full trail:
[experiments.md X007](development/experiments.md).

## Decoupled RoPE — the cache footprint (1.2.3, M12 increment 5)

`--pos-kind rope-decoupled` (MLA) caches the latent `c` (`d_c`) **and** the shared
rope key `K^R` (`d_rope`) per token. Default config, `d_c = 16`, `d_rope = 4`
(`./build/bench`):

| cache kind                         | total bytes | vs MHA |
|------------------------------------|-------------|--------|
| MHA full K/V (nkv=4)               | 24 576      | 1.0×   |
| MLA latent (learned / coupled)     | 6 144       | 4.0×   |
| **MLA + decoupled** (latent + K^R) | **7 680**   | **3.2×** |

The rope channel adds `NL·T·d_rope·8` = 1 536 B on top of the latent — the price
of carrying **relative** position faithfully (vs learned-absolute MLA) while
keeping the cache far under full K/V. Cached decode benches ~229 µs/token at the
default config (the extra rope projections + the two-term score). Full trail:
[experiments.md X008](development/experiments.md).

## SIMD tied LM head (0.8.0 → 0.8.1, M9 lever 1)

`head_fwd_row` (the weight-tied output projection, `logits(V) = f_row(C) @
tokemb^T`) was a scalar dot product while the linear layers had been 4-wide
since 0.4.0. It is `O(V·C)` per row and runs in **every** training forward and
**every** generated token, so its cost grows with the vocabulary — negligible
at the V=25 default, but ~17% of the forward at a BPE-scale V=768. Vectorized
with the same `f64v_fmadd` 4-lane accumulator + scalar tail as the matmul
(shared by the training and cached-generation paths, so the bit-identity gate
holds):

| `head_fwd` (V=768, C=64, T=64) | ns/op | speedup |
|--------------------------------|-------|---------|
| scalar (0.8.0)                 | ~9 700 000 | — |
| 4-wide SIMD (0.8.1)            | **~3 590 000** | **2.7×** |

Default-config training is unchanged within noise (the V=25 head is tiny);
the win lands on BPE/large-vocab and generation throughput. Grad checks, the
KV bit-identity gate, and resume-determinism stay green on x86_64 and aarch64;
a new `head SIMD == scalar dot (C=6 tail)` test exercises the `C % 4 ≠ 0` tail
that no other config hits (mutation-verified to catch a dropped tail).

## M9 perf levers — outcome (concluded at 0.8.1)

One lever per release, each measured before shipping (full trail in
[experiments.md X004](development/experiments.md)):

- ~~Vectorize the tied LM head~~ ✅ **0.8.1** (2.7× at V=768; above) — the one
  win.
- ❌ Packed `tanh` for GELU — **rejected**: the exact one-exp form is only
  ~15% faster per call (noisy) and GELU is ~8% of a step, so ~1–2% — below
  step-bench noise (`f64_exp` is cheap on this toolchain).
- ❌ Matmul cache-blocking / register-tiling — **rejected**: an m-blocked
  `linear_fwd` is bit-identical but ~15% *slower* at the preset shape; attn11's
  weight matrices are cache-resident, so blocking only adds accumulator traffic.
- ❌ Batched prefill — **rejected**: a batched window forward vs `keep`
  single-row re-prime benched ~1% (within noise); the re-prime is irreducible
  work, not call overhead.

The residual matmul gap to SIMD peak (~10–15%) is structural — the
memory-accumulator pattern forced by the never-reassign-a-SIMD-var rule
([architecture/001](architecture/001-tensors-and-floats.md)) and the 2-wide
`f64v_fmadd` lowering — and would need toolchain support (true AVX/FMA
builtins), not a v0.8.x code change.

## The FFN-density axis: Mixture of Experts (1.3.0, M13)

`--experts N --expert-topk K` swaps the dense GELU MLP for N experts + a `C→N`
router gate; `--experts 1` is the byte-identical dense baseline. Default config,
8 experts top-2 (`fwd+bwd step moe8` / `moe8 params` in the bench):

| config | fwd+bwd step (ns) | params | gen cached (ns/tok) |
|--------|-------------------|--------|---------------------|
| dense (1 expert) | ~3 600 000 | 39 488 | ~163 000 |
| **MoE 8 / top-2** | **~6 970 000** | **215 648** | ~275 000 |

Per-token compute scales with `topk` (top-2 = two active expert MLPs + the router
gate, ~1.95× the dense step), while the **parameter count scales with N** (8
experts = 5.5× the dense params) — that's the lever: capacity at near-constant
active compute. The density sweep (total vs per-token-active params, routing
entropy) is [X009](development/experiments.md).

## The sequence-mixer family: linear, SSM, and the per-layer hybrid (1.4.0–1.4.4)

`--attn-kind {mha, mla, lin, ssm}` is four mixers behind one switch; `--attn-every
K` interleaves them per layer (the hybrid). All numbers below are **one canonical
run** at the default config (V=25, C=32, T=16, nh=4, NL=3), x86_64, stable to a
few percent (`./build/bench`):

| mixer | fwd+bwd step (ns) | gen cached (ns/tok) | decode cache (B) | scaling | params |
|-------|-------------------|---------------------|------------------|---------|--------|
| **MHA** (default)      | 3 572 260 | 163 030 | 24 576 | ∝ T      | 39 488 |
| **MLA** (d_c=16)       | ~3 600 000 | ~206 000 | 6 144  | ∝ T      | 37 952 |
| **linear** (RetNet)    | 3 781 400 | 161 310 | 6 144  | **const**| 39 488 |
| **SSM** (N=16)         | 5 626 938 | 260 161 | 12 288 | **const**| 38 048 |
| mha/lin hybrid (1/3)   | 3 740 414 | 164 000 | 12 288 | mixed    | 39 488 |
| mha/ssm hybrid (1/3)   | 4 900 562 | 228 912 | 16 384 | mixed    | 39 488 |

Reading the step column: **linear ≈ MHA** (the retention recurrence is the same
order of work as the attention it replaces, +~6%); **SSM is ~1.57× MHA** — the
selective scan is O(T·C·N) plus the input-dependent Δ/B/C projections and the
`exp(Δ·A)` discretization. Cached decode mirrors training: linear matches MHA (the
O(hd²) state update beats the O(T·hd) cache scan exactly enough), SSM is ~1.6×
(the per-step C×N scan). The **decode cache** is where the mixers diverge: linear
and SSM hold a state that is **constant in T** (the headline vs MHA/MLA's T-growing
K/V — 4–8× under MHA at the preset's longer context). Full bits/byte comparison:
[X010](development/experiments.md) (linear), [X011](development/experiments.md) (SSM).

### The per-layer hybrid + the padded layout (1.4.3 rung c / 1.4.4 rung d)

The hybrid's training step is the **per-layer MIX** of its blocks' steps, with no
overhead from the rung-d padding (the padded K/V region is zeroed, untrained, and
never read — each layer's dispatch touches only its own kind's weights). The
mha/ssm 1/3 hybrid (1 MHA block + 2 SSM blocks of 3) bears this out:

> measured step **4 900 562 ns** ≈ (1·3 572 260 + 2·5 626 938) / 3 = **4 942 045 ns**

— so the padding is a **memory-only** cost (params + Adam moments), not compute.
That cost is the SSM/MLA layers' K/V region padded up to MHA's: the mha/ssm hybrid
is **39 488 params vs pure SSM's 38 048 (+1 440, ~4%)**; the mha/lin hybrid is
**free** (39 488 — linear shares MHA's exact layout, no pad). ADR 0011/0012.

The decode cache is a **continuous knob** in the attention fraction — each block
contributes its own kind's cache (MHA 8 192 B at T=16, SSM 4 096 B, linear 2 048 B
per layer), so adding an attention layer trades constant state for T-growing K/V:

| mha ⊕ ssm hybrid | attention fraction | decode cache (B) |
|------------------|--------------------|------------------|
| pure SSM         | 0/3 (0%)           | 12 288 (all const) |
| 1 attention layer| 1/3 (33%)          | 16 384 |
| 2 attention layers| 2/3 (67%)         | 20 480 |
| pure MHA         | 3/3 (100%)         | 24 576 (all ∝ T) |

This is the survey's lever made measurable: dial how much of the decode cache is
T-growing attention vs constant recurrent state, at no parameter cost beyond the
padding. Bits/byte across the same sweep: [X012](development/experiments.md)
(mha/lin), [X013](development/experiments.md) (mha/ssm) — within noise at reference
scale; the win is the cache/recall trade at long context, which the reference can't
show. Perf consolidation: [X014](development/experiments.md).

### The default training step is unchanged across the 1.x arc

Every mixer/MoE/hybrid above is **opt-in**; a no-flag run is the same MHA
transformer as 0.9.0. The bench history confirms it — `fwd+bwd step` /
`tokens/sec` at the default config are flat from 0.4.0 (the SIMD cut) through
1.4.6 (~3.6 ms, ~4 450 tok/s, b=16; [`bench-history.csv`](../bench-history.csv)),
i.e. the entire M12–M14 architecture arc added five opt-in axes with **zero
regression** to the default path.

## The char-diffusion objective (1.5.0, M15)

A *training-objective* axis, not an architecture: `--objective diffusion` runs a
masked-denoising model that is **bidirectional** (full T×T attention vs the causal
half-triangle). At the default config (x86_64):

| metric                              | diffusion | AR (causal MHA) |
|-------------------------------------|-----------|-----------------|
| fwd+bwd step                        | ~3.98 ms  | ~3.57 ms (1.12×)|
| decode                              | ~0.80 ms / window-round (uncached bidirectional) | 0.163 ms/token (KV-cached) |
| params                              | 39 520    | 39 488 (+32 = mask_emb) |

The step is only ~12% over causal — bidirectional doubles the attention's score/PV
work, but attention is a fraction of the per-block cost (the LN/MLP/projections are
shared). Decode is the headline difference: diffusion has **no KV cache** (the cache
is causal/AR-only), so it re-runs an uncached full-window forward each unmask round
— the cost of parallel, any-order generation. The +32 params are the single learned
`[MASK]` embedding. Quality vs AR at this scale is X015 (a scale-limited negative
result, not a perf one).

## The i64-add ternary matmul (1.6.1, M16 increment 2)

The BitNet realization of `--ternary`: since `W_eff = γ·t` with `t ∈ {−1, 0, +1}`,
`x·W_eff = γ·(x·t)` — the contracted-dim multiply **collapses to add / subtract / skip**,
leaving one γ-scale per output element (M·N multiplies vs the dense M·K·N). The reference
kernels `ternary_matmul_fwd`/`ternary_matmul_dx` (`ops.cyr`) are benched head-to-head
against the 1.6.0 SIMD-f64 path (quantize to `W_eff`, then rosnet's 4-wide `f64v_fmadd`
`linear_fwd`) at the MLP shape **T×C×F = 16×32×128**, x86_64, 2000 iters/cell:

| surface                        | SIMD-f64 (`W_eff`) | i64-add collapse | i64-add ÷ SIMD-f64 |
|--------------------------------|--------------------|------------------|--------------------|
| matmul only                    | **60.5 µs**        | 181.5 µs         | **~3.0×** (slower)  |
| end-to-end (quant + matmul)    | **94.2 µs**        | 225.0 µs         | **~2.4×** (slower)  |

**An honest negative.** The collapse is *exact* — it reproduces the `W_eff` matmul to
rounding (grad-checked at maxrel 0, X023) — and it still loses, because `f64v_fmadd`
retires **4** fused multiply-adds per instruction while the collapse is **scalar**
add/sub/skip (one element per op, plus a branch). The wide-SIMD f64 multiply is already
cheaper per element than a scalar add; the ~31% zero-skip on Gaussian `W` doesn't recover
the gap. The end-to-end ratio is milder (2.4× vs 3.0×) because the collapse's setup
(`ternary_signs`) skips the per-element γ·t multiply `ternary_quant` pays to build `W_eff`.

The integer-add advantage BitNet targets needs one of: **activation quantization** (int8
absmax acts → a literal *integer* matmul, not f64 add — a heavier follow-on, ADR 0014) or
**hardware where mul ≫ add / without wide FMA**. Modern x86 with 4-wide f64 FMA + f64
activations is precisely where it can't win. The orthogonal **memory** win (1.58
bits/weight vs 64) is real and unmeasured by this kernel. So the **default ternary forward
keeps the SIMD-f64 path**; the collapse ships as the grad-checked + benched reference
kernel only (wired into no run — ternary *and* default runs stay byte-identical to 1.6.0).
Regenerate with `cyrius build tests/attn11.bcyr build/bench && ./build/bench` (the
`ternary i64-add` / `SIMD-f64` rows + `(x100)` ratios).

## Competitor benchmarks (the B-series, 1.7.2)

The sections above are **self-referential** — attn11 vs its own history. The B-series
adds the missing axis: attn11 vs external references, on two surfaces (training step,
decode) and two stories — honest raw throughput **and** the normalized
*throughput-at-zero-dependencies*. Harness: [`scripts/compete-bench.sh`](../scripts/compete-bench.sh)
(B0); data: [`competitor-bench.csv`](../competitor-bench.csv) (append-per-run, like
`bench-history.csv`). The self-bench `bench-history.sh` track is unchanged.

**Fairness rules the harness enforces** (no cherry-picking): a competitor is accepted as
a *comparison* only at a **matched config** (same vocab / `d_model` / layers / heads /
ctx / batch, with the printed **param count asserted** to match attn11's `--preset`);
one CPU (`taskset`), warmup + run-of-record; attn11's single-thread/SIMD baseline first,
competitor thread counts (llm.c OpenMP, PyTorch MKL) recorded, never hidden; competitors
clone+build at a **recorded upstream commit** into a gitignored `bench/` (no vendoring).
A competitor that can't be matched/built/run gets an **explicit status row** (build-only
/ skip + reason) — never a silent drop and never a fabricated number.

**The zero-deps story (B3) — where attn11 is alone.** Measured here, real:

| build | shippable artifact | shared-lib deps (`ldd`) | runtime deps |
|-------|--------------------|-------------------------|--------------|
| **attn11** (DCE, `--preset`-capable) | **one 372,896-byte static ELF** | **none** ("not a dynamic executable") | **none** — no BLAS / libc / CUDA |
| llm.c (`train_gpt2`, CPU) | object + libc/libm/OpenMP | libc, libm, libgomp | OpenMP runtime |
| llama2.c (`run`) | object + libc/libm | libc, libm | — |
| nanoGPT | Python sources | — | CPython + PyTorch (+CUDA), GB-scale |
| micrograd | Python sources | — | CPython |

attn11 self-bench baseline (default config, x86_64): **~4 400 tok/s** training step,
KV-cached decode **5 868 tok/s** (default) / 1 486 tok/s (preset) — see the sections above.

**Competitor coverage as run (the honest current state).** B0 (the harness) is complete
and validated — it clones + builds the C competitors here at recorded refs; the *matched
comparison runs* (B1 training, B2 decode) need each competitor's stack + a tiny-config
data-prep that a CI lane lacks, so they are produced on a **bench machine** by running
the harness there. Latest local run:

| competitor | ref | surface | status |
|------------|-----|---------|--------|
| **attn11** | (HEAD) | train | **ok — 4 393 tok/s, 39 488 params, 372,896 B static ELF, deps=none** |
| llama2.c | `350e04f` | decode | built ✓; matched run pending (needs a model `.bin` + config map to `--preset`) |
| llm.c | `f1e2ace` | train | built ✓; matched run pending (GPT-2 tokenizer/weights data-prep + tiny-config source edit) |
| micrograd | `c911406` | train | built ✓; matched run N/A (an MLP, not a transformer — a from-scratch *floor* reference only) |
| nanoGPT | — | train | skip (PyTorch not installed on this host) |

## B1 — matched-config training throughput: attn11 vs llm.c (the truest peer)

The deferred B1 (CPU training tok/s) is now **populated for llm.c** — Karpathy's from-scratch
**C** GPT-2 trainer, the closest apples-to-apples peer (both train a GPT from scratch in a
low-level language, no autodiff framework). The matched run needs no PyTorch / tokenizer / data
files: a tiny **random-init** model + random token batches at attn11's config exercises the same
FLOPs/step (`bench/llm.c/llm_tiny.c`, the `#define TESTING; #include "train_gpt2.c"` driver
pattern llm.c's own tests use). tok/s = `B·T·steps / train_time`, steady-state (warmup dropped),
same definition as attn11's self-bench. Single-thread first (the B-series rule), then llm.c's
OpenMP multicore:

| config | params | **attn11** (f64, Cyrius, 1-thr) | **nanoGPT** (PyTorch, 1-thr) | **llm.c** (C, 1-thr) | llm.c 16-thr |
|--------|--------|---------------------------------|------------------------------|----------------------|--------------|
| default (C32·T16·NH4·L3) | ~40–47 K | **4 388 tok/s** | 5 941 (**1.35×**) | 50 513 (11.5×) | 76 213 (17.4×) |
| preset (C64·T64·NH8·L4)  | ~220–232 K | **1 003 tok/s** | — | 11 817 (11.8×) | 13 315 (13.3×) |

**The surprise — attn11 nearly matches PyTorch at tiny scale.** nanoGPT (PyTorch CPU, 1-thread, same
config) is only **1.35× faster** than attn11, because at small sizes PyTorch's *per-op Python dispatch
overhead* dominates its optimized kernels — exactly the regime attn11 targets. The giant's advantage
only materializes at scale (where kernel time >> overhead). So at the **edge / tiny scale**, attn11 is
competitive with the dominant framework. (nanoGPT via a CPU PyTorch venv — `bench/.venv`, torch
2.12.1+cpu; nanoGPT params 46 880, matched.) The big gap is to **llm.c** (~11×), and that is the
**f64-vs-f32 + hand-SIMD-vs-`gcc -O3 -ffast-math`** gap — a precision + compiler choice, not a
framework one.

**The honest read.** At a matched tiny config, attn11 is **~11–12× slower than llm.c single-thread**,
and ~13–17× behind its 16-thread multicore. The gap is **consistent across scales** (it is *not* an
artifact of one size) and is dominated by two deliberate attn11 choices, not an implementation defect:
(1) **f64 vs f32** — attn11 is double-precision *by design* (the hand-derived-backward / finite-diff
grad-check correctness thesis); llm.c is f32, which is ~2× the throughput before any other factor;
(2) **Cyrius hand-rolled SIMD vs C `-O3 -march=native -ffast-math`** — gcc auto-vectorizes + FMA-fuses
llm.c's dense loops aggressively. Multithreading adds only ~1.2–1.5× for llm.c at these sizes (OpenMP
overhead dominates tiny matmuls), so the gap is a **per-core compute** gap, not a parallelism one.

This is the expected outcome and it *sharpens* attn11's actual thesis (B3): it does **not** compete on
raw throughput — it competes on the **dependency-closure / sovereignty axis**, shipping as one
**1.6 MB static ELF with zero runtime deps** (no libc, no libm, no OpenMP, no BLAS, no CUDA, no
Python) while every peer carries a runtime stack. The ~11× is the honest price of f64 correctness +
zero dependencies. (B2 decode vs llama2.c needs a matched model `.bin`; nanoGPT needs a PyTorch venv —
both deferred.) Reproduce: `cd bench/llm.c && cc -O3 -march=native -ffast-math -fopenmp llm_tiny.c
-lm -o llm_tiny && OMP_NUM_THREADS=1 ./llm_tiny 32 16 4 3 256 1 60` vs `./bench/attn11_bench`.

## B4 — GPU backend (M18): the honest negative, measured (X032)

The full forward now runs on the native-AMD f64 SPIR-V path (`--gpu` = matmul + layernorm,
bit-exact; `--gpu-tc` = + GELU + LM head + attention, tolerance — 1.8.0–1.8.4). This is the
"numbers or it didn't happen" measurement of whether that helps. **It does not — the GPU
forward is 2–4× *slower* than the CPU at attn11's scale**, exactly as the charter framed it
(a correctness / oracle / sovereign-stack path, never a speedup at this size).

End-to-end training wall-clock, AMD Cezanne (gfx90c) APU, this dev box, **min of 4 warm reps**
(back-to-back; the numbers are stable to <2% once warm):

| shape | steps | CPU | `--gpu` (bit-exact) | `--gpu-tc` (+gelu/head/attn) |
|-------|-------|-----|---------------------|------------------------------|
| default (ctx16·d32·4h·3L) | 50 | **2.94 s** | 10.32 s (**3.5× slower**) | 12.32 s (**4.2× slower**) |
| preset (ctx64·d64·8h·4L)  | 20 | **20.50 s** | 39.22 s (**1.9× slower**) | 45.44 s (**2.2× slower**) |

**Why it's slower (root causes, in order of impact).**
1. **Per-op host↔device transfer.** Every `gpu_*_fwd` call uploads its inputs and downloads
   its outputs over GTT each invocation — no fusion across ops, no persistent device-resident
   weights/activations. A default run dispatches thousands of ops (e.g. ~11 k matmuls + 4 k
   layernorms + 1.8 k GELUs + 128 heads + 384 attention cores per 30 steps), each paying that
   round trip. At attn11's tiny tensors the transfer dwarfs the compute.
2. **Scalar VALU f64, no matrix core.** Cezanne has no full-rate `V_MFMA_F64`, so the kernels
   are scalar `V_*_F64` — correctness-grade, not throughput-grade.
3. **Serialized dispatches.** Each matmul is `ceil(K/16)` host-tiled RMW dispatches; attention
   is 1 + 3·`ceil(T/4)` + `ceil(T/4)` passes — dispatch latency adds up.
4. **Per-process shader (re)compile.** The kernel cache is in-process, so a fresh run compiles
   every kernel once (amortized over steps, but it adds a cold-start tail — the first run after
   the GPU idles can be ~2× a warm run; hence min-of-warm-reps above).

**The scale trend is the tell.** The gap shrinks 4.2×→2.2× from default to preset — bigger
tensors give more compute per transfer. Extrapolating, the GPU would only reach parity at a
model far larger than attn11, and only *win* with (a) persistent device residency + fused
multi-op kernels (no per-op transfer) and/or (b) matrix-core f64 hardware. None of those are
attn11's scale or this box's silicon. **Conclusion: the GPU backend is the sovereign-stack
correctness milestone it was scoped to be — every heavy op validated on-device against the CPU
oracle — not a speedup. The CPU stays the production path.** This also frames backward + Adam
on GPU (1.8.5+): worth building for the *end-to-end-on-GPU* milestone, but a known perf loss,
not a throughput goal.

Reproduce: `for m in "" --gpu --gpu-tc; do time ./build/attn11 $m --steps 50; done`
(and `--preset`).

## B5 — the full training step on GPU (M18 1.8.10/1.8.11): the honest negative, end-to-end (X039)

With 1.8.10, the **full training step** (forward + backward + Adam) runs end-to-end on the GPU. The
honest wall-clock (same box + warm-rep method as B4):

| shape | steps | CPU | `--gpu` (bit-exact subset) | `--gpu-tc` (full step) |
|-------|-------|-----|----------------------------|------------------------|
| default `--bpe 7` (T16, V32 — all ops on-device) | 40 | **2.37 s** | 10.55 s (**4.5×**) | 16.74 s (**7.1×**) |
| preset (T64; attn-bwd + head → CPU) | 16 | **16.10 s** | — | 63.51 s (**3.9×**) |

The full step is **4–7× slower** than the CPU — larger than the forward-only 2–4× (B4), because the
backward adds more passes and transfers (~5 full-tensor host↔device copies per op). The gap
**narrows with scale** (7.1×→3.9×). Same structural cause as the forward: per-op host↔device
transfer + scalar-VALU f64 (no matrix core on Cezanne) dominate the small kernels.

**This completes the M18 arc as the sovereign-stack / oracle milestone it was scoped to be:**
gradient-based learning — forward, hand-derived backward, and Adam — is now expressible *and runs*
end-to-end on the assembly-up, no-BLAS/no-autodiff GPU path, validated bit-exact (matmul/ln/Adam/
head-bwd/ln-bwd) or to ~1e-13 (the transcendental/SIMD-tree ops) against the CPU. It is **not** a
speedup, and the CPU remains the production path. Reproduce:
`for m in "" --gpu --gpu-tc; do time ./build/attn11 --bpe 7 $m --steps 40; done`.

Reproduce: `scripts/compete-bench.sh` (records the upstream commit it builds; emits
`competitor-bench.csv` + the table above).

## B6 — GPU vs CPU as the model scales (M19 1.9.2 grounding)

The 1.9.2 perf lever (device-resident tensors) is premised on the gap narrowing with scale. To ground
it, the `--d-model N` / `--ctx N` flags (added here) enable a controlled **width sweep** at fixed depth
(`--ctx 64 --layers 2 --heads 8`), `--gpu-tc` (full step) vs CPU. Two measurements:

**(a) The clean per-step gap** (slope method — `(t@25 − t@5)/20`, isolating fixed setup; min of 2 warm
reps), at the widths where the **whole step stays on-device**:

| d_model | CPU ms/step | `--gpu-tc` ms/step | ratio |
|---------|-------------|--------------------|-------|
| 32      | 201.7       | 772.5              | **3.83×** |
| 64      | 515.4       | 1854.2             | **3.60×** |

The gap is **flat at ~3.7×**, *not* narrowing with width. (Both the matmul FLOPs and the weight
transfer scale as ~C², so their ratio is constant with width — which is why the gap doesn't move.)
This **corrects B5's "narrows with scale" reading**: that apparent narrowing was confounded by ops
*falling back to the CPU* at preset scale, not the GPU getting relatively faster — see (b).

**(b) On-device coverage SHRINKS as the model grows.** Deterministic engagement (which op-types
dispatch on-device) vs width, at `--ctx 64 --layers 2 --heads 8 --gpu-tc`:

| d_model | falls back to CPU | ceiling hit |
|---------|-------------------|-------------|
| ≤ 64    | nothing (full step on-device) | — |
| 96–128  | fused attention fwd (+ LM head at C%16≠0) | per-kernel **256-id cap** (hd-unroll / head tiles C) |
| 192     | + Adam, attn-bwd | **4 MB BO cap** (params > 524288 f64) + id-cap (hd) |
| 256     | + linear-bwd, matmul (MLP) | **65535 dispatch-dim cap** (dW grid = 4C², fwd grid = T·4C) |

So **the GPU does not scale cleanly on Cezanne**: a *full* on-device step only exists for `d_model ≤
64`; above that, the largest ops silently fall back to the (faster, SIMD) CPU, so "scaling up" makes
the GPU run a *smaller* fraction on-device, not a faster one. The three ceilings are the
**65535 1-D dispatch-dim cap**, the **4 MB per-BO cap**, and the **per-kernel 256-id compile cap**
(the unrolled hd dot / host-tiled reductions).

**Implication for 1.9.2.** The transfer-residency premise is premature: there is no large on-device
step to amortize transfer over until the **ceilings are lifted** (grid-tile the dispatch in 65535
chunks — the proven Adam pattern; BO-tile / enlarge for params; tile the attention hd-unroll). And
even with the full step kept on-device at scale, the gap is a flat ~3.7× — a **scalar-VALU f64 floor**
(Cezanne has no `V_MFMA_F64` matrix core; the CPU runs 4-wide AVX f64). The honest read: the GPU stays
an **oracle / coverage** path; a real speedup needs matrix-core f64 (a future mabda/hardware
capability) or activation quantization (an integer matmul), not transfer optimization. Reproduce:
`for C in 32 64; do for m in "" --gpu-tc; do time ./build/attn11 --d-model $C --ctx 64 --layers 2 --heads 8 --steps 25 $m; done; done`.

## Toolchain 6.6.2 → 6.6.20 (1.14.4): matmul flat, per-element transcendentals slower

The 1.14.4 realign moved the cyrius pin and the stdlib snapshot (ganita 1.2.4 → 1.2.14) along
with every dep. A/B on the same host (dev box, Cezanne). The baseline is HEAD (1.14.3) rebuilt at
6.6.2 against its original `lib/`. Both harnesses were DCE builds, run alone and interleaved
old/new/old/new; the values are the means of the two runs (each one varied ~4% run to run).

| metric | 6.6.2 | 6.6.20 | Δ |
|---|---:|---:|---:|
| `linear_fwd` T×C×F | 62 383 ns | 61 604 ns | −1.2 % |
| `head_fwd` V768 C64 | 3.446 ms | 3.447 ms | 0.0 % |
| `adam_step` (NP) | 770 526 ns | 756 858 ns | −1.8 % |
| ternary i64-add mm | 184 328 ns | 175 909 ns | −4.6 % |
| `model_forward` | 1.218 ms | 1.277 ms | +4.9 % |
| `model_backward` | 2.111 ms | 2.174 ms | +3.0 % |
| fwd+bwd step (default) | 3.380 ms | 3.529 ms | +4.4 % |
| training tok/s (default) | 4 734 | 4 532 | −4.3 % |
| gen kv-cached (default) | 145 831 ns | 182 420 ns | **+25.1 %** |
| gen uncached (default) | 899 070 ns | 1 101 286 ns | **+22.5 %** |
| fwd+bwd step `--preset` | 58.43 ms | 60.15 ms | +2.9 % |
| gen kv-cached `--preset` | 598 152 ns | 609 812 ns | +1.9 % |

The matmul-bound kernels are flat or faster, so the slowdown is a fixed cost per element. At
the tiny default scale that cost is a large share of a generated token. At `--preset`, where
matmul dominates, it is only a small one. The measured contributor is ganita 1.2.14's rewritten
`f64_tanh`, which the GELU forward and backward call. Built with the same 6.6.20 compiler, it
runs at **~91–95 ns/op** on [−3, 3], against **~46–48 ns/op** for 1.2.4's body copied verbatim
(two `f64_exp` builtins). That is **~1.9×** over 3 runs of 2 M inputs. Most of the cost is the
`_gn_expm1` call it now makes, ~70 ns, against ~15 ns for one `f64_exp` builtin. The two forms
return different bits on 61 % of those inputs. At the default config (3 layers × 4C = 384 GELU
per token), the extra ~44 ns per call is ~17 µs of the ~36 µs kv-cached gen regression. The
remainder was not attributed. Accuracy and correctness are owned upstream (ganita), so this is
recorded and filed, not patched locally:
`ganita/docs/development/issues/2026-11-09-tanh-cost-on-gelu-consumers.md`, with a repro. A
fast-path `tanh` in attn11 would also break the attn11 ↔ rupantara GELU parity contract.

## Toolchain 6.6.20 → 6.7.9 (1.15.0): end-to-end flat, one small-shape kernel slower

The 1.15.0 realign changed no source. Every dep moved with "no source or value change", and
ganita 1.2.15 changes only its version line. A/B on the same host (Cezanne): HEAD built at 6.6.20
against its `lib/`, and the same source at 6.7.9, both DCE builds, run alone and interleaved,
two full passes each. The host ran warmer than during the 1.14.4 A/B, so compare rows within
this table, not with the one above. Run-to-run spread was ~5% (the 6.6.20 step: 3.79 vs 3.59 ms).

| metric | 6.6.20 | 6.7.9 | Δ |
|---|---:|---:|---:|
| fwd+bwd step (default) | 3.689 ms | 3.617 ms | −1.9 % |
| training tok/s (default) | 4 340 | 4 423 | +1.9 % |
| `model_forward` | 1.331 ms | 1.349 ms | +1.4 % |
| `model_backward` | 2.266 ms | 2.223 ms | −1.9 % |
| gen kv-cached (default) | 196 396 ns | 186 720 ns | −4.9 % |
| fwd+bwd step `--preset` | 63.85 ms | 61.44 ms | −3.8 % |
| `head_fwd` V768 C64 | 3.477 ms | 3.429 ms | −1.4 % |
| `adam_step` (NP) | 817 450 ns | 769 266 ns | −5.9 % |
| **`linear_fwd` T×C×F** (7 samples each) | **60 965 ns** | **67 993 ns** | **+11.5 %** |

Every end-to-end row is within the run-to-run spread or better. The one consistent regression is
the small-shape `linear_fwd` microbenchmark, and the SIMD-f64 ternary matmul, which runs the same
kernel. Its seven samples do not overlap: 60.2–62.6 µs at 6.6.20, 66.4–70.5 µs at 6.7.9. The
source is unchanged (rosnet 1.2.0's bundle differs from 1.1.3's only in its version line), so
this is codegen or binary layout under 6.7.9. rosnet's own 6.7.9 benchmark measured 0–5 %
*faster*, which points at layout in attn11's binary rather than at the kernel. It does not
reach the larger matmul (`head_fwd`) or the training step. Recorded, not chased: there is no
end-to-end cost to recover.

## Toolchain 6.7.9 → 6.7.18 + rosnet 1.4.1 (1.15.1): the matmul gets 2× faster, same bits

1.15.1 moves to cyrius 6.7.18 and every dep's latest release. The perf-relevant one is rosnet
**1.2.0 → 1.4.1**: 1.2.2 packed `linear_fwd` / `linear_bwd` into one `f64v_axpy` per row step,
and 1.4.1 added an AVX2 path that lowers to `vmulpd` + `vaddpd`, not a fused op. Both keep each
output's sequence of roundings (rosnet ADR 0002), and attn11's default, hearing, vision and BPE
runs are byte-identical to 1.15.0. A/B on the same host (Cezanne): HEAD built at 6.7.9 against
its `lib/`, and the same source at 6.7.18, both DCE builds, run alone and interleaved, two full
passes each. The host ran warm (the 6.7.9 step read 3.89 ms here, against 3.62 ms in the 1.15.0
session), so compare rows within this table.

| metric | 6.7.9 / rosnet 1.2.0 | 6.7.18 / rosnet 1.4.1 | Δ |
|---|---:|---:|---:|
| **`linear_fwd` T×C×F** (7 samples each) | **70 240 ns** | **35 803 ns** | **−49 %** |
| `model_forward` | 1.451 ms | 1.220 ms | −15.9 % |
| `model_backward` | 2.383 ms | 2.122 ms | −11.0 % |
| fwd+bwd step (default) | 3.895 ms | 3.397 ms | −12.8 % |
| training tok/s (default) | 4 109 | 4 711 | +14.7 % |
| gen kv-cached (default) | 201 190 ns | 171 224 ns | −14.9 % |
| fwd+bwd step `--preset` | 66.22 ms | 50.71 ms | **−23.4 %** |
| training tok/s `--preset` | 966 | 1 262 | +30.6 % |
| gen kv-cached `--preset` | 706 474 ns | 505 560 ns | −28.4 % |
| gen uncached `--preset` | 16.05 ms | 10.73 ms | −33.1 % |
| `adam_step` (NP) | 855 411 ns | 839 626 ns | −1.8 % |
| `head_fwd` V768 C64 | 3.801 ms | 3.815 ms | +0.4 % |

Every attention and sequence-mixer variant's step and kv-cached decode are 8–21 % faster. The
three flat rows are the ones that don't call rosnet's linear kernels: Adam, the attn11-local
SIMD tied LM head (`head_fwd`), and the i64-add ternary matmul (+2.0 %). The gain grows with
model width (`--preset` beats the default), as you'd expect from a matmul speed-up. 1.15.0's
small-shape `linear_fwd` regression (+11.5 %) is gone. This row is now half its 6.7.9 cost.

## 1.15.2 P(-1) sweep: two bit-identical speed-ups (decode skip, packed head backward)

1.15.2 changes no toolchain or dependency. Its two optimizations keep every output's rounding
sequence, and the 28-run golden suite is byte-identical to 1.15.1. The A/B compares the 1.15.1
and 1.15.2 bench binaries on the same host (Cezanne): DCE builds, run alone and interleaved, two
full passes each. The unchanged forward pass moved by −4 % in this session, so treat ±4–5 % as
noise.

| metric | 1.15.1 | 1.15.2 | Δ |
|---|---:|---:|---:|
| gen kv-cached (default) | 172 519 ns | 147 088 ns | **−14.7 %** |
| gen tok/s cached (default) | 5 796 | 6 800 | +17.3 % |
| gen kv-cached MQA / MLA latent / RoPE / MoE8 / lin / SSM | | | −15.5 / −11.3 / −10.6 / −12.5 / −13.9 / −9.1 % |
| gen kv-cached `--preset` | 503 106 ns | 461 440 ns | −8.3 % |
| gen uncached (default) | 1 023 391 ns | 1 010 904 ns | −1.2 % (unchanged path) |
| fwd+bwd step (default) | 3.343 ms | 3.206 ms | −4.1 % (noise band) |
| `model_backward` (default) | 2.070 ms | 1.981 ms | −4.3 % (noise band) |
| `head_fwd` V768 C64 | 3.760 ms | 3.760 ms | 0.0 % |

The kv-cached gain comes from rows that are never sampled. Prefill before the last prompt
token, and the re-prime after each context shift (about one row per generated token, since the
window slides by T/2), now only extend the caches and skip the last block's MLP, the final
LayerNorm and the LM head.

The head-backward packing (`f64v_scale` + `f64v_add` over C-wide rows) is small at the default
V = 25 and large where the head dominates. A whole `--corpus <165 KB> --bpe 512 --steps 40` run
(V = 652) takes **4.44 → 3.68 s, −17 %** (wall, min of 3; outputs identical). The bench has no
head-backward row, which is why the step rows barely move.

## The GELU tanh cache (1.15.3, rupantara 0.6.1): the step −14 %, same bits

The dense-MLP backward recomputed `f64_tanh` (~91–95 ns, the cost recorded above) for every
element the forward had already computed it for. rupantara 0.6.1's `ru_gelu_fwd_t` hands the
forward's tanh out, and the training forward caches it per layer (`LA_gt`, `T·F` f64; 48 KB at the
default config). `gelu_bwd_t` then loads it.

The A/B is the 1.15.2 tree and this one, both on rupantara 0.6.1: DCE bench binaries, run alone,
4 interleaved pairs, medians, Cezanne. The noise band is +1.0 to +1.2 % (the unchanged
`adam_step` and kv-cached generation).

| row | 1.15.2 | cached tanh | Δ |
|---|---:|---:|---:|
| `model_forward` | 1.089 ms | 1.099 ms | +0.9 % |
| `model_backward` | 1.875 ms | 1.426 ms | **−23.9 %** |
| fwd+bwd step (default) | 3.021 ms | 2.591 ms | **−14.2 %** |
| fwd+bwd step, MQA | 2.882 ms | 2.469 ms | −14.3 % |
| fwd+bwd step, rope | 3.007 ms | 2.642 ms | −12.1 % |
| fwd+bwd, `--preset` | 47.2 ms | 42.8 ms | −9.3 % |

- **The prototype predicted −25.8 % and −17.4 %.** It measured −25.8 % on `model_backward` and
  −17.4 % on the step (see rupantara's issue file).
- **This build lands at −23.9 % and −14.2 %,** with every training output byte-identical across
  21 artifacts (CHANGELOG).
- **`--preset` gains less.** It is not profiled here; its 64-token context gives attention a
  larger share of the step.


## akshara 1.1.3 → 1.3.1 (1.16.0): a faster small BPE learn, same ids

akshara 1.2.0 caches `bpe_learn`'s per-row argmax and 1.3.0 merges `tok_encode` by rank for inputs
up to 8 KiB, both gated on identical ids. The A/B is the 1.15.3 build and the same tree on akshara 1.3.1 (DCE binaries), which differ
only in the akshara bundle: wall time of a `--steps 0 --gen-only` startup (corpus load, BPE learn, a
short sample), 5 interleaved runs, medians, Cezanne.

| corpus, merges | 1.15.3 | akshara 1.3.1 | Δ |
|---|---:|---:|---:|
| 64 KiB of `c4-24-trainA`, `--bpe 512` | 264 ms | 122 ms | **−54 %** |
| 4 MB `c4-24-trainA` (the X021 protocol), `--bpe 256` | 2.30 s | 2.26 s | −1.7 % (noise) |

- **The cached argmax only pays where the argmax dominates.** On 4 MB the learn is dominated by the
  O(n) merge pass, as akshara's own 1 MiB row (−7.6 %) predicts.
- **Training is unchanged:** a step runs no akshara code. The checkpoint the 4 MB learn writes is
  byte-identical across the two builds.

## Muon's step cost (1.17.0, X046): +22 % per step, still ahead at matched wall time

`--optim muon` adds a 5-step Newton–Schulz orthogonalization of each of the 18 hidden matrices to
every optimizer step. At the X021 config (`c4-24-trainA`, `--bpe 256`, V = 440, batch 16, ctx 16) the
DCE binary's 1000-step runs, 3 interleaved pairs, medians, startup (2.3 s) subtracted:

| optimizer | 1000 steps | per step | Δ |
|---|---:|---:|---:|
| Adam | 54.6 s | 54.6 ms | — |
| Muon | 66.7 s | 66.7 ms | **+22 %** |

- **The cost is per optimizer step, not per token.** Newton–Schulz depends on the matrix shapes only,
  so a larger batch or context amortizes it.
- **At matched wall time Muon still wins:** Adam with 4900 steps reaches 2.79336 held-out bits/byte,
  and Muon's 4000 steps 2.70234 (−3.26 %, X046).
- **Muon's runs varied more** (66.5–73.4 s across pairs), which suggests sensitivity to the other load
  on the power-limited APU rather than to the code.

## rosnet 1.5.0 and hisab 3.6.1 (1.19.2): vision −45 %, hearing −40 %, same bits

Old and new side by side, six runs at a time, on a Ryzen 7 5800H (2026-12-30). Checkpoints and stdout are byte-identical in all
22 runs. Instructions do not depend on what else the machine does; times do.

| Run | instructions, G | processor time, s |
|---|---:|---:|
| `--vision` | 308.5 → 139.6 | 31.6 → 17.5 |
| `--hearing` | 525.9 → 302.7 | 62.0 → 37.2 |
| `--d-model 192 --heads 4 --ctx 48 --steps 15` | 475.1 → 356.8 | 41.4 → 35.4 |
| `--d-model 70 --heads 7 --ctx 33 --steps 60` | 243.8 → 209.6 | 23.9 → 22.2 |
| `--preset --steps 25` | 228.4 → 190.0 | 25.7 → 21.8 |
| default, 60 steps | 32.8 → 29.5 | 2.6 → 2.5 |
| `--experts 4`, 60 steps | 60.9 → 59.9 | 5.5 → 5.7 |

Vision and hearing gain from strided convolutions across the channels (rosnet 1.4.3), hearing also from the FFT (hisab 3.6.1). The
transformer gains from `linear_bwd`'s input gradient (rosnet 1.4.4), which needs 8 rows or more: with experts a matrix
sees fewer, so that run hardly moves.
