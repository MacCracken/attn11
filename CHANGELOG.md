# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [1.19.2] - 2026-12-30

Faster libraries, the same output. `--vision` takes 55 % of its time and `--hearing` 60 %.

### Changed

- **`[deps.rosnet]` 1.4.1 → 1.5.0 and `[deps.hisab]` 3.6.0 → 3.6.1.** rosnet runs convolutions across the channels and
  computes `linear_bwd`'s input gradient for 64 inputs at once; hisab's FFT forms each twiddle once a stage. Both keep every
  bit. `[deps.tyche]` 1.2.2 → 1.2.3 and `[deps.akshara]` 1.3.3 → 1.3.4 differ in their version line only. There is no source
  change beyond the version.
- **The output is unchanged:** checkpoints and stdout are byte-identical to 1.19.1's in 22 runs, over every attention kind,
  positions, experts, multi-token prediction, the four optimizers, ternary, diffusion, the modern block, BPE with `--eval`,
  `--vision` and `--hearing`.
- **Processor time**, old and new side by side on a Ryzen 7 5800H, six runs at a time:

  | Run | 1.19.1 | 1.19.2 | instructions |
  |---|---:|---:|---:|
  | `--vision` | 31.6 s | 17.5 s | −55 % |
  | `--hearing` | 62.0 s | 37.2 s | −42 % |
  | `--d-model 192 --ctx 48`, 15 steps | 41.4 s | 35.4 s | −25 % |
  | `--preset`, 25 steps | 25.7 s | 21.8 s | −17 % |
  | the default model, 60 steps | 2.6 s | 2.5 s | −10 % |

### Fixed

- **A build no longer warns `duplicate fn 'f64_is_finite'`,** and `cyrius build --strict` works. rosnet 1.5.0 takes that function
  from the stdlib.

## [1.19.1] - 2026-12-21

### Changed

- **`[deps.rupantara]` 0.7.1 → 1.0.0,** whose surface is frozen. The CPU leaves
  attn11 calls are unchanged, and `linear_fwd_gpu` (the AGNOS build) only has internal names changed,
  so there is no source change beyond the version. `cyrius.lock` is re-pinned.
  - **x86_64 output is unchanged:** checkpoints and stdout are byte-identical to 1.19.0's.
  - `test_rupantara_parity` holds rupantara 1.0.0's forward to attn11's `model_forward`, bit for bit.

## [1.19.0] - 2026-12-21

The hearing lane runs on aarch64, and the toolchain moves to cyrius 6.7.24.

### Added

- **The hearing lane on aarch64.** `--hearing`, `--hearing-fd` and the hearing tests were x86_64-only
  since 1.14.0, because aarch64 had no sine or cosine. cyrius has had both since 6.4.16, so
  `[deps.hisab]`'s `target = "x86_64"` and every `#ifndef CYRIUS_ARCH_AARCH64` around the lane are
  gone. Checked under qemu-aarch64, not on hardware:
  - the gradient check passes 23/23;
  - `--hearing` passes as it does on x86_64: loss 1.6713 → 0.0000, held-out 1000/1000.

### Changed

- **Toolchain: cyrius `6.7.18` → `6.7.24`**, the last 6.7.x release (its bundled mabda is 4.5.4), with
  **akshara 1.3.1 → 1.3.3** and **hisab 3.4.1 → 3.6.0**. `cyrius.lock` is regenerated.
  - **x86_64 output is unchanged.** Checkpoints and stdout are byte-identical to 1.18.2's for the
    default run, the modern block, RoPE with GQA, MLA and Muon, and so are `--hearing`'s output and
    its features (10,240 compared).
  - ⚠ **On aarch64 a trained model's last bits move.** cyrius 6.7.21 made aarch64's `f64_exp` more
    accurate, and softmax calls it.

### Tests

- The suite is **1453** checks on aarch64 too (1446): it runs the hearing tests there now.

## [1.18.2] - 2026-12-15

The modern block's forward re-folds onto rupantara (bite 2a.8), closing attn11's side of the
2026-12-12 extraction issue. rupantara 0.6.2 ported the five forward pieces from attn11 1.18.1, and
0.7.0 runs them from its model entries. attn11 now calls those leaves and keeps its backward. Every
output is byte-identical to 1.18.1, with and without the modern flags.

### Changed

- **`[deps.rupantara]` 0.6.1 → 0.7.1.** None of rupantara's 93 new function names collides
  with attn11 or its dependencies. `cyrius.lock` is re-pinned to the 0.7.1 tag's commit; only
  that line moved.
- **The modern block's CPU forward runs rupantara's leaves.**

  | attn11 | now runs |
  |---|---|
  | `rms_fwd` (the three norm sites and QK-norm) | `ru_rms_fwd` at `ru_rms_eps()` |
  | `swiglu_fwd` | `ru_swiglu_fwd` |
  | the gate in `attn_fwd_m` / `attn_fwd_row_m` | `ru_attn_gate_fwd` |
  | `rope_apply_fwd`, below its GPU branch | `ru_rope_fwd` at `ROPE_BASE()` |

  - **What stays local:** every backward, the GPU RoPE table, and `sigmoid1`, which SwiGLU's
    backward uses to recompute its forward's sigmoid. `rope_apply_bwd` and the GPU table keep
    the local Maclaurin and powering helpers. Both copies are the same arithmetic, and the
    grad checks and the `--gpu` bit-exact tests compare them.
  - **`sigmoid_fwd` is removed.** The gate was its only caller.
  - **Why `ru_swiglu_fwd` and the gate may use rosnet's `linear_fwd` directly:** those paths
    called `qlinear_fwd`, which is that same call unless `--ternary` or `--gpu` is on, and
    the modern scope refuses both on the built model.
  - **The untied head is unchanged.** attn11's `head_fwd` reads globals, and the tied head was
    not delegated at the first re-fold either (`docs/development/rupantara-refold.md`).

### Tests

- **`test_rupantara_parity` covers the modern block:** 8 configurations, +16 assertions
  (**1453** on x86_64, **1446** on aarch64).
  - **The check:** rupantara 0.7's `ru_model_fwd` on an extended descriptor against attn11's
    own `model_forward`, bit for bit. Both run in attn11's real layout, with every weight set
    to a fixed pattern so that no gain or bias sits at its init.
  - **Under RoPE:** the copy skips `pos_emb`, which rupantara's layout drops. An assertion pins
    that the two parameter counts differ by exactly `T·C`.
  - **The configurations:** each piece alone, RoPE alone, llama (RMSNorm, RoPE, SwiGLU and the
    untied head, over GQA), and all five with RoPE and biases at head dimension 6.
  - **Mutation:** an RMSNorm eps of 1e-6 fails exactly the four cases with RMSNorm or QK-norm.
- **A golden comparison against the 1.18.1 binary: all 72 artifacts are byte-identical.** It
  covers 33 training runs (stdout and checkpoint each), 2 save → resume runs and 2 `--gen-only`
  runs:
  - without flags, every mixer, objective and optimizer, plus BPE and the curriculum;
  - each modern flag alone, and the five combined over GQA, MQA, diffusion, Muon and MTP;
  - resume and `--gen-only` from a plain and from a modern checkpoint.

  Four mutants are each caught, and only in the runs that use their path:

  | Mutant | Artifacts that change |
  |---|---|
  | RMSNorm eps | 21 |
  | the RoPE base | 8 checkpoints |
  | the gate skipped in decode | 9 sample outputs |
  | SwiGLU's W1 and W3 swapped | 17 |

  The pin bump alone, before the re-fold, was byte-identical too.
- **The other gates:** aarch64 under qemu, fuzz, smoke, lint, fmt, the DCE build and the AGNOS
  build.

## [1.18.1] - 2026-12-12

The modern block's fifth piece, the untied LM head, and the first measurements of all five flags
(X050–X052, bite 2a.6). With no new flag every output is still byte-identical to 1.17.1 (the same
22-run golden dump plus save → resume).

**Results** (X021 protocol, held-out bits/byte, 3 seeds, under Adam and under Muon):
- **The gate (−1.1 % / −1.2 %) and the untied head (−2.7 % / −2.6 %) win alone,** on 3 of 3 seeds
  under both optimizers. RMSNorm ties; QK-norm is +0.3 %; SwiGLU alone loses under Muon (+1.05 %).
- **All five give −6.8 % under Adam and −3.4 % under Muon.** Adam with all five beats Muon at its
  defaults. Under Muon, the gate and the untied head alone do as well (−3.6 %).
- **The untied head's parameters beat the same parameters spent on width** (X051), at no extra
  compute.
- **Under Adam the flags interact** (X052). About 70 % of it is Adam's undersized default init
  (X049), and the rest is SwiGLU combined with the untied head.
- **Step cost:** all five +0.2 % under Adam (SwiGLU is 7 % faster and pays for the gate's +5 %).
- Recommended at this size: all five, under either optimizer (under Muon they tie the gate and
  the untied head at a lower step cost). The defaults do not change.

### Added

- **`--untied-head`: a separate output projection** instead of the token embedding — bite 2a.5.
  attn11 has tied the head to the embedding since 1.0 (Press & Wolf 2017); LLaMA and most
  2025–26 models untie it.
  - **Layout.** The head (V × C) sits right after the final norm's bias, ahead of the
    diffusion mask embedding and the MTP heads. A checkpoint therefore carries it, MTP
    included, since a checkpoint stops at the first MTP head. No existing offset moves.
  - **Init.** Drawn at the embedding's std from its own RNG stream, so every base weight
    equals the no-flag model's.
  - **Where it is used.** The LM head forward and backward (including the `--gpu-tc` head
    hook) and MTP's aux heads, which unembed through the untied head. The token embedding's
    gradient then comes from the lookup alone.
  - **v9 bit 4**, and the loader's expected parameter count adds V × C. It is refused under
    the same scope as the other four flags.
  - **Muon leaves the head on Adam**, like the embeddings, as in the reference.
  - **Tests** (+47: **1437** on x86_64, **1430** on aarch64):
    - full-model grad checks of the head, the embedding, a block weight and the final norm
      (≤ 1e-5), plus the head under MTP and under diffusion;
    - cached decode bit-identical in five configurations, including all five flags together;
    - the layout, the draw, a v9 round trip, and a checkpoint under `--mtp` still carrying
      the head.

    Mutation: 7 of 8 caught — the forward ignoring the head, its gradient routed to the
    embedding, MTP's backward on the embedding, the mask embedding not shifted, the head not
    drawn, the loader dropping the bit, the flags omitting it. The survivor drops the head's
    own seed. Every other main-stream draw comes before the head, so it then takes values no
    other weight uses: an equivalent mutant.
- **Experiments X050–X052** (`docs/development/experiments.md`): each flag alone and all five
  under Adam and Muon; the untied head against a parameter-matched wider model; and the Adam
  interaction, located by leave-one-out, an init-scale test and SwiGLU's partner. 69 runs of
  4000 steps, plus a step-cost pass on a quiet machine.
- **The rupantara extraction issue** (bite 2a.7), filed in both repos
  (`docs/development/issues/2026-12-12-rupantara-modern-block-forward-leaves.md` here). It lists the
  five forward pieces in the order an import needs them, with their forms, signatures and layout, and
  asks for descriptor fields in rupantara's 0.7.x, before its freeze. It also flags RoPE's pairing
  (attn11 is interleaved; Hugging Face llama checkpoints are half-split) and llama's missing biases.

## [1.18.0] - 2026-12-12

The modern block (#2a, opened 2026-12-12 ahead of #1's remainder by operator ruling): the pieces
every 2025–26 model is built from, each behind an opt-in flag. They are RMSNorm, QK-norm, gated
attention and the SwiGLU MLP, and every flag combines with the others. With no new flag every
output is byte-identical to 1.17.1, checked by a golden dump: 22 runs covering every mixer,
objective and optimizer, plus save → resume and `--gen-only`, captured from the 1.17.1 binary
before the first change.

**Not in this release:** the untied LM head (bite 2a.5) and the measurements (2a.6). The four
flags ship gradient-checked and decode-identical but **unmeasured** — no X-series entry yet says
whether any of them helps at this scale. Those bites, and a rupantara issue listing the forward
pieces to extract (2a.7), come next.

### Added

- **`--norm rms`: RMSNorm at all three norm sites** (each block's two and the final one) — bite 2a.1.
  - **How.** `rms_fwd` / `rms_bwd` in `src/ops.cyr` compute y = x · rstd · gamma with eps 1e-5,
    the same math as tentib's (Zhang & Sennrich 2019). `norm_fwd` / `norm_bwd` in
    `src/model.cyr` dispatch to them or to LayerNorm at the 12 call sites: forward, cached
    decode, eval window and backward.
  - **Layout unchanged.** RMSNorm has no bias, so the LayerNorm bias slots stay at their zero
    init and get no gradient. The reported parameter count includes them.
  - **Scope.** Dense MHA/GQA blocks, learned or RoPE positions, AR or diffusion, CPU only. MLA,
    lin, ssm, `--attn-every`, `--experts`, `--ternary` and `--gpu` are refused with a message,
    and `modern_scope_ok` re-checks the built model.
  - **Checkpoint v9.** One more fixed field, a block-flags bitmask at [24] (bit 0 RMSNorm), is
    written only when a flag is set, so v5–v8 stay byte-identical. The loader refuses a v9
    with no known flag (-51) or outside dense MHA/GQA (-52) before any allocation. `--load`
    takes the checkpoint's norm; a `--norm` given with it is reported as ignored.
  - **Tests** (+42: 1182 → **1224** on x86_64, 1175 → **1217** on aarch64):
    - an RMSNorm op grad check;
    - a full-model grad check, which also asserts that every norm bias slot gets exactly
      zero gradient;
    - cached decode bit-identical to the batch forward under MHA, GQA, MQA and coupled RoPE;
    - the v9 round trip and its refusals;
    - the scope check.

    Mutation: 3/3 caught — a wrong RMSNorm backward, the decode path keeping LayerNorm, and
    the loader dropping the flag. The fuzz harness and the AGNOS build pass.
- **`--qk-norm`: QK-norm** (OLMo 2, Qwen3) — bite 2a.2.
  - **How.** An RMSNorm over each head's query and key vectors, with one learned gain per head
    dimension shared across heads, applied after the projection and before RoPE. A (T, C)
    query block is (T·nh, hd) rows of head vectors, so the RMSNorm kernels run per head
    unchanged. `attn_fwd_m` / `attn_bwd_m` / `attn_fwd_row_m` carry it; the plain attention
    functions are untouched.
  - **Layout.** The gains (2 × hd per block) are the first entries of a new per-block "modern
    tail" after the attention-bias region, so no existing offset moves. They start at 1 with
    no RNG draw, so every other weight equals the no-flag run's.
  - **Buffers.** The pre-norm projections and per-head rstd caches are allocated only under the
    flag and counted in the 128 MB pre-flight.
  - **Checkpoint.** v9 bit 1. The loader adds the tail to the expected parameter count, so
    flags that disagree with the payload are refused (-10).
  - **Tests** (+54: **1278** on x86_64, **1271** on aarch64):
    - full-model grad checks at MHA with learned positions, at MQA with RoPE, and with
      RMSNorm at GQA with RoPE, covering both gains, Wq, Wk, the query bias and the
      embeddings;
    - cached decode bit-identical to the batch forward in five configurations;
    - layout, init and a v9 round trip;
    - a pre-flight accounting pin at C = 64.

    These checks take their finite differences at a step of 1e-5. QK-norm divides by a small
    RMS at the 0.02 init, so the loss is sharply curved in Wq. An ε sweep (dWq, MQA + RoPE)
    gave maxrel 4.6e-2 / 4.8e-4 / 4.8e-6 at ε 1e-3 / 1e-4 / 1e-5 and a 4e-6 floor below
    that, the truncation signature of a correct gradient, so the 1e-4 tolerance stands.

    Mutation: 3/3 caught — the backward skipping the key norm, the decode row skipping it,
    and the loader dropping the flag.
- **`--attn-gate`: gated attention** (Qiu et al. 2025, arXiv 2505.06708, the NeurIPS 2025 best
  paper's best variant) — bite 2a.3.
  - **How.** Each head's output is multiplied elementwise by σ(x W_g) before W_o, with x the
    block's normed input, W_g a C × C weight and no gate bias. The modern attention functions
    carry it alone or together with QK-norm. `sigmoid_fwd` (`src/ops.cyr`) uses the
    overflow-free two-branch form.
  - **Layout.** W_g follows the QK-norm gains in the block tail. It is drawn from its own
    derived RNG stream with `_rng_state` restored, so every base weight, dropout mask and
    sample equals the no-flag run's, and an A/B isolates the gate. The gate values and ungated
    head outputs are cached per layer under the flag and counted in the pre-flight.
  - **Checkpoint.** v9 bit 2.
  - **Tests** (+55: **1333** on x86_64, **1326** on aarch64):
    - full-model grad checks at MHA, at GQA, and stacked with QK-norm and RMSNorm at MQA
      with RoPE, covering the gate weight in both blocks, Wq, Wo and the embeddings;
    - cached decode bit-identical to the batch forward in five configurations;
    - layout, independent init (base weights equal to the no-flag model's) and a v9 round
      trip;
    - an accounting pin.

    These checks run at init std 0.3. At the 0.02 init the gated model's gradients are tiny
    (max |dWq| 2.4e-6), so roundoff swamps their relative error: an ε sweep gave maxrel
    7.7e-7 / 1.6e-5 / 1.0e-4 / 1.0e-3 at ε 1e-3 / 1e-4 / 1e-5 / 1e-6, growing as the step
    shrinks. At std 0.3 every block agrees to ≤ 2.7e-7 at the default step.

    Mutation: 4/4 caught — the gate's dx dropped, the head gradient left unscaled, the decode
    row skipping the gate, and the loader dropping the flag.
- **`--mlp swiglu`: the SwiGLU MLP** (Shazeer 2020, the LLaMA MLP) — bite 2a.4.
  - **How.** W2 · (silu(x W1 + b1) ⊙ (x W3 + b3)) + b2, with `swiglu_fwd` / `swiglu_bwd` in
    `src/ops.cyr` used at all four MLP sites: forward, backward, cached decode and eval window.
  - **Matched parameters.** The hidden width is F = ⌊8C/3⌋ (LLaMA's rule): 8,362 MLP
    parameters per block at C = 32, against GELU's 8,352.
  - **Layout.** W1 and W2 sit in the dense MLP slots (`Wfc` / `Wproj`) at the narrower F. W3
    and b3 follow the gate weight in the block tail, with W3 drawn from its own RNG stream.
  - **Knock-on changes.**
    - The GELU tanh cache is off, since there is no GELU.
    - The pre-flight corrects the F-wide buffers from 4C to 8C/3 and adds the up-projection
      cache.
    - The checkpoint's expected parameter count takes F explicitly
      (`ckpt_expected_np_kvwf`).
    - v9 bit 3.
    - **Muon also covers W3, and the gate's W_g** — 8 matrices a block under both flags — so
      Muon measurements of the modern block are not left half on Adam.
  - **Tests** (+57: **1390** on x86_64, **1383** on aarch64):
    - a SwiGLU op grad check (dx and all six weights and biases, ≤ 1.1e-7);
    - full-model grad checks at MHA with learned positions and at GQA with RoPE (≤ 9e-6 at
      the default init and step);
    - cached decode bit-identical in five configurations, including all four flags together;
    - the width, the matched count, the layout, Muon's coverage and a v9 round trip;
    - an accounting pin.

    Mutation: 5/5 caught — a wrong silu derivative, dx missing the W3 path, the decode row
    reading the wrong buffer, the loader dropping the flag, and the pre-flight missing the F
    correction.

## [1.17.1] - 2026-11-09

Training dynamics (#1), the rest of the lane: two more optimizers, `--optim lion` and
`--optim sf-adam` (schedule-free AdamW), and two init knobs, `--init-std` and `--no-resid-scale`, each
with its experiment (X047–X049). **`--init-std 0.08` beats the 0.02 default by 2.07 % held-out on 3 of 3
seeds** (X049). Lion loses by 6.9 % (X047), and schedule-free AdamW loses by 2.6 % on average (X048). Everything is additive: the no-flag run is
byte-identical to 1.17.0, and the explicit defaults (`--optim adam --init-std 0.02`) reproduce it
bit-for-bit. It also corrects the release record (below).

### Added

- **`--optim lion`** (Chen et al. 2023).
  - **The update:** every parameter moves by exactly the LR against `sign(0.9·m + 0.1·g)`, then
    `m ← 0.99·m + 0.01·g`.
  - **Checkpoints unchanged:** `m` lives in the Adam `m` slots and `v` stays 0, so the format is the
    same and a resume with the flag is bit-for-bit.
  - **Scope:** any architecture, on the CPU (not with `--gpu`).
- **`--optim sf-adam`, schedule-free AdamW** (Defazio et al. 2024).
  - **The schedule:** after the warmup, the LR is constant (`--min-lr` is unused).
  - **The state:** the gradient is taken at `y = 0.1·z + 0.9·x`, where `z` is the Adam-style base
    iterate and `x` its average with weights `c_t = lr_max² / Σ lr_max²`. Eval, `--save` and sampling
    use `x`.
  - **Checkpoints unchanged:** a checkpoint stores `x` as its params, `z` in the `m` slots and `v` in
    the `v` slots. On resume, `y` is rebuilt from `(z, x)` by the same expression, and the weight sum
    is replayed in step order, so the resume is bit-for-bit.
  - **Equivalence:** it matches the reference `AdamWScheduleFree` (r = 0, weight_lr_power = 2, no
    weight decay). The reference keeps only `y` and `z`; attn11 keeps `x` explicitly, which costs one
    more parameter-sized buffer.
  - **Scope:** any architecture, on the CPU.
- **`--init-std F` and `--no-resid-scale`** (fresh model only).
  - `--init-std F` sets the weight-init std, default 0.02, in (0, 1].
  - `--no-resid-scale` drops GPT-2's 1/√(2·layers) factor on the residual projections (`Wo`,
    `Wproj`).
  - An explicit `--init-std 0.02` is the default init, bit-for-bit. `--init-std 0` exits 1 rather
    than meaning "default".
- **Banner:** `optim=lion(…)` / `optim=sf-adam(…)` and `init: std=… resid_scale=…` lines print
  only when those flags are given.

### Experiments (`docs/development/experiments.md`)

The X021 protocol: `--corpus c4-24-trainA --bpe 256 --steps 4000`, held-out bits/byte on
`c4-24-heldB`, against Adam's 2.83681 / 2.82608 / 2.83581 at seeds 1337 / 1338 / 1339.

- **X047, Lion: +6.89 % at its best LR, 3e-4.** The optimum is bracketed: 1e-4 is +17.5 %, 1e-3 +7.4 %
  and 3e-3 +17.0 %. A sign step moves every parameter by the full LR, and this is the small-batch end.
- **X048, schedule-free AdamW: a mean of +2.57 % at its best LR, 6e-3.**
  - **Per seed:** +0.20 %, +5.20 %, +2.30 %.
  - **No divergence;** the seed spread is 5 %, against Adam's 0.38 %.
  - **Why it loses here:** the cosine knows the 4000-step horizon, and schedule-free's pitch, not
    needing one, buys nothing on a short known run.
- **X049, init std: 0.08 is −2.07 % on 3 of 3 seeds** (−2.16 / −2.01 / −2.03 %).
  - **The sweep:** 0.01 +3.8 %, 0.04 −0.96 % (3 seeds: −0.86 %), 0.16 −0.2 %, 0.32 +6.2 %.
  - **Why:** GPT-2's 0.02 is tuned for width 768, and the optimum here (d_model 32) is ~0.45/√d_model.
  - **Two non-effects:** dropping the residual scale is noise (+0.14 %), and with Muon the larger
    init does not stack (+0.06 %).
- **Defaults unchanged** (Adam, init 0.02): the no-flag run is byte-identical by contract.

### Tests

- **`1.17.1 training dynamics: Lion, schedule-free, init`,** seven tests, 25 assertions,
  registered last:
  - **Lion, one step from a mixed-sign momentum:** every parameter moves by exactly ±lr (or not at
    all), `m` and `v` are as specified, and most parameters moved. A resume is bit-for-bit, and Adam
    differs.
  - **Schedule-free:**
    - the LR is linear in the warmup, then constant;
    - a fresh model starts at z = x = the init;
    - step 1's `z` is the bias-corrected step, `x = z` bit-for-bit (c = 1), and `g_params` holds `y`;
    - step 2 averages `x = x₁/2 + z₂/2` (c = ½);
    - `sf_finish` hands `x` back exactly once;
    - a checkpointed resume reproduces `x` bit-for-bit, and Adam differs.
  - **Learning:** in 60 steps on the embedded corpus, Lion cuts eval cross-entropy by more than 3 %
    (it measures ~4 % at LR 1e-3) and schedule-free AdamW by more than 5 %.
  - **Init:** an explicit 0.02 is the default bit-for-bit. `--init-std 0.01` gives a tok_emb RMS of
    ~0.01 and a `Wo` RMS of ~0.005; with `--no-resid-scale`, `Wo` is ~0.01.
- **Mutation run, in a scratch copy: 11 of 11 mutants killed.** The mutants are:
  - Lion: a flipped sign, `m` updated with β1, `c` computed with β2;
  - schedule-free: swapped `y` coefficients, no averaging, an off-by-one in the resume replay, no
    bias correction, a no-op `sf_finish`, a decaying LR;
  - init: the residual scale ignored, the std ignored.
- **`make smoke`:**
  - 5 new hostile cases (`--optim lion --gpu`, `--optim sf-adam --gpu`, `--init-std 0`, `--init-std 2`,
    `--init-std x`);
  - valid Lion, schedule-free (and its save → resume) and init runs;
  - the explicit-defaults identity check now also passes `--init-std 0.02 --optim adam`.
- **Suite:** x86_64 **1182/1182** (+25), aarch64/qemu **1175/1175**. Fuzz, bench, the AGNOS build,
  `cyrius fmt --check` and `cyrius lint` (0 warnings) pass.

### Verified — the no-flag path is byte-identical

- **The golden suite is byte-identical to 1.17.0's** on every training, eval and sample line.
- **One logged count differed:** in the `--gpu` run the device dispatch counter fell short (30 of 100
  Adam steps on-device), and that step fell back to the bit-exact CPU path. The run shared the
  machine with six training jobs. Rerun alone, both builds dispatch the full count (37,388 matmuls,
  100 Adam steps), the same as 1.17.0.

### Fixed

- **The docs described a 1.15.4 that was never released.** The tags go 1.15.3 → 1.16.0 → 1.17.0, and
  the akshara 1.1.3 → 1.3.1 bump, first written up as "1.15.4", shipped inside 1.16.0 (the 1.16.0
  tag pins akshara 1.3.1; 1.15.3 pins 1.1.3).
  - **CHANGELOG:** the `[1.15.4]` entry is folded into `[1.16.0]`, under its Changed section.
  - **The other references:** `docs/development/state.md`, `docs/benchmarks.md`,
    `docs/audit/2026-11-09-audit.md`, the `cyrius.cyml` comment and the `src/train.cyr` comment now
    say 1.16.0.

## [1.17.0] - 2026-11-09

Training dynamics (#1), first rung: **Muon beats tuned Adam by 4.6 % held-out bits/byte** at 52 K
params on 3 of 3 seeds (X046), the first win in the training-science lanes. The LR, warmup, clip and
seed become flags (X045 tunes the Adam baseline with them). Everything is additive: the no-flag run is
byte-identical to 1.16.0, and passing the defaults explicitly reproduces it bit-for-bit.

### Added

- **`--optim muon`** (Jordan et al. 2024; RMS-matched scaling of Liu et al. 2025).
  - **The update:** Nesterov momentum (0.95), orthogonalized by a 5-step quintic Newton–Schulz
    iteration, coefficients (3.4445, −4.7750, 2.0315), and scaled by 0.2·√max(rows, cols). That
    scale gives the update a typical Adam update's RMS, so one LR schedule drives both groups.
  - **Which parameters:** the six hidden matrices of each block (Wq, Wk, Wv, Wo, Wfc, Wproj; 18 at
    the default config). The tied embedding/head, LayerNorm parameters, biases, the diffusion mask
    embedding and the MTP heads stay on Adam, as in the reference.
  - **Checkpoints unchanged:** Muon's momentum lives in those entries' Adam `m` slots, and their `v`
    slots stay 0. A resume with the same flag continues bit-for-bit.
  - **Limits:** dense MHA/GQA blocks only (no `mla`/`lin`/`ssm`, `--experts`, `--attn-every` or
    `--ternary`), on the CPU only (not with `--gpu`). Each exits 1 with a message.
  - **Code:** `muon_init`, `muon_ns5` (on rosnet's `linear_fwd`, in the wide orientation, so
    NS5(Uᵀ) = NS5(U)ᵀ bit-for-bit) and `_muon_adam_step` (`src/model.cyr`).
    `model_adam_step` is unchanged when the flag is off.
- **`--lr F`, `--min-lr F`, `--warmup N`, `--clip F` (`0` = off), `--seed N`.** These are the frozen
  `CFG_*` knobs, now flag-overridable.
  - **Decimals parse exactly:** `_af` reads a decimal strictly (≤ 15 significant digits,
    |exponent| ≤ 22) as one correctly rounded `m / 10^k`. So `--lr 3e-3` and `--lr 0.003` are the
    same bits as `CFG_LR`.
  - **Validation:** `--lr` in (0, 1], `--min-lr` ≤ `--lr`, `--warmup` and `--seed` ≥ 0. Anything
    else exits 1 with usage.
  - **`--seed` is for a fresh model:** under `--load` it is ignored with a note, and the checkpoint's
    RNG state wins.
  - **Banner:** a `train:` line prints when any of them is given. A resume needs the same values to
    continue bit-for-bit, as `--steps` already did.

### Experiments (`docs/development/experiments.md`)

The X021 protocol: `--corpus c4-24-trainA --bpe 256 --steps 4000`, held-out bits/byte on
`c4-24-heldB`.

- **X045, the Adam baseline is tuned.**
  - **LR:** 3e-3, the default, beats 1e-3 (+4.6 %), 6e-3 (+1.2 %) and 1e-2 (+1.2 %).
  - **Warmup and the LR floor:** warmup 400 is noise, and a lower floor is slightly worse.
  - **Clip:** off is −0.42 % on 3 of 3 seeds. The 1.0 clip is active almost every step.
- **X046, Muon at `--lr 1e-2`:**
  - **Held-out:** 2.70234 / 2.69105 / 2.71547, against Adam's 2.83681 / 2.82608 / 2.83581.
    That is **−4.59 %** paired, and −4.19 % against Adam with the clip off.
  - **Not an LR effect:** at Adam's own LR, 3e-3, Muon is still 3.0 % better.
  - **Not a compute effect:** Muon's step is 22 % slower, but Adam given 22.5 % more steps is still
    3.26 % behind.
  - **The ablation:** without the Newton–Schulz orthogonalization, at the same update RMS, it is
    11–15 % worse than Muon at the same LR.
- **The defaults stay Adam with the clip at 1.0.** The no-flag run is byte-identical by contract.

### Tests

- **`1.17.0 training dynamics: Muon`,** six tests, 18 assertions, registered last:
  - **Newton–Schulz:** it keeps each singular direction, brings a 20:1 singular spread into
    [0.6, 1.25] and keeps the rows orthogonal. NS5(Uᵀ) = NS5(U)ᵀ bit-for-bit, and a zero update
    stays zero.
  - **The mask:** it covers exactly NL·(2C² + 2C·Ckv + 2C·F) entries, and an `ssm` model is refused.
  - **One step:**
    - every non-Muon entry gets the exact Adam update, bit-for-bit;
    - Muon's `m` holds `g` and its `v` stays 0;
    - every matrix's update has an RMS in [0.1, 0.3]·lr.
  - **Resume:** train(24) equals train(9) → checkpoint → re-armed Muon → train(24), bit-for-bit, and
    Adam's run differs.
  - **Learning:** Muon cuts the embedded corpus's eval cross-entropy by more than 5 % in 60 steps.
- **Mutation run, in a scratch copy: 8 of 8 mutants killed.** The mutants are:
  - a wrong Newton–Schulz coefficient, and zero iterations;
  - Adam ignoring the mask, and a mask missing Wproj;
  - no 0.2 RMS factor, and momentum not stored;
  - a tall matrix not transposed back, and no norm scaling.
- **`make smoke`:**
  - 12 new hostile cases (bad `--lr`, `--min-lr`, `--clip`, `--warmup`, `--seed`, `--optim`, and
    Muon with ssm, `--experts` or `--gpu`);
  - valid Muon and knob runs;
  - **explicit default knobs must write a checkpoint byte-identical to the no-flag run's.**
- **Suite:** x86_64 **1157/1157** (+18), aarch64/qemu **1150/1150**. Fuzz, bench, the AGNOS build,
  `cyrius fmt --check` and `cyrius lint` (0 warnings) pass.

### Performance

Muon's step is **22 % slower** at the X021 config: 66.7 ms against Adam's 54.6 ms, from 1000-step
runs (3 interleaved pairs, medians, startup subtracted). Newton–Schulz on 18 small matrices costs the
same at any batch size, and a batch of 16 × 16 tokens is small. **At matched wall time the win
holds:** Adam given 4900 steps reaches 2.79336 held-out at seed 1337, and Muon's 4000 steps are 3.26 %
better than that. Adam's step, and every run without `--optim muon`, is unchanged.

### Verified — the no-flag path is byte-identical

The golden suite, 28 runs plus the checkpoint and shard they write, is byte-identical to 1.16.0's.
The one differing line is the output path `--encode-shard` prints.

### Docs

- `experiments.md` X045 and X046, and the roadmap's #1 lane.
- `docs/sources.md`: Jordan et al. 2024 and Liu et al. 2025.
- `docs/STABILITY.md`: the knob table names the new overrides.
- `getting-started.md`, the README and `--help`.

## [1.16.0] - 2026-11-09

The training-science #3 lane's second thread: an easy-to-hard curriculum, `--curriculum N`, and its
matched experiment X044, **a null result at 52 K params**. It also moves onto **akshara 1.3.1**, which
closes the `stream_tok` issue attn11's 1.15.2 audit filed upstream. Both are byte-identical to 1.15.3
without the new flag. (No 1.15.4 was tagged: the akshara bump, first written up as one, ships here.)

### Changed

- **`[deps.akshara]` `1.1.3` → `1.3.1`.**
  - 1.2.0: `bpe_learn`'s argmax reads a per-row cache. 1.3.0: `tok_encode` merges by rank for inputs
    up to 8 KiB. akshara gates both on producing the same ids, and attn11's runs confirm it (below).
  - 1.3.1: `stream_tok` checks every chunk it reads against the installed tokenizer's vocabulary,
    and fails with `akshara: shard token id out of vocabulary -- corrupt shard` (exit 1) before
    returning any id from that chunk. That closes
    [the issue](https://github.com/MacCracken/akshara/blob/main/docs/development/issues/2026-11-09-stream-tok-unchecked-ids.md)
    filed in 1.15.2. It needs the shard's tokenizer installed before the first read, which
    `shard_open` already does.
  - **The lock:** `cyrius.lock` was regenerated. Against 1.15.3's it differs in exactly two lines,
    akshara's commit and its file hash. `deps --verify` passes 119/0, `--locked` is clean, and
    `lib/akshara.cyr` is byte-identical to akshara's `dist/akshara.cyr` at the tag.
- **`tok_ld` stays.** A corrupt shard now stops in akshara first, so `make smoke`'s out-of-vocabulary
  shard exits 1 with akshara's message instead of attn11's. attn11's check still bounds every token
  by the *model's* `g_V` on every path, streamed or not. Its comment says so now.

#### Verified — the akshara bump is byte-identical

- **The golden suite, 28 runs plus the checkpoint and shard they write, is byte-identical** to the
  1.15.3 build's: every mixer and objective, `--mtp`, `--ternary`, `--bpe 64`, `--preset`, `--gpu`,
  vision and hearing, save → resume, `--encode-shard` → `--stream-corpus`. The one differing line
  is the output path `--encode-shard` prints.
- **The BPE shard paths are identical too:** an `--encode-shard` and a `--stream-encode` BPE shard,
  a 100-step `--stream-corpus` run from the BPE shard, and the X021 protocol's 4 MB `--bpe 256`
  learn, compared through the checkpoint it writes.
- **Suite, on the akshara bump alone** (before the curriculum tests): x86_64 1117/1117,
  aarch64/qemu 1110/1110. The fuzz harness, `make smoke` and `cyrius lint` (0 warnings) pass.

#### Performance — akshara 1.3.1

Wall time of a `--steps 0 --gen-only` startup, both builds, 5 interleaved runs, medians:

| corpus, merges | 1.15.3 | akshara 1.3.1 | Δ |
|---|---:|---:|---:|
| 64 KiB, `--bpe 512` | 264 ms | 122 ms | **−54 %** (akshara's cached argmax) |
| 4 MB (`c4-24-trainA`), `--bpe 256` | 2.30 s | 2.26 s | −1.7 % (noise; the O(n) merge pass dominates) |

Training steps run no akshara code, so they are unchanged.

### Added

- **`--curriculum N`: a competence-based curriculum** (Bengio et al. 2009; Platanios et al. 2019).
  - **Order:** the window starts are cut into blocks of `ctx` starts, more when needed to keep at
    most 2²⁰ blocks. Each block is scored by unigram rarity, the mean −ln p(token) of the tokens its
    windows touch under the corpus's own frequencies, and the blocks are sorted easiest first, once.
    The sort is stable, so the order is a pure function of the corpus and `ctx`.
  - **Schedule:** at step t the sampler draws only from the easiest c(t) share,
    c(t) = min(1, sqrt(t(1 − c0²)/N + c0²)) with c0 = 0.1. From step N on it is the uniform sampler.
  - **RNG-neutral:** a pick spends the one `rng_u64` the uniform sampler draws, so init, dropout and
    every later draw match a run without the flag. Only which windows are seen changes.
  - **Resume:** the checkpoint does not store the order. `--load` with the same `--curriculum N`
    rebuilds it and continues bit-for-bit, because the schedule depends only on the restored step.
  - **Limits:** AR objective only, and an in-memory corpus only, so not `--stream-corpus`; not with
    `--gen-only`. Each of those, a negative N, a non-integer and a corpus shorter than ctx + 2
    tokens exits 1 with a message. `0` means off.
  - **Cost:** ~70 ms to build the order for the X021 protocol's 4 MB corpus (123,142 blocks). The
    order's buffers are three i64 arrays of one entry per block, at most 24 MB. The per-window pick
    is not measurable: 1000 steps on that corpus took 57.9 s with it and 58.0 s without (4
    interleaved pairs, medians).
  - **Banner:** a curriculum run prints `curriculum=rarity(ramp=N steps, blocks=… of … starts)` after
    the corpus line. Nothing new prints without the flag.

### Experiment — X044 (`docs/development/experiments.md`)

The X021 protocol: `--corpus c4-24-trainA --bpe 256 --steps 4000`, held-out bits/byte on the
disjoint `c4-24-heldB`. Seeds 1338 and 1339 and the hardest-first control are scratch builds.

| arm | held-out bits/byte vs its seed's baseline |
|---|---|
| ramp over half the run (`--curriculum 2000`), 3 seeds | −0.23 %, +0.46 %, +0.36 %; **mean +0.20 %** |
| ramp over the whole run (`--curriculum 4000`), seed 1337 | **+0.67 %** |
| hardest first, ramp 2000 (control), seed 1337 | −0.33 % |

- The baseline's own seed spread is 0.38 %, so the half-run ramp is noise.
- The whole-run ramp is worse: the hardest blocks open only as the LR decays.
- Reversing the order does not hurt, so at this scale rarity ordering carries nothing the random
  window lacks.
- The seed-1337 baseline reproduces X043's to every printed digit (2.83681 held-out).

**Decision:** the mechanism stays behind its flag, as `--mtp` did after X043. The roadmap's #3 lane is
closed and **#1, training dynamics, is next**.

### Tests

- **`1.16.0 curriculum (X044)`**, four tests, 22 assertions, registered last so no earlier test's RNG
  position moves:
  - `test_curriculum_order`:
    - the order is a permutation;
    - scores never decrease along it, and ties keep corpus order;
    - the planted rare stretch sorts last, and common text sorts first;
    - a corpus of ctx + 1 tokens is refused and leaves the sampler off.
  - `test_curriculum_schedule`:
    - step 0 opens about 10 % of the blocks, the share never shrinks, and every block is open at
      step N;
    - 500 early picks stay inside the open blocks;
    - 4,000 late picks reach every block, the short last block included.
  - `test_curriculum_rng_neutral`: a window spends exactly the uniform sampler's one draw, at three
    different steps.
  - `test_curriculum_resume`: train(24) equals train(9) → checkpoint → a rebuilt order → train(24),
    bit-for-bit. The same run without the curriculum differs, so the check is not vacuous.
- **Mutation run, in a scratch copy: 7 of 7 mutants killed.** The mutants are:
  - a descending sort, and an unstable sort;
  - a schedule that is always fully open;
  - a pick that ignores the order, and a pick with an extra RNG draw;
  - a pick without the last block's clamp;
  - negative scores.
- **`make smoke`:**
  - a valid `--curriculum 10 --steps 20` run;
  - hostile `--curriculum -1`, `--curriculum x` and `--curriculum 5 --gen-only`;
  - clean rejections of `--curriculum` with `--objective diffusion` and with `--stream-corpus`.
- **Suite:** x86_64 **1139/1139** (+22), aarch64/qemu **1132/1132**. Fuzz, bench, the AGNOS build,
  `cyrius fmt --check` and `cyrius lint` (0 warnings) pass.

### Verified — the no-flag path is byte-identical

The golden suite, 28 runs plus the checkpoint and shard they write, is byte-identical with the
curriculum off to the akshara-1.3.1 build's, and that build's to 1.15.3's.
The one differing line is the output path `--encode-shard` prints.

### Docs

- `experiments.md` X044, the roadmap's #3 lane, `docs/sources.md` (Bengio et al. 2009; Platanios et
  al. 2019), `getting-started.md`, the README and `--help`.
- **The roadmap:**
  - its "Where we are" now leads with the current state;
  - the `file_seek` item is ticked (done in 1.15.2);
  - the cmdit section's `--decode-schedule` note is marked fixed (1.15.2).

## [1.15.3] - 2026-11-09

The training step reuses GELU's tanh: rupantara 0.6.1's `ru_gelu_fwd_t`, the change 1.15.2 filed
upstream. Every training output is byte-identical; **the default fwd+bwd step is 14.2 % faster**
and `model_backward` 23.9 %.

### Changed

- **`[deps.rupantara]` `0.5.3` → `0.6.1`.**
  - 0.6.0: a model forward without attention-probability scratch, and the variable-length
    `ru_model_fwd_n`. Neither changes an output: `test_rupantara_parity` and the delegated leaf ops
    stay bit-identical.
  - 0.6.1: adds `ru_gelu_fwd_t`.
  - **The lock:** `cyrius.lock` was re-pinned with `cyrius deps`. Against 1.15.2's lock, exactly two
    lines differ, rupantara's commit and its file hash. `deps --verify` passes 119/0, `--locked` is
    clean, and the vendored bundle is byte-identical to rupantara's `dist/` at the tag.
- **The dense-MLP backward no longer recomputes GELU's tanh.**
  - **The forward caches it:** `model_forward` runs the new `gelu_fwd_t`, rupantara's
    `ru_gelu_fwd_t` on the CPU path, which also stores each element's tanh in a per-layer `LA_gt`
    cache (`T·F` f64).
  - **The backward loads it:** `model_backward`'s new `gelu_bwd_t` loads that tanh instead of
    calling `f64_tanh` again (~95 ns per element).
  - **Bit-exact:** the stored value is the one `gelu_bwd` recomputed: the same `x2 = x·x`,
    `x3 = x2·x`, `inner` and constants. `gelu_bwd` is now `gelu_bwd_t` with no cache, one loop for
    both.
  - **A per-layer `LA_gt_ok` flag says when the cache is valid.**
    - **`--gpu-tc`:** when it runs the forward on the GPU, the flag stays 0 and the backward
      recomputes, as before; the GPU backward is still tried first.
    - **`model_eval_window`:** it overwrites `LA_fc` without the tanh, so it clears the flag.
  - **The cache is optional and allocated only when it fits.** `model_gelu_cache_on` allocates it
    for a dense model (MoE experts keep their own GELU) when the required bytes leave room for it
    under the 128 MB cap.
    - **The cap is unchanged.** `model_alloc_bytes*` still count only the required buffers, so no
      config, fresh or loaded, that 1.15.2 accepted is refused.
    - **The cost:** 48 KB at the default config. Without the cache, the backward recomputes the tanh
      at the same bits.
  - **Not cached yet:** the MoE experts and the vision/hearing CNN lanes have the same structure.
    They still recompute.

### Performance — bit-identical

The A/B is the 1.15.2 tree and this one, both built on rupantara 0.6.1 (so it isolates the cache):
DCE bench binaries, run alone, 4 interleaved pairs, medians, Cezanne. The unchanged rows
(`adam_step`, kv-cached generation) moved +1.0 to +1.2 %, which gives the noise band.

| row | 1.15.2 | cached tanh | Δ |
|---|---:|---:|---:|
| `model_forward` | 1.089 ms | 1.099 ms | +0.9 % (noise; the extra store) |
| `model_backward` | 1.875 ms | 1.426 ms | **−23.9 %** |
| fwd+bwd step (default) | 3.021 ms | 2.591 ms | **−14.2 %** |
| fwd+bwd step, MQA | 2.882 ms | 2.469 ms | −14.3 % |
| fwd+bwd step, rope | 3.007 ms | 2.642 ms | −12.1 % |
| fwd+bwd, `--preset` | 47.2 ms | 42.8 ms | −9.3 % |

**21 artifacts are byte-identical to the 1.15.2 tree's**, the same runs with both binaries:
- the default run, `--steps 300 --eval` and `--bpe 64 --steps 400 --eval`;
- the mixers and objectives: MoE, MQA, MLA, rope-decoupled MLA, SSM, a lin hybrid, `--mtp 3`,
  `--ternary`, diffusion and `--preset`;
- `--vision` and `--hearing`;
- `--gpu` and `--gpu-tc` on the gfx90c, GPU dispatch counters included;
- a save → resume, with both checkpoints.

### Tests

- **1105 → 1117 assertions on x86_64, 1098 → 1110 on aarch64 (qemu).**
  - **`test_gelu_t`:** `gelu_fwd_t`'s `y` and `gelu_bwd_t`'s `dx` from the cached tanh are
    bit-identical to the recomputing pair, over a [-8, 8] sweep plus random values.
  - **`test_gelu_cache_model`:** every one of `model_backward`'s gradients is bit-identical with
    the cache valid and with it forced stale. The training forward marks every layer valid, and
    `model_eval_window` marks them stale.
  - **`test_gelu_cache_cap`:** the cache's byte count, MoE holding none, and the fit rule at the cap
    edge.
- **The 13 alloc-accounting pins add the cache when `model_init` allocated it** (`_gcache()`), so
  they stay exact.
- **The rest of the gate:** fmt and lint (0 warnings) are clean, the fuzz harness passes, and
  `cyrius doc --check` is clean.

## [1.15.2] - 2026-11-09

The P(-1) hardening, optimization and repair sweep. The full report is
[`docs/audit/2026-11-09-audit.md`](docs/audit/2026-11-09-audit.md). There is one HIGH and four
MEDIUM defects, every one reproduced against 1.15.1 before it was fixed, plus fourteen LOW items,
four grad-check gap closures, documentation and CI drift, and two speed-ups that keep every
output bit-identical. The toolchain and dependencies are unchanged from 1.15.1. **The golden suite
(28 runs plus the checkpoint and shard bytes) is byte-identical to 1.15.1**; the one difference
is a GPU work counter the decode optimization lowers.

### Security

- **HIGH — a `--stream-corpus` shard could drive an out-of-bounds gradient write.** The shard's
  token payload is not validated at open (only the header and tokenizer are), and akshara's
  `stream_tok` returns raw ids. So an id ≥ V reached `embed_bwd` as an OOB **write**, and
  `embed_fwd_n`, the CE target and `g_tok_len` read out of bounds. A poisoned byte-level shard
  trained to completion, exited 0 and sampled garbage. Every corpus token the model consumes
  (training windows, MTP targets, both eval paths) now goes through `tok_ld`, which fails closed
  on an id outside `[0, V)` and names the id and its index. This also covers `--load` +
  `--stream-corpus`.

### Fixed

- **`--mtp N --save` wrote a checkpoint that could not be loaded (−10).** The MTP aux heads are
  train-time only, but the whole `g_NP` was serialized while the loader expects the base count.
  The checkpoint now carries the base prefix of params and Adam state, and AR checkpoints are
  byte-identical.
- **`--latent-dim` on mha/gqa/lin was accepted, and the saved model was then rejected (−42).** It
  is now refused at the CLI: it applies only to `--attn-kind mla` or `ssm`, SSM hybrids included.
- **`--vision` / `--hearing` grew memory every step**: ~1.5 MiB/step that was never freed, peaking
  at 912.6 MiB RSS per run. The backward scratch is now allocated once and sized by element count,
  bringing the peak down to **~20 MiB**, with byte-identical results. An odd canvas side, which
  the stride-2 conv cannot fit, is now refused.
- **`--stream-encode` stored any byte missing from the 64 MB vocabulary prefix as id 0**, with no
  error. It now refuses the file (−74).
- **Loaded checkpoints are checked for finite payloads (−50).** Every parameter and Adam first
  moment must be finite and every second moment finite and ≥ 0. A negative `v` used to NaN the
  first step's `sqrt`.
- **A run that stops on a non-finite loss now exits 1** instead of 0. Its last completed step is
  still saved.
- **`--stream-encode` on a special file** (`/dev/zero`, a FIFO) used to stream until the disk
  filled. It is now refused (−75).
- **Integer flag values are parsed strictly.** `--steps 1e3` used to mean 13, `--steps abc` 0 and
  `--heads 4x` 4. A malformed value now exits 1 with usage, as a missing value does. Every
  well-formed value parses as before.
- **`--decode-schedule` without `--objective diffusion`** was silently ignored. It is now refused,
  as `--decode-steps` already was.
- **Cross-entropy no longer becomes +inf** when the target's probability underflows (a logit gap
  above ~745). That one case uses the exact log-sum-exp form; every other row is bit-identical.
- **Hardening:**
  - `model_fwd_row` fails closed on an out-of-range position or token, since the K/V and latent
    caches are T rows.
  - The 128 MB allocation pre-flight now counts the MTP and ternary scratch.
  - The MTP backward is gated on the AR objective.
  - `gen_diffusion` clamps a negative prompt encode.
  - `secure_write_atomic` checks its temp-name allocation.
  - `file_seek` uses the stdlib `sys_lseek`.
- **Every build is warning-free**: the three f64/int comparisons in `src/` are now explicit
  NaN-safe bit tests, and five more were fixed in the test suite.

### Performance

Both changes keep every output bit-identical. These are A/B results against 1.15.1: interleaved,
run alone, two full passes each. Details are in the audit and in `docs/benchmarks.md`.

- **KV-cached generation is 14.7 % faster** (5,796 → 6,800 tok/s), and 8–16 % faster across every
  mixer. Rows that are never sampled (prefill before the last prompt token, and re-prime after a
  context shift) only extend the caches now: they skip the last block's MLP, the final
  LayerNorm and the LM head.
- **The tied LM head's backward runs packed** (`f64v_scale` + `f64v_add` in the original order,
  one rounding per op on every target).
  - At a 652-token BPE vocabulary, a whole 40-step run is **17 % faster** (4.44 → 3.68 s).
  - At the default 25-token vocabulary, the step is −4.1 %, which is within this session's noise
    band.

### Tests

- **1066 → 1105** passing on x86_64, **1060 → 1098** on aarch64/qemu.
- **Regression tests:** six in-process tests for the fixes above, plus seven new `make smoke`
  cases. Each was **mutation-checked**: with its fix reverted in a scratch copy, the test fails
  (10 of 10 mutants killed, after one test was strengthened when its first version let a mutant
  through).
- **New finite-difference checks:**
  - a full model with dropout p = 0.3, with the masks pinned by restoring the RNG before each
    forward;
  - MTP at N = 3 (the second aux head's offsets);
  - a hybrid with MoE.

  Each also asserts that its gradients are non-zero, so it cannot pass vacuously.

### Documentation / CI

- **CI now runs `make smoke`.** It was local-only, so a tag never ran the hostile-CLI or
  corrupt-input checks.
- `SECURITY.md`, `README.md`, `CONTRIBUTING.md`, `docs/guides/getting-started.md`, `gpu.md`, the ADR
  and architecture indexes, `docs/sources.md` (seven new citations, including multi-token
  prediction, the CNN and the hearing frontend) and `docs/development/state.md` were brought back
  in line with the code.
- **All 84 undocumented public functions now have doc comments** (`cyrius doc --check` clean). The
  change is comment-only, verified by a byte-identical binary.
- `bench-history.csv` gains the 1.15.1 baseline row.
- **Filed upstream:**
  - **akshara** — `stream_tok` should range-check each refilled chunk, with a self-proving repro.
  - **rupantara** — an additive `ru_gelu_fwd_t` that returns GELU's tanh, so the backward can
    reuse it. An attn11 prototype measured the training step **−17.4 %** at identical bits.

  The files are in each repo's `docs/development/issues/`.

## [1.15.1] - 2026-11-09

A toolchain and dependency realign to the latest releases: cyrius `6.7.9` → `6.7.18`, with
`lib/` re-synced from the 6.7.18 snapshot and every git dep at its latest tag. **No change to
`src/`.** One GPU test was updated, because rosnet now runs wide attention heads on the device.

### Changed

- **Toolchain `6.7.9` → `6.7.18`** (through 6.7.10–6.7.17).
- **Vendored `lib/` re-synced from scratch** (`cyrius lib sync --full`). It byte-matches the
  6.7.18 snapshot: the same 113 files, with **sakshi 2.5.10** and **sankoch 2.8.9**. mabda 4.2.0
  and ganita 1.2.15 are unchanged, so `f64_tanh` is too. `cyrius.lock` was regenerated from
  scratch: 6 commit-pinned deps, 119 file hashes, the `cyrius 6.7.18` trailer. `cyrius deps
  --verify` passes 119/0 and `--locked` is clean. From 6.7.12–6.7.13 a moved pin is refused
  until `lib/` is re-synced, so the pin, `lib/` and the lock have to land in one commit.
- **Every git dep moved to its latest release**, each pinned to 6.7.18. The transitive pins
  agree: akshara and rupantara both declare rosnet 1.4.1, rosnet declares tyche 1.2.2, and
  hisab declares sakshi 2.5.10, the version 6.7.18 bundles.
  - **rosnet `1.2.0` → `1.4.1`.** Faster kernels that keep the same bits; rosnet's ADR 0002
    requires every optimization to keep each output's sequence of roundings, and its
    15,302-line golden dump is byte-identical throughout.
    - 1.2.2: a packed `linear_fwd` / `linear_bwd` / conv rewrite (64×768×768 `linear_fwd`:
      33.4 → 12.4 ms), plus GPU hardening: a stack overflow in `gpu_attn_core` at hd 64,
      and a shader-cache key that left out hd.
    - 1.3.0: GPU fallbacks leave the caller's outputs untouched.
    - 1.4.0: tiled GPU attention, so hd < 128 runs on the device.
    - 1.4.1: an AVX2 linear path that lowers to `vmulpd` + `vaddpd`, not a fused op, so it
      rounds exactly as SSE2. The CPU bundle now `include`s `lib/simd.cyr` itself.
  - **akshara `1.1.0` → `1.1.3`.** 1.1.2 is a hardening sweep with output bit-identical on
    valid input, and `bpe_learn` / `tok_encode` / `corpus_set` are several times faster.
    Visible behaviour changes: a second `bpe_learn` over a store that is already BPE now
    returns −4 and changes nothing (learn again after a fresh `corpus_set`), and fatal
    messages go to stderr with an `akshara:` prefix instead of to stdout through attn11's
    `puts`. No attn11 test or CLI path hits either: the suite and the smoke run pass unchanged.
  - **tyche `1.2.0` → `1.2.2`.** Every reachable state gives the same bits. The one change is
    that a written `_rng_state` of 0 now steps as 1 instead of hanging `rng_normal`; a
    checkpoint captured from a running stream is never 0.
  - **rupantara `0.5.0` → `0.5.3`.** Validation at the model entries, a KV-cache bound, and
    faster attention and embedding. Output on valid input is bit-identical, and the attn11
    parity contract is untouched.
  - **hisab `3.4.0` → `3.4.1`.** The 3.4.0 findings. `num_fft` only gains an `n < 0` → `Err`
    guard, so nothing changes at n = 256.

### Changed — tests

- **`tests/gpu_attn_bwd.cyr`: hd 32 and hd 64 are now on-device checks, and the fallback is
  checked at hd 128.** As rosnet 1.4.0's consumer note predicted, its tiled backward runs
  those two shapes on the device, so 1.9.0's two "must fall back" checks reported
  `UNEXPECTED on-device` and the suite failed. Both shapes now get the full tolerance check,
  and both match the CPU bit for bit (max diff 0) on the gfx90c, GPT-2's hd 64 included. A new
  check at hd 128, the bound set by rosnet's 7-bit shader-cache key, keeps the clean CPU
  fallback covered. The GPU guide's "very wide heads" note is updated to match.

### Checked: the 6.7.10–6.7.18 language and tool changes

- **6.7.17** makes a statement that is only a value builtin (`f64_sqrt(x);`) a compile
  error. attn11 has none: it built with no source change.
- **6.7.11–6.7.12** add `cyrlint` warnings for array overruns and write lengths. None fires:
  the lint gate passes with 0 warnings.
- `cyrius tests`, removed in 6.7.12, is not used anywhere.

### Numerics: byte-identical to 1.15.0

The 6.7.9 and 6.7.18 builds produce byte-identical output for:

- the default training run (2,000 steps and the greedy sample);
- `--hearing` (loss 1.6713 → 0.0000, held-out 1000/1000);
- `--vision` (1.3768 → 0.0012, 1000/1000);
- `--bpe 64 --steps 400 --eval`.

This is end-to-end evidence that rosnet's rewritten kernels (packed, then AVX2) keep its
same-bits rule inside attn11, not only in rosnet's own dump.

### Performance: faster across the board, from rosnet's kernels

These are A/B results against HEAD at 6.7.9. Both harnesses were DCE builds, run alone and
interleaved (two full passes, plus 5 extra `linear_fwd` samples each). The full table is in
`docs/benchmarks.md`.

- **`linear_fwd` (small T×C×F): −49 %**, a mean of 7 samples, 70,240 → 35,803 ns, with no
  overlap. That more than cancels 1.15.0's +11.5 % on this row.
- **Training step −12.8 %** (4,109 → 4,711 tok/s). **kv-cached generation −14.9 %** (4,970 →
  5,840 tok/s).
- **`--preset`: step −23.4 %** (966 → 1,262 tok/s), kv-cached generation −28.4 %, and
  uncached generation −33.1 %.
- Every attention and mixer variant is 8–21 % faster (MQA, MLA, RoPE, MoE, linear, SSM, the
  hybrids, diffusion).
- Flat, as expected, because they don't run rosnet's rewritten kernels: Adam −1.8 %, the
  attn11-local SIMD LM head (`head_fwd`) +0.4 %, the i64-add ternary matmul +2.0 %.

The gain comes from rosnet 1.2.2's packed kernels and 1.4.1's AVX2 path, at the same bits (see
Numerics). The host ran warm during this session, so compare rows within this A/B, not with
earlier releases' tables.

### Verified

- x86_64 suite **1066/1066** (+ 2/2). aarch64/qemu **1060/1060**, and `--gen-only` ok. The
  aarch64 syscall trace is identical to 1.15.0 (8 `fdatasync`, 638 `lseek`, no failing call).
- fuzz ok, with accept/reject counts identical to 1.15.0 · CLI smoke ok · `cyrius fmt --check`
  clean · lint 0 warnings.
- GPU suite **12/12** ran on the device (gfx90c). attn-bwd now dispatches 9 cores on the device
  instead of 7, because hd 32 and hd 64 no longer fall back.
- `--agnos` builds of `src/main.cyr`, `tests/attn11.tcyr` and `programs/gpumm.cyr` succeed, and
  the result is a static ELF64.
- **The DCE release grew 1,128,280 → 1,346,592 B (+218 KB).** Not a gate. Most of the source
  growth is hisab 3.4.1 (+1.0 MB of source, x86-only): the non-DCE x86 build grew +611 KB, the
  aarch64 build, which does not include hisab, only +90 KB. The DCE share was not broken down.
  The `large static data` advisory no longer prints.
- While `make gpu-test` was running, one build failed once with `cannot hash lib/hisab.cyr …
  (errno 2)`. A re-run passed, and the failure did not come back. The likely cause is the
  editor's cyrius LSP re-resolving deps after a file edit, at the same moment as the build.
  That is environmental, not attn11's.

## [1.15.0] - 2026-11-09

A toolchain and dependency realign onto the cyrius 6.7 series: `6.6.20` → `6.7.9`, with `lib/`
and every dep moved to the version 6.7.9 bundles or pins. **No source change was needed**, and
the default training run is **byte-identical** to 1.14.4.

### Changed

- **Toolchain `6.6.20` → `6.7.9`** (through 6.7.0–6.7.8).
- **Vendored `lib/` re-synced from scratch** (`cyrius lib sync --full`). It byte-matches the 6.7.9
  snapshot: the same 113 files, now bundling **mabda 4.2.0**, **sakshi 2.5.8**, **sankoch 2.8.3**
  and **ganita 1.2.15** (version line only; `f64_tanh`/`f64_pow` are unchanged). `cyrius.lock` was
  regenerated from scratch: 6 commit-pinned deps, 119 file hashes, the `cyrius 6.7.9` trailer.
  `cyrius deps --verify` passes 119/0, and 6.7.6's `cyrius deps --locked` reports that `lib/` and
  the lock are exactly what the tags resolve to.
- **Every git dep moved to its 6.7.9-built release.** These are the only tags whose own
  `cyrius.cyml` pins 6.7.9: **akshara `1.0.4` → `1.1.0`**, **tyche `1.1.1` → `1.2.0`**,
  **rosnet `1.1.3` → `1.2.0`**, **rupantara `0.4.4` → `0.5.0`**, **hisab `3.3.7` → `3.4.0`**.
  Each is a realign with no source or value change: tyche's stream dump, rosnet's 7,462-value
  dump and akshara's 2,192-value dump are byte-identical across the move, and rupantara's
  bundle changes only its version line and constant. The transitive pins agree: akshara and
  rupantara both declare rosnet 1.2.0, and rosnet declares tyche 1.2.0. hisab 3.4.0 retires
  27 public names in favour of `_checked` Result forms. attn11 calls none of them, and
  `num_fft`, the one function the hearing lane uses, has the same body as in 3.3.7.
- **mabda stays the bundled stdlib leaf** (since 1.14.4), now 4.2.0, byte-identical to the
  4.2.0 tag's `dist/mabda.cyr`. 4.2.0 makes eleven colour names (`F64_0`, `F64_1`, `F64_255`,
  `F64_LUM_*`, …) f64 `const`s, so a same-name `var` would now fail to compile. attn11 declares
  none of them.

### Checked: the 6.7.x language changes

Every 6.7.x change the siblings flagged was scanned for in attn11's own sources (`src/`,
`tests/`, `programs/`), with comments and strings stripped. The scan patterns were first
confirmed to catch a planted example of each hazard and to ignore `!=`, binary minus, comments
and strings. **No hits in any category:**

- the newly reserved `trait`, `const`, `true`, `false`, `do`, `dyn` as identifiers;
- a lone `!x`. Since 6.7.3 `!` is a real operator; before that, `!x` compiled silently as `x`,
  so any such site would change behaviour;
- unary `-` or `~` on a name or constant, which binds tighter from 6.7.9. attn11 writes
  `(0 - N)`, per CLAUDE.md;
- typed `*T` pointers, whose stepping changed in 6.7.8–6.7.9, and `f32`, which 6.7.6 rounds
  on every write.

`cyrius tests`, deprecated in 6.7.6 and removed in 6.7.12, is not used anywhere. CI, the
Makefile and the docs use bare `cyrius test`, which still runs the suite.

### Numerics: byte-identical to 1.14.4

The 6.6.20 and 6.7.9 builds of the same source produce byte-identical output for:

- the default training run (2,000 steps and the greedy sample);
- `--hearing`, the full proof (loss 1.6713 → 0.0000, held-out 1000/1000);
- `--vision`;
- `--bpe 64 --steps 400 --eval`.

This is the drift-free move 1.14.4 was not. 6.7.9's stdlib changes nothing attn11 computes with
(ganita 1.2.15 changes only its version line), and the codegen produced no visible drift on
these paths.

### Performance: end-to-end flat, one small-shape kernel slower

These are A/B results against HEAD at 6.6.20. Both harnesses were DCE builds, run alone and
interleaved. The full table is in `docs/benchmarks.md`.

- Every end-to-end path is within the ~5 % run-to-run spread or better: fwd+bwd step −1.9 %,
  kv-cached generation −4.9 %, `--preset` step −3.8 %, `head_fwd` −1.4 %, Adam −5.9 %.
- **The one consistent regression is the small-shape `linear_fwd` microbenchmark: +11.5 %**
  (mean of 7 samples per build, no overlap: 60.2–62.6 µs vs 66.4–70.5 µs). The SIMD-f64
  ternary matmul, which runs the same kernel, shows the same. The source is unchanged, so this
  is codegen or binary layout under 6.7.9, and rosnet's own 6.7.9 bench measured 0–5 % faster.
  It does not reach the larger matmul or the training step, so it is recorded, not chased.

### Verified

- x86_64 suite **1066/1066** (+ 2/2). aarch64/qemu **1060/1060**, and `--gen-only` ok. The
  aarch64 syscall trace matches 1.14.4 (8 `fdatasync`, 638 `lseek`, no failing call).
- fuzz ok, with accept/reject counts identical to 1.14.4 · CLI smoke ok · `cyrius fmt --check`
  clean · lint 0 warnings · DCE release build is a static ELF (1,128,280 B, +3,352 B).
- GPU suite **12/12** ran on the device (gfx90c), with no mismatches.
- `--agnos` builds of `src/main.cyr`, `tests/attn11.tcyr` and `programs/gpumm.cyr` succeed, and
  the result is a static ELF64.
- Unchanged and still harmless: `cyrius deps` warns about sakshi, because hisab 3.4.0 declares
  `[deps.sakshi]` 2.5.8, the same version 6.7.9 bundles. The `large static data` advisory comes
  from the bundled GPU scratch buffers, as before.
- Still open upstream: the ganita `f64_tanh` cost
  (`ganita/docs/development/issues/2026-11-09-tanh-cost-on-gelu-consumers.md`). ganita 1.2.15
  did not change its source.

## [1.14.4] - 2026-11-09

A toolchain and dependency realign: cyrius `6.6.2` → `6.6.20`, with `lib/` and every dep
moved to the version 6.6.20 bundles or pins. Two source fixes, both forced by the bump.

### Changed

- **Toolchain `6.6.2` → `6.6.20`** (through 6.6.3–6.6.19).
- **Vendored `lib/` re-synced from scratch** (`cyrius lib sync --full`). It byte-matches the
  6.6.20 snapshot (113 files) plus the five git-dep bundles. The leftover `agnosys`,
  `samvada` and `chitra` bundles are gone, since no 6.6.20 snapshot or dep provides them.
  `cyrius.lock` was regenerated from scratch: 6 commit-pinned deps, 119 file hashes, and
  the `cyrius 6.6.20` line. `cyrius deps --verify` passes 119/0.
- **Every git dep moved to its 6.6.20-built release.** These are the tags whose own
  `cyrius.cyml` pins exactly 6.6.20: **akshara `1.0.2` → `1.0.4`**, **tyche `1.0.1` →
  `1.1.1`**, **rosnet `1.1.2` → `1.1.3`**, **rupantara `0.4.2` → `0.4.4`**, and **hisab
  `2.11.2` → `3.3.7`**. The vendored headers confirm each version.
- **mabda now comes from the bundled stdlib, not a git dep.** The 6.6.20 snapshot already
  folds mabda **4.1.7** as `lib/mabda.cyr`, byte-identical to the 4.1.7 tag's
  `dist/mabda.cyr`. With both present, `cyrius deps` refused to overwrite the stdlib leaf
  ("declare it in [deps] stdlib OR depend on the package, not both"). It also pulled
  mabda's own git deps (samvada, chitra, sakshi) for nothing. `[deps.mabda]` is removed and
  `"mabda"` is added to `[deps] stdlib`. rosnet 1.1.3's `dist/rosnet-gpu.cyr` now
  `include`s `lib/mabda.cyr` itself. From here on, mabda versions follow the toolchain pin.
- **rupantara's `path = "../rupantara"` override is removed.** It was left over from the
  re-fold. It built from whatever the sibling checkout held, which today is rupantara
  0.5.3 (pinned to cyrius 6.7.18), so the declared tag was never what got built locally.
  The git tag is now the only source, and the local build matches CI.

### Fixed

- **aarch64: checkpoint saves and shard writes failed under cyrius ≥ 6.6.5.**
  `_fdatasync` (`src/fileio.cyr`) set the aarch64 syscall number by hand (`n = 83`). From
  6.6.5 on, a raw x86-numbered `83` is translated as `mkdir`, so on aarch64 it ran
  `mkdirat(AT_FDCWD, fd, …)` and got EFAULT. Every `secure_write_atomic` and shard write
  then returned −2. This was confirmed under `qemu-aarch64 -strace` at 6.6.20 before the
  fix: two `mkdirat(…) = -1 errno=14`, and the suite aborted in the streaming-shard section.
  The non-agnos path now calls the stdlib `sys_fdatasync(fd)`, and agnos keeps
  `sys_sync()`. After the fix the trace shows `fdatasync(3) = 0` and the aarch64 suite
  passes **1060/1060**. This was the ⛔ item in the roadmap's "Moving the cyrius pin to
  6.6.5" checklist. `file_seek`'s raw aarch64 `62` still traces as a correct `lseek` at
  6.6.20, so its optional `sys_lseek` cleanup is not part of this release.
- **Hearing lane: `num_fft`'s result is now checked.** In hisab 3.0.0, `num_fft` returns a
  `#must_use` Result: `Ok(0)`, or `Err(HSB_ERR_INVALID_INPUT)` for a length that is not a
  power of 2. `hear_features` used to discard it, which the compiler flagged. It now binds
  both halves and calls `result_unwrap`, which aborts on `Err`. `HEAR_W` = 256, so `Err`
  cannot happen today. If `HEAR_W` is ever changed to a non-power of 2, the run aborts
  instead of passing untransformed frames to the CNN.

- **CI: the aarch64 lane failed at its `apt-get` step.** On the newer `ubuntu-latest` image,
  `qemu-user-static` is only a virtual package, provided by `qemu-user-binfmt*`, so
  `apt-get install -y qemu-user-static` exited 100 with "has no installation candidate" before
  anything was built. The lane now installs `qemu-user`, which exists on both the old and the new
  images, prints `qemu-aarch64 --version`, and runs `qemu-aarch64` instead of
  `qemu-aarch64-static`. That is the same binary name `make aarch64` already used. No binfmt is
  needed, because qemu is called explicitly. Verified locally: the suite (1060/1060) and the
  `--gen-only` smoke pass under `qemu-aarch64`, and every locked dep tag resolves on GitHub at
  its pinned commit. The fix itself is only proven once the runner runs it.

### Numerics: the default run is not byte-identical to 6.6.2

The default training run matches the 6.6.2 build byte for byte through step 1000. After
that the loss differs in the 4th–5th decimal (step 2000: `0.13821` → `0.13808`), and both
runs keep descending. Two sources were found, by comparing three builds (6.6.2 · 6.6.20 ·
6.6.20 with tyche set back to 1.0.1), which produced three different trajectories:

- **tyche 1.1.0's portable-log `rng_normal`.** It changes 0.011 % of x86_64 normal draws by
  1–3 ulp, which reaches weight init. This was isolated: changing only the tyche version
  changes the trajectory.
- **The stdlib ganita refold, 1.2.4 → 1.2.14.** It rewrote `f64_tanh` (the old sinh/cosh
  ratio became an `expm1` form; used by the GELU forward and backward) and `f64_pow`
  (the square-and-multiply loop was removed; used by Adam's bias correction). This one
  was found by diffing the source and confirmed with a probe: in the same 6.6.20 build,
  the new `f64_tanh` returns different bits from the 1.2.4 formula on 62 % of 2 M inputs
  on [−3, 3]. The toolchain resets stdlib leaves to the pinned snapshot on every build, so
  the whole run could not be rebuilt on the old ganita, and some of the drift could still
  come from codegen.

The hearing lane's features also move in their last bits, because hisab 3.3.7 reseeds
`num_fft` twiddles from n = 256 upward. None of this touches gradient correctness: every
FD grad-check passes unchanged. Resume determinism is still bit-for-bit (plain, dropout,
GQA, BPE and streamed).

### Performance: generation is slower at the default scale

These are A/B results against HEAD rebuilt at 6.6.2. Both harnesses were DCE builds, run
alone and interleaved. The full table is in `docs/benchmarks.md`.

- **Flat or faster** (the matmul-bound kernels): `linear_fwd` −1.2 %, `head_fwd` 0.0 %,
  Adam −1.8 %, ternary i64-add mm −4.6 %.
- **Slower at the default scale:** fwd+bwd step +4.4 % (training 4 734 → 4 532 tok/s),
  kv-cached generation **+25 %** (5 482 vs 6 858 tok/s), uncached generation **+22.5 %**.
- **Slower at `--preset`, but much less:** step +2.9 %, kv-cached generation +1.9 %.

So the slowdown is a fixed cost per element, not in the matmul. The measured contributor is
ganita 1.2.14's `f64_tanh`, which runs at ~91–95 ns/op against ~46–48 ns/op for 1.2.4's body
(~1.9×), mostly its `_gn_expm1` call (~70 ns, against ~15 ns for an `f64_exp` builtin). It
accounts for ~17 µs of the ~36 µs added per generated token. The rest was not attributed.
This is not patched locally: tanh belongs to ganita, and a local fast path would break the
attn11 ↔ rupantara GELU parity contract. It is **filed upstream** as
`ganita/docs/development/issues/2026-11-09-tanh-cost-on-gelu-consumers.md`, with a repro.

### Verified

- x86_64 suite **1066/1066** (+ 2/2). aarch64/qemu **1060/1060** (the 6 hearing checks are
  x86-only).
- fuzz ok · CLI smoke ok · `cyrius fmt --check` clean · lint 0 warnings · DCE release build
  is a static ELF (1,124,928 B).
- GPU suite **12/12** ran on the device (gfx90c), bit-exact or within tolerance.
- `--agnos` builds of `src/main.cyr`, `tests/attn11.tcyr` and `programs/gpumm.cyr` succeed.
- New advisory: `large static data (~136 KB)`. It comes from function-local SPIR-V scratch
  buffers in the bundled mabda and in rosnet-gpu, not from attn11 code. 6.6.9/6.6.10 changed
  how statics are counted.
- Known upstream wart: hisab 3.3.7 declares `[deps.sakshi]` 2.5.7, the same version the
  6.6.20 snapshot bundles. `cyrius deps` warns and keeps the snapshot copy, so nothing
  drifts.

## [1.14.3] - 2026-09-11

### Changed

- **Toolchain `6.5.27` → `6.6.2`.** No source change; the value form needed none.
  Build, tests, and any bench/fuzz/distlib target the repo ships re-verified at the new pin.


## [1.14.2] — 2026-08-18

### Changed

- **Cyrius pin `6.4.72` -> `6.5.27`** (2026-08-17, ecosystem-wide ML/AI-arc realign ahead of
  the arc reopening). `cyrius lib sync --full` re-vendored the whole version-matched stdlib
  snapshot, clearing the toolchain-drift and `./lib/ shadows version-pinned` warnings.
  Suite **1066/1066**, identical to the pre-bump baseline; every FD grad-check unchanged (vision 23/23, hearing 23/23). `--agnos` builds re-verified for `src/main.cyr`, `tests/attn11.tcyr` and `programs/gpumm.cyr`.

- **Dependency set brought current — all six: `akshara` 0.1.0 -> 1.0.2, `tyche` 0.1.1 -> 1.0.1,
  `rosnet` 1.1.0 -> 1.1.1, `rupantara` 0.4.1 -> 0.4.2, `mabda` 4.0.7 -> 4.0.9,
  `hisab` 2.6.8 -> 2.11.1.** attn11 is the deepest consumer in the arc, so it moves last: three of
  these (tyche, rosnet, akshara) froze their public surfaces at 1.0 in early July and no consumer
  had left the pre-1.0 tags until this sweep. **`hisab` is the one worth watching — four minors in
  one step**, and the hearing lane consumes its `num_fft` for the Hann STFT; the 23/23 hearing
  FD grad-check and the tone→band frontend gate both pass unchanged at 2.11.1, which is the real
  evidence the jump is safe. `rupantara` is a `path` override, so its declared tag had never been
  exercised locally — CI is the first honest build of that edge. Verified every bump took rather
  than merely built: vendored headers confirmed at tyche `1.0.1`, rosnet `1.1.1`, akshara `1.0.2`,
  rupantara `0.4.2`, mabda `4.0.9`, hisab `2.11.1`. Suite **1066/1066** and all three `--agnos`
  targets still build clean.

### Changed

- **mabda `3.4.1` → `4.0.7`** — 3.4.1 does not compile on cycc ≥ **6.5.1**, on *either*
  target. Its `gpu_texture_create_cube` dispatched a 4-arg backend filler through
  `fncall5` (which passes `fp` + 5 args); the surplus argument was zero-filled and
  ignored by the callee, so it was latent until 6.5.1 escalated a wrong argument count
  from a warning to a hard error. mabda corrected it to `fncall4` in **4.0.2**; 4.0.7 is
  the head of that line.

  attn11 never calls the symbol — but a dep's `modules` are auto-prepended on every
  target and must type-check, which is precisely why this bit the **agnos** build where
  the entire mabda bundle is dead code. Nothing was edited in `lib/`; it is materialized
  from `[deps]` by `cyrius deps`.

  The 3.x → 4.x major is safe here. 4.0.0 **adds** a native NVIDIA backend, and
  4.0.0 / 4.0.1 / 4.0.2 each state no public-API signature change. 4.0.1's deprecation is
  AMD-on-**wgpu** (warn-and-allow, with a `MABDA_AMD_WGPU_STRICT` opt-in), and its
  breaking note applies to consumers that **vendor** `deps/wgpu_main.c`. attn11 does
  neither: the `--gpu` path rides `BACKEND_KIND_AMD`, the native amdgpu DRM route.
  Builds clean for host and `--agnos`; suite **1066 passed, 0 failed**. The live `--gpu`
  path is unchanged but was not re-run — it needs AMD iron.

## [1.14.1] — 2026-07-23

**AGNOS GPU offload (the 1.54.x GPU crown / C6): attn11's `qlinear_fwd` forward projection runs on the AMD
gfx90c shader cores — the THIRD crown consumer** (after rupantara/f64/`#83` and tentib/integer/`#82`).
Additive: the default CPU forward and the attn11↔rupantara parity contract are unchanged; the offload fires
only under `g_gpu==1` on the AGNOS target, for the bit-exact regime.

### Added / Changed
- **`src/ops.cyr` `qlinear_fwd` — AGNOS GPU branch.** When `g_gpu==1` on AGNOS, a **bias-free K≤8** projection
  now routes to rupantara's `linear_fwd_gpu` (`#83`, gpu_dispatch_f64) — the gfx90c shader cores — instead of
  the CPU `linear_fwd`. Self-falls-back to CPU for bias / K>8 (which the single-k-tile offload can't take
  bit-exactly), mirroring the mabda `gpu_matmul_fwd` hook's fallback. **Bit-identical** to CPU `linear_fwd`:
  both `#83` (unfused `v_mul_f64`+`v_add_f64`) and rosnet `linear_fwd` (SSE2 `mulpd+addpd`, no f64 hardware
  FMA) round identically, and K≤8 is a single k-tile. attn11 already deps on rupantara (path), so
  `linear_fwd_gpu` is reachable via the flat namespace — no new dependency.
- **`programs/gpumm.cyr` — the crown proof.** Runs a real bias-free projection (8×8×32) three ways — CPU
  `linear_fwd`, direct `linear_fwd_gpu`, and attn11's `qlinear_fwd` hook (`g_gpu=1` on AGNOS) — and
  byte-compares. Exit: **95** = all three byte-identical AND all 4 tiles on the GPU (crown: attn11's own hook
  ran a projection on gfx90c); **96** = identical, 0 GPU tiles (host/QEMU — tiling proven, hook on CPU);
  **90/91** = mismatch (direct / hook).

### Verified
- attn11 (main + the proof) builds `--agnos`; the auto-prepended mabda/rosnet-gpu bundles compile as dead code
  (the `#ifdef CYRIUS_TARGET_AGNOS var SYS_IOCTL` stub), and every `gpu_*` CALL stays `#ifndef`-guarded except
  the new bit-exact AGNOS branch.
- **Host proof exits 96** (2026-07-23): the direct `linear_fwd_gpu` tiling AND the `qlinear_fwd` hook are both
  byte-for-byte equal to the production `linear_fwd`.
- **CROWN PROVEN ON IRON** (2026-07-23): `run /bin/gpuattn` → **`exit 95`** on archaemenid — CPU == direct ==
  hook byte-identical AND all 4 tiles on the GPU, so attn11's own `qlinear_fwd` routed a real projection to the
  gfx90c shader cores via `#83`, bit-identical vs CPU. This is the THIRD (and final) consumer of the AGNOS
  1.54.x GPU crown (C6), after rupantara (f64) and tentib (integer). Tracked in agnosticos
  `iron-nuc-zen-log.md#tracker-156x-ml-crown-attn11`.

## [1.14.0] — 2026-07-07

### Added — the HEARING lane (the modality-axis "hearing proof-of-life")
- **`src/hearing.cyr` + `--hearing`** — the plan's reduction made literal (AST):
  a mel-spectrogram IS an image. The STFT is sized **16 frames × 16 mel bands =
  the vision lane's 16×16 canvas**, so the CNN + assembled FD-gated backward +
  train/eval gates are the vision pattern verbatim, applied to sound.
  **PROOF PASSED: loss 1.6713 → 0.0000, held-out 1000/1000** (600 steps, B=32,
  seed 1337) — the same gate class as the sight proof.
- **The fixed frontend** (not trained — no backprop through it): Hann-windowed
  STFT via **hisab `num_fft`** (new `[deps.hisab]` 2.6.8; collision-checked vs
  the full attn11 surface + stdlib, `comm -12` empty) → magnitude → a 16-band
  triangular **mel filterbank** (centers equally spaced in `m(f) = ln(1+f/700)`
  over 100–3800 Hz at the nominal 8 kHz rate) → `ln(1+e)` compression.
- **Synthetic sovereign audio set** (no downloads; tyche-jittered): 4
  keyword-spotting-like classes with genuine time-frequency structure — rising
  chirp, falling chirp, two-tone "syllable pair" (gap-segmented), harmonic stack
  (vowel-like); jittered frequency/amplitude/phase + gaussian noise.
- **`--hearing-fd`** — the end-to-end assembled-backward FD gate (23/23 within
  1e-5; driven with random feature maps — the frontend contributes no gradient).
- **Suite 1060 → 1066**: frontend sanity (a pure tone at band j's center lands
  in band j — STFT+mel gated without gradients, ×3 bands) + the FD gate + a
  full-frontend micro-train (loss descends, held-out ≫ chance).
- Fixed during bring-up: `_hear_synth` wrote the waveform buffer before
  `hear_front_init` allocated it (use-before-init on the first batch item).

### Changed — CI fixes (post-cut, pre-tag)
- **The hearing lane is x86-only for now**: `f64_sin`/`f64_cos` are x86 builtins
  with **no aarch64 polyfill** (cyrius gap — filed
  [`issues/2026-07-07-cyrius-aarch64-trig-polyfill.md`](docs/development/issues/2026-07-07-cyrius-aarch64-trig-polyfill.md));
  hisab's `num_fft` twiddles use them too, and dep modules auto-prepend on every
  matching target, so the gate is two-part: `[deps.hisab] target = "x86_64"`
  (dep never resolves on aarch64) + `#ifndef CYRIUS_ARCH_AARCH64` around the
  includes / CLI flags / suite registrations. aarch64 + agnos cross-builds
  verified OK; the hearing suite group is skipped on aarch64 (the cyrius
  SIMD-XFAIL pattern) until the polyfill lands.
- **Cyrius pin 6.2.29 → 6.4.14** (`cyrius lib sync --full`): the dep `target`
  key is a v6.3.1 feature and CI installs the pin. Local builds had already been
  running cycc 6.4.14 (drift warn-only), so the suite had de-facto validated the
  migration; re-verified 1066/1066 at the pin after the sync.
- `src/hearing.cyr` formatted (`cyrius fmt` — the CI fmt gate); all src/tests
  files re-checked clean.

## [1.13.0] — 2026-07-05

### Added — the VISION lane (the modality-axis "sight proof-of-life")
- **`src/vision.cyr` + `--vision`** — a small CNN classifier assembled from
  FD-gated primitives: **rosnet 1.1.0 `conv2d`** (fwd+bwd, NCHW, strided-conv
  downsampling — no pooling needed) + the existing `gelu` / `softmax_xent`
  ops + a local Adam + global-norm grad clip. Trained on a **synthetic,
  fully-sovereign shape set** (4 classes — square/plus/X/stripes — jittered
  + gaussian-noised, deterministic via tyche; no downloads, no fixtures).
  **PROOF PASS: loss 1.377 → 0.0012, held-out accuracy 1000/1000** (16×16,
  5,348 params, 600 steps, ~47 s). The exact sibling of attn11's first
  char-LM loss curve, on pixels — per
  `agnosticos planning/multimodal-substrate.md` § Sight.
- **`--vision-fd`** + suite gates (`tests/attn11.tcyr` 1049→**1060**): the
  assembled end-to-end backward carries its own central-difference gate
  (23/23 within 1e-5 — fwd/bwd chain: xent → linear_bwd → gelu_bwd →
  conv2d_bwd ×2), plus a micro-train gate (G=12, loss descends + held-out
  well above chance).
- **`[deps.rosnet]` 0.2.0 → 1.1.0** — the frozen 1.0 surface attn11 already
  exercised (code-identical) + conv2d/conv1d; full suite green on the new pin
  before the lane landed.

### Porting gotcha (recorded)
- **`rng_u64() % n` goes NEGATIVE on negative draws** (Cyrius i64 remainder)
  — produced negative class labels → out-of-bounds prob reads (intermittent
  `inf` loss) and mislabeled shapes (chance-level accuracy) while the FD gate
  still PASSED (consistent fwd/bwd garbage differentiates consistently).
  Mask first: `(rng_u64() & 0x7FFFFFFFFFFFFFFF) % n` (tarka's convention).

### Added
- **`test_rupantara_parity` — whole-forward parity vs rupantara** (grad-check
  suite). Proves rupantara's composition forward `ru_model_fwd` (embed → pre-norm
  blocks → final LN → weight-tied head) is **bit-identical** to attn11's own
  `model_forward` on the SAME `g_params`, in one binary (attn11 links
  `lib/rupantara.cyr`) — a strict `diffs==0` bit compare + maxrel, no offline dump.
  4 configs (MHA dense ±bias, GQA `nkv<nh`, MQA `nkv=1`, 1–3 blocks) all
  `maxrel=0.000000000`. Extends the re-fold beyond the delegated leaf ops:
  rupantara's *whole* forward now matches attn11's, cross-validating the ops attn11
  does not itself delegate. Suite total 1049 → **1057**.

## [1.12.0] — 2026-07-02

**Re-fold — consume the extracted `rupantara` forward lib (single source of truth).**

### Changed
- **Re-fold: consume `rupantara` 0.3.0 for the CPU leaf forward ops** (single source
  of truth; kills the CPU-forward divergence with the extracted lib). Added
  `[deps.rupantara]` (git + `tag = "0.3.0"`; local `path = "../rupantara"` override
  for dev, git+tag for CI) + `include "lib/rupantara.cyr"` (in `src/main.cyr` and the
  three test entries), and
  routed three leaf-op CPU bodies to rupantara: `ln_fwd` → `ru_ln_fwd`,
  `gelu_fwd` → `ru_gelu_fwd`, and `attn_core_fwd` (causal, `g_bidir==0`) →
  `ru_attn_core_fwd`. The GPU (`--gpu`/`--gpu-tc`) and bidirectional-diffusion
  (`g_bidir==1`) branches, the backward, and its own (larger, fwd+bwd)
  `attn_arena_size` stay attn11-local. **No behavior change** — the full
  grad-check suite is **1049 passed, 0 failed** in one binary with the delegation
  (the live parity proof; no offline compare). Composition/embed/head + row/MLA/
  SSM/MoE/MTP CPU paths are *not* delegated (rupantara has no peer / incompatible
  signatures) and remain attn11-local by design. See
  `docs/development/rupantara-refold.md`.

## [1.11.1] - 2026-06-22

**RL de-featured — REINFORCE migrated to the `tarka` repo (closes the M1 arc).** attn11
reverts to a **pure supervised (SFT) + masked-diffusion training reference**; reinforcement
learning now lives in [tarka](https://github.com/MacCracken/tarka) (the RL/reasoning
counterpoint), where REINFORCE is re-expressed on the `rosnet` tensor lib. This completes
the rosnet/tyche/akshara/tarka split — each repo carries one clean thesis.

### Removed
- **The `--objective rl` and `--rl-target` CLI flags** and the entire REINFORCE training
  path: `rl_prompt` / `rl_rollout` / `rl_reward` / `rl_train` / `rl_eval` and the
  `RL_BETA` / `g_rl_baseline` / `g_rl_target` state (`src/train.cyr`); the `g_rl` /
  `g_reinforce_scale` advantage gate in `model_backward` (`src/model.cyr`); the M17 CLI
  parsing, guards, and reward report (`src/main.cyr`); the `test_rl_op` / `test_rl_rollout`
  grad-checks (`tests/attn11.tcyr`); `scripts/m17-rl.sh` (the X024 runner).
- Net: the suite goes **1060 → 1049 checks** (only the 11 RL grad-checks removed).

### Breaking
- `attn11 --objective rl` / `--rl-target C` are gone (`--objective` now accepts only
  `ar` | `diffusion`; the removed flags are rejected with that message). **Migration:**
  RL training moves to **tarka** — see its `--help` and `docs/development/roadmap.md` (M1).
  The transformer, SFT/diffusion objectives, checkpoints, and the no-flag run are
  unaffected (the `g_rl` gate was a no-op for them — AR/diffusion stay **byte-identical**).

### Changed
- `src/train.cyr` header + the `--objective` help/usage now describe SFT/diffusion only.
- [ADR 0015](docs/adr/0015-reinforcement-learning.md) marked **Superseded** (RL → tarka);
  experiments.md X024 and the Williams-1992 source annotated as migrated.

### Verified
- **1049/1049 grad-checks green** (x86_64 + aarch64/qemu); default AR training descends
  loss normally; fuzz + bench compile; `--objective rl` correctly rejected.

## [1.11.0] - 2026-06-22

**Tokenizer extraction — the sovereign `akshara` lib (M1).** attn11's corpus +
tokenizer data layer is carved out into a standalone, shared library — the **third
attn11 extraction** after `rosnet` (tensors) and `tyche` (PRNG). attn11 becomes a
thin consumer (`[deps.akshara]` + `include "lib/akshara.cyr"`); the same tokenizer
now backs both attn11 and the new RL/reasoning reference
[tarka](https://github.com/MacCracken/tarka) — one tokenizer, two consumers. **No
model-math change**: a byte-identical relocation + dependency swap, gated by the
full suite (**1060/1060 grad-checks green, fuzz + bench compile**).

### Changed
- **Tokenizer extracted to the `akshara` lib (M1; no behavior change).** The corpus
  + tokenizer data layer (embedded/loaded corpus, packed token store + width-generic
  accessors + streaming read, adaptive byte vocab, opt-in BPE learn/encode/decode)
  left `src/train.cyr` — first via an in-repo split to `src/tok.cyr`, then lifted to
  the standalone **[akshara](https://github.com/MacCracken/akshara)** repo (the third
  attn11 extraction after `rosnet` / `tyche`). attn11 now consumes it via
  `[deps.akshara]` + `include "lib/akshara.cyr"` (local `path` until akshara is
  pushed; the bundle's consumer symbols `puts`/`_putc`/`secure_read_file`/`read_stdin`/
  `file_seek` are supplied by attn11's `tensor.cyr`/`fileio.cyr`, `t_alloc`/`t_zero`
  by `[deps.rosnet]`). `train.cyr` now owns only training/eval/generation/RL;
  `bpe_learn(K)` and all signatures unchanged. **Byte-identical: full suite 1060/1060
  green, fuzz + bench compile.** Shared with [tarka](https://github.com/MacCracken/tarka)
  (one tokenizer, two consumers).

## [1.10.2] - 2026-06-22

**X043 — multi-token prediction does NOT help at tiny scale (honest negative).** An experiment + docs cut:
**no model-math change** — the `--mtp` mechanism is unchanged from 1.10.1, the binary is byte-identical
modulo `CFG_VERSION`. Ran the matched-compute A/B (`--mtp 1/2/3`, `c4-24-trainA`, BPE 256, 4000 steps,
held-out `c4-24-heldB`, X021 protocol): MTP **hurts** the held-out t+1 CE at 52 K params — `--mtp 2`
+2.5 %, `--mtp 3` +1.9 % bits/byte vs the AR baseline (2.837). The aux loss competes for capacity ~5
orders of magnitude below Meta's MTP crossover (gains ≥~3B, regress below). The mechanism stays behind
`--mtp` (default off, AR byte-identical) for the scale where it pays + the shared-trunk/multi-prediction
shape VAR (#4) reuses.

### Added
- **experiments.md → X043** — the matched A/B table, protocol, interpretation (capacity competition, the
  N=3-gentler-than-N=2 read), and the reproduce line.
- **roadmap.md → "Training-science explorations (parked — for a future attn11 agent)"** — the four lanes
  (#1 dynamics / #2 architecture / #3 objective / #4 VAR), MTP marked done with X043's result + its parked
  follow-ups (preset ~229 K scale-bracket, λ sweep, sequential MTP, self-speculative decode), the #3→#1
  sequencing, and the f64-oracle framing (the integer/edge + NVIDIA-GPU lanes parked).
- **state.md** "Next" updated — X043 answered.

### Notes
- **No code change** beyond the version stamp. Gate is therefore inherited from 1.10.1 unchanged: **1060**
  grad-checks x86_64 + aarch64/qemu; `--mtp 1` byte-identical to no-flag; fmt/lint/fuzz/smoke green; agnos
  builds. cyrius pin 6.2.29; rosnet 0.2.0; mabda 3.4.1.

## [1.10.1] - 2026-06-22

**Multi-token prediction (MTP) — the `--mtp N` objective: N-1 auxiliary heads predict
t+2..t+N off the shared trunk (the X043 mechanism).** Each aux head is a lightweight C×C
transform feeding the **shared tied unembed** (`logits_a = (A_f @ W_mtp_a) @ tok_embᵀ`) —
V-independent (cheap at any BPE vocab), the DeepSeek-flavoured shared-readout shape (vs Meta's
untied C×V heads). The aux loss `(λ/(N-1))·Σ_a CE(head_a, t+2+a)` (λ=0.3) sharpens the trunk
via its gradient; eval reports the **pure main-head CE** (the deployable metric). The aux heads
are **train-time scaffolding** — not serialized, so a checkpoint is byte-identical to an AR
checkpoint and the deployable model is the bare main head. A minor objective add behind a flag;
`--mtp 1` is the AR baseline, byte-identical to no-flag.

### Added
- **`--mtp N` flag** (1..8; `N=1` = AR baseline). `g_mtp` rides the param layout: (N-1) C×C head
  transforms append after the maskemb slot (`_o_mtp`/`P_mtp`/`G_mtp`), so an AR/diffusion model's
  `g_NP`, draw order, and checkpoints stay byte-identical (gated on `N>1`). Init from an independent
  derived RNG stream + `_rng_state` restore → `--mtp 2`'s base weights/dropout/sampling match
  `--mtp 1` exactly (a clean A/B where only the aux loss differs).
- **Forward** (`mtp_aux_loss`): shifted targets `t+2+a` with out-of-corpus tail masking
  (`mtp_fill_targets`), per-head `qlinear` + tied-head + masked-CE, probs cached for the backward;
  gated on `g_training` so eval is pure main-CE.
- **Backward** (`mtp_aux_backward`): per aux head, `dlogits_a` (scaled λ/(N-1)) → `head_bwd_into`
  → `dh_a` + the shared-unembed grad accumulated into `G_tokemb`; then `linear_bwd` → `dW_mtp_a`
  + `dA_f` accumulated into the trunk gradient `D_f`. `head_bwd` was refactored into a reusable
  `head_bwd_into` so the aux heads run the EXACT main-head math.
- **Grad-check** (`test_model_mtp`, +4 FD checks → **1060** total): the aux transform `dW_mtp_0`,
  the tied unembed's **triple path** (input lookup + main head + aux head), and a trunk weight +
  `dlnf_g` reached ONLY via the aux `dA_f` — so a dropped/mis-scaled aux→trunk path fails.
- `--mtp` rejects `--load` (fresh-training config) and non-AR objectives (`diffusion` / `rl`).

### Notes
- **No CPU-path change for AR.** `--mtp 1` / no-flag is byte-identical (the MTP layout/forward/backward
  are dead at `N=1`). The experiment — *does the aux loss help the t+1 objective at attn11's tiny/edge
  scale, or compete for capacity?* (X043) — is the **next** cut; this lands the grad-checked mechanism.

### Gate
- lint 0 warn; **1060** grad-checks green **x86_64 AND aarch64/qemu** (+4 MTP, FD 1e-4); fmt clean;
  fuzz; smoke; AGNOS main builds (MTP dead-code-gated, 1,597,912 B); `--mtp 1` byte-identical to no-flag.
- cyrius pin stays **6.2.29** (installed cycc 6.2.36, benign drift); rosnet 0.2.0; mabda 3.4.1.

## [1.10.0] - 2026-06-21

**Extract the GPU backend to rosnet (whole-backend) — ADR 0017.** ADR 0016's extraction promise comes
due now that M18+M19 proved the backend: `src/gpu.cyr` (~2300 lines — the GPU foundation + the generic
tensor ops + the transformer ops attention/head/rope) moves **whole** into **rosnet 0.2.0** as a
mabda-gated **`[lib.gpu]` profile** (`dist/rosnet-gpu.cyr`), and attn11 consumes it. Pure relocation:
the kernels are byte-for-byte unchanged — the gate is that `--gpu` stays **byte-identical** and the
`--gpu-tc`/tolerance behaviour is preserved. A **minor** bump (the surface is unchanged; the move is
internal). See [ADR 0017](docs/adr/0017-extract-gpu-backend-to-rosnet.md) for why whole-backend over
the cleaner generic/transformer split (simplicity + lower risk; boundary refinable later).

### Changed
- **`src/gpu.cyr` deleted** — the backend now lives in rosnet (`dist/rosnet-gpu.cyr`), auto-prepended
  from `[deps.rosnet]` on every target. `src/main.cyr` (and the `tcyr`/`fcyr`/`bcyr` harnesses) drop
  the `include "src/gpu.cyr"`; the `gpu_*` CALL sites in `ops.cyr`/`model.cyr`/`attn.cyr` are unchanged
  (still AGNOS-`#ifndef`-guarded). The 12 `tests/gpu_*.cyr` include `lib/rosnet-gpu.cyr` instead.
- **`cyrius.cyml`**: `[deps.rosnet]` → **0.2.0**, `modules = ["dist/rosnet.cyr", "dist/rosnet-gpu.cyr"]`
  (the CPU bundle is unchanged; the new GPU bundle adds the backend). `[deps.mabda]` stays (it supplies
  the symbols `dist/rosnet-gpu.cyr` leaves unresolved). *(The dep is on a local `path = "../rosnet"`
  during the extraction; switch to `git`+`tag = "0.2.0"` once rosnet 0.2.0 is pushed — the resolved
  `lib/` is identical either way.)*

### Notes
- **Shared format gate.** Added a `cyrius fmt --check` step to CI (`.github/workflows/ci.yml`) + a
  `make fmt` target wired into `check`/`release`, matching rosnet's CI — so both repos enforce the same
  format gate (the GPU backend now lives in rosnet, which already gated it; code moving attn11→rosnet
  must be fmt-clean first). The source is now `cyrius fmt`-clean: 9 hand-written files were normalized
  (comment indentation only — **byte-identical** compiled output, the default checkpoint unchanged).
- **No model-math change; the CPU path is untouched.** The no-flag run is byte-identical (the move is
  GPU-only, dead-code-gated). A `--gpu` run still reproduces the no-flag run byte-for-byte (the extracted
  matmul/ln/Adam/head-bwd/ln-bwd are bit-exact; the `--gpu-tc` ops at tolerance). The AGNOS build still
  compiles the (now rosnet-provided) GPU bundle as dead code via the `SYS_IOCTL` stub.
- **Gate:** lint 0 warnings; **1056** grad-checks green x86_64 **and** aarch64/qemu; the **12-test GPU
  suite** passes from the rosnet bundle; AGNOS main + tcyr build; fuzz + `make smoke` green; the bench
  harness builds. cyrius pin stays **6.2.29** (installed cycc 6.2.34, benign drift); rosnet **0.2.0**;
  mabda **3.4.1**. **Mirror:** [rosnet ADR 0001](https://github.com/MacCracken/rosnet/blob/main/docs/adr/0001-adopt-gpu-backend.md)
  + rosnet 0.2.0's CHANGELOG. **Next:** the integer/edge lane (activation quantization → int8 matmul),
  validated against the f64 oracle — and mabda's Nvidia bring-up lands once, in rosnet's GPU backend.

## [1.9.2] - 2026-06-21

**M19 1.9.2: the GPU perf-lever close-out (honest negative) + the B1 competitor benchmarks
(E-infra; ADR 0016, X042).** A measurement/decision cut: it resolves whether the 1.9.x perf levers
(device-resident tensors / fused kernels) are worth building — they are not, on this hardware — and
fills in the long-deferred B-series competitor numbers. No model-math change; the no-flag CPU run is
byte-identical to 1.9.1.

**Added — `--d-model N` / `--ctx N` flags.** Override `d_model` / context length on a fresh model
(resolved post-parse like `--heads`, so `--preset --d-model 128` works). Additive; the default run is
byte-identical. They exist to enable the width-scaling study below.

**The GPU scaling study (benchmarks B6).** A controlled width sweep (full `--gpu-tc` step vs CPU)
**refuted both premises** the transfer-residency lever rested on: (1) the gap is **flat at ~3.7×**
across the on-device range (d_model 32→64), *not* narrowing with scale — the matmul FLOPs and the
weight transfer both scale ~C², so their ratio is constant; (2) the GPU **can't scale up cleanly** —
on-device coverage *shrinks* above d_model 64 as the largest ops fall back at three hard ceilings (the
**65535** 1-D dispatch cap on the MLP grids, the **4 MB** per-BO cap on the Adam params, the **256-id**
compile cap on the unrolled attention/head). Underneath is a **scalar-VALU f64 floor** — Cezanne is an
FP64-throttled mobile APU with no `V_MFMA_F64` matrix core; the CPU's 4-wide AVX f64 is simply the
better f64 player (confirmed by every benchmark). **The f64 GPU path is RETAINED as the hardened,
bit-exact correctness oracle + coverage path** (not abandoned); the per-op transfer-residency + fused
multi-op *speedups* are **deferred as not-worth-it on Cezanne**, demand-gated on matrix-core f64. The
forward perf bet pivots to the **integer/edge lane** (activation quantization → int8 matmul).

**The B1 competitor benchmarks (matched-config training throughput).** The long-deferred B1 is now
populated for the two from-scratch peers, PyTorch-free where possible: a random-init tiny model + random
token batches at attn11's config (`#define TESTING; #include "train_gpt2.c"` for llm.c — folded into
`scripts/compete-bench.sh`; a minimal `model.py` driver for nanoGPT via a CPU PyTorch venv,
`bench/.venv`). At the **default config** (C32·T16·NH4·L3, ~40–47 K params), single-thread:

| | attn11 (f64, zero-deps) | nanoGPT (PyTorch) | llm.c (C, `-O3 -ffast-math`) |
|---|---|---|---|
| tok/s | **4 388** | 5 941 (**1.35×**) | 50 513 (11.5×); 76 213 @16-thread |

The honest read: attn11 is **~11× behind llm.c** (the **f64-vs-f32 + hand-SIMD-vs-`gcc -O3`** gap — both
deliberate choices) but **only 1.35× behind PyTorch** — because at the tiny/edge scale attn11 targets,
PyTorch's per-op dispatch overhead swamps its kernels. The giants are weakest exactly where attn11 lives;
the throughput story sharpens attn11's real axes (zero-deps sovereignty + the integer/edge path), it does
not refute them. (B2 decode vs llama2.c needs a matched `.bin`, deferred.)

**Gate.** lint 0 warnings; **1056** grad-checks green x86_64 **and** aarch64/qemu (CPU math untouched);
the 12-test GPU suite passes; AGNOS main + tcyr build; fuzz + `make smoke` green. **No-flag run
byte-identical** to 1.9.1 (the `--d-model`/`--ctx` flags are parse-only, additive). cyrius pin stays
**6.2.29** (installed cycc 6.2.34, benign drift); pin `mabda = 3.4.1`. `src/*.cyr` unchanged except
`src/main.cyr` (the two flags + CFG_VERSION). **Next:** the integer/edge lane — activation quantization
→ int8 matmul + a ternary memory-footprint / edge-crossover benchmark (where attn11 can *win*).

## [1.9.1] - 2026-06-21

**M19 1.9.1: RoPE Q/K rotation on the GPU — BIT-EXACT — + the remaining-op coverage map (E-infra;
ADR 0016, X041).** The roadmap's "remaining-op GPU coverage (MoE / ternary / RoPE)" cut, resolved
honestly against the code: **RoPE is the one genuine new kernel** (the other two already ride the
matmul hook or are a poor fit — see below). Additive, GPU-only; the no-flag CPU run stays
byte-identical to 1.9.0.

**Added — `gpu_rope_apply` at the `rope_apply_fwd`/`rope_apply_bwd` seam (`--pos-kind rope`).** The
rotation angles (cos/sin) depend ONLY on `(channel-pair, position)` — data-independent — so the host
precomputes the cos/sin **table** bit-for-bit (the proven Maclaurin + binary-exponentiation trig
stays on the CPU) and the GPU does ONLY the rotation (pure f64 mul/add/sub, correctly-rounded). That
makes it **BIT-EXACT** vs the CPU rope → it rides **plain `--gpu`** and keeps the checkpoint
byte-identical (a `--pos-kind rope --gpu` run reproduces the no-flag run byte-for-byte at default
**and** preset, with the rotation on-device). One thread per `(row, head, pair)`; `dir` selects the
forward `R` / backward `Rᵀ` sign pattern; `rows < 2` (decode) self-falls-back. New
`tests/gpu_rope.cyr` (bit-exact fwd+bwd across default / preset / wide-head shapes + the rows=1
fallback). The cos/sin (the real cost) stays host-side, so this is **coverage, not a speedup** —
consistent with the M18/M19 honest-negative footing; an in-shader trig version is a future refinement.

**Coverage findings (the honest part of "MoE / ternary / RoPE"):**
- **Ternary already runs on the GPU.** `--ternary` quantizes `W → W_eff` into `g_qscratch` and then
  takes the SAME `qlinear_fwd`/`qlinear_bwd` → `gpu_matmul_fwd`/`gpu_linear_bwd` path, so its matmuls
  already dispatch on-device (verified: `--ternary --gpu` dispatches thousands of matmuls). No kernel
  needed; the 1.6.1 i64-add collapse kernel is reference-only and slower than SIMD-f64 (X023), so
  GPU-ing it has no execution-path consumer.
- **MoE attention/projection matmuls already run on the GPU** (`--experts 4 --gpu` dispatches matmuls
  + ln + head + Adam). The gap is the **routed expert MLPs** (`moe_fwd`/`moe_bwd`, ops.cyr), which are
  **M=1 per-token-per-expert** matmuls — routing them to `gpu_matmul` would re-upload each expert's
  weights `T·K` times per step (catastrophic), and the top-K routing + gate softmax are inherently
  sequential. **Deferred** with rationale: a real MoE GPU path needs a batched-per-expert gather
  (one big matmul per expert) — a separate restructuring, not a per-op increment.

**Gate.** lint 0 warnings; **1056** grad-checks green x86_64 **and** aarch64/qemu (CPU math
untouched); the **12-test** GPU suite passes (`gpu_rope` bit-exact fwd+bwd, rows=1 fallback clean);
AGNOS main + tcyr build; fuzz + `make smoke` green. **No-flag run byte-identical** to 1.9.0
(default / `--pos-kind rope` / preset / `--experts 4`, diffed vs the 1.9.0 binary); a plain `--gpu`
`--pos-kind rope` run stays byte-identical to the CPU run (rope now on-device bit-exact). The
adversarial review (2 dims, on-hardware verify) returned **0 findings**. cyrius pin stays **6.2.29**
(installed cycc 6.2.34, benign drift); pin `mabda = 3.4.1`. `src/*.cyr` unchanged except
`src/gpu.cyr` + `src/attn.cyr` (the RoPE seam) + `src/main.cyr` (CFG_VERSION + the rope count).
**Next (1.9.2):** the first real perf lever — device-resident tensors + pipelined transfer.

## [1.9.0] - 2026-06-21

**M19 1.9.0: preset-scale on-device — the full `--gpu-tc` training step now runs end-to-end at
preset (T=64) too (E-infra; ADR 0016, X040).** M18 ran the whole step on-device only at *default*
scale; two coverage gaps kept *preset* (T=64, byte vocab) partly on the CPU. 1.9.0 closes both, so a
`--preset --gpu-tc` step dispatches **every heavy op** (forward + backward + Adam) on the native-AMD
f64 path — the milestone's scale gap is closed. Additive, GPU-only; CPU stays the oracle.

**Changed — `attn_core_bwd` is now TILED over T (was untiled, gated `T ≤ 20`).** The three
T-reductions — B `dotPdP`, D `dQ`, E `dV`, F `dK` — are split into `TK=16` chunks that
read-modify-write a pre-zeroed output across serialized dispatches (the proven matmul / ln-bwd /
linear-bwd tiling + RMW pattern), so any T fits the gfx9 256-id cap. The accumulation order is
preserved exactly (`0 + a₀ + a₁ + …`), so the tiled kernels stay **bit-identical** to the sequential
replica (0 bit-diff at T ∈ {8,16,20,64}, incl. the `T%16≠0` tail). Pass A (`dP`) loops `hd` (=8 at
preset) and stays untiled. Tolerance (rides `--gpu-tc`).

**Changed — `gpu_head_bwd` runs on ANY vocab (was gated `V%16==0`).** The D_f phase (`D_f =
D_logits·emb`, contracts the vocab V) now finishes with a short tail tile (`_gpu_get_tile_n`, explicit
unroll length), so byte vocabs (V=25) and odd BPE vocabs engage on-device **bit-exact** (sequential
order preserved → keeps the plain `--gpu` checkpoint byte-identical). head_fwd already handled any V
(it tiles C, not V). Only `T%16≠0` (gemb tiles T) still self-falls-back.

**Fixed — two latent GPU bugs surfaced by the adversarial review (both pre-existing, now live as the
on-device envelope widened):**
- **`_gpu_get_abwd` cache key omitted `hd`** — the untiled `dp` kernel bakes `hd` into its SPIR-V but
  was keyed only by `(kind,C,T)`; two attention shapes sharing `(C,T)` with different `nh` (→ hd)
  would reuse a stale kernel and corrupt dQ/dK. Added `hd` to the key (reproduced on the dev GPU +
  fix verified bit-exact; new collision-pair regression `run_shape(16,64,8)` then `(16,64,4)`).
- **`dp` kernel stack overflow for `hd ≥ ~46`** — pass A unrolls the full `hd` into a fixed
  `spv[8192]` build buffer *before* the id-cap can force fallback, so `--gpu-tc --preset --heads 1`
  (hd=64) smashed the stack. Added an `hd > 32` guard → clean CPU fallback (new `expect_fb`
  regression at hd ∈ {32 (id-cap), 64 (guard)}); restores the "never crash for any shape" contract.

**Gate.** lint 0 warnings; **1056** grad-checks green x86_64 **and** aarch64/qemu (CPU math
untouched); the 11-test GPU suite passes (attn-bwd bit-exact at T=64 + the T-tail; head-bwd bit-exact
at any vocab; both new fallbacks clean); AGNOS main + tcyr build; fuzz + `make smoke` green. The
**no-flag run is byte-identical** to 1.8.11 (default / preset / `--bpe 7`, diffed vs the HEAD binary),
and a plain `--gpu` run stays byte-identical to the CPU run at default **and** preset (head-bwd now
on-device bit-exact for byte vocab). End-to-end: a `--preset --gpu-tc` step dispatches matmuls + ln +
Adam + head-bwd + ln-bwd (bit-exact) and GELU + head + attention + linear-bwd + **attn-bwd**
(tolerance) — all on-device, no NaN. cyrius pin stays **6.2.29** (installed cycc 6.2.34, benign
drift); pin `mabda = 3.4.1`. `src/*.cyr` unchanged except `src/gpu.cyr` + CFG_VERSION. **Next
(1.9.1):** MoE / ternary / RoPE GPU kernels (remaining-op coverage).

## [1.8.11] - 2026-06-20

**M18 1.8.11: the M18 close-out — the honest full-step perf X-entry + the P(-1) hardening pass
(E-infra; ADR 0016, X039).** No code change; the measurement + audit + docs that complete the M18
GPU arc. With the full training step running end-to-end on the GPU (1.8.10), this records the honest
number and audits the new surface.

**The full-step perf (X039 / benchmarks B5).** Measured end-to-end wall-clock (AMD Cezanne, warm
reps): the GPU full step is **4–7× slower** than the CPU — larger than the forward-only 2–4× (X032),
as the backward adds passes + ~5-tensor transfers per op. Default (`--bpe 7`, T16 → all ops
on-device, 40 steps): CPU **2.37 s**, `--gpu` (bit-exact subset) 10.55 s (**4.5×**), `--gpu-tc`
(full step) 16.74 s (**7.1×**). Preset (T64; attn-bwd + head → CPU, 16 steps): CPU 16.10 s vs
`--gpu-tc` 63.51 s (**3.9×**). The gap narrows with scale; same structural cause as the forward
(per-op host↔device transfer + scalar-VALU f64, no matrix core). The GPU backend is the
**sovereign-stack / oracle milestone** it was scoped to be — gradient-based learning expressible
*and running* end-to-end on the assembly-up, no-BLAS/no-autodiff stack — **not** a speedup; the CPU
stays the production path.

**P(-1) hardening (`docs/audit/2026-06-20-gpu-backward-audit.md`).** Security/correctness audit of
the 1.8.5–1.8.10 GPU backward + Adam surface: **GO, 0 residual blockers**. The GPU path touches no
untrusted input (model tensors only); every backward kernel's AccessChain index is bounded by its
dispatch shape; the dV/dK unmasked gather is sound (relies on `Pc[h,i,j]=0` for `j>i`); accumulators
match each CPU op's own order (bit-exact); the mabda DRM surface stays AGNOS-gated. Records the four
bugs the bit-exact tests caught + fixed during the arc (the 1.8.6 layering bug, 1.8.8 accumulation
order, 1.8.9 `FLAT_NONVGPR`, 1.8.10 `_gpu_ecf` type-id) and the hardening lesson (run `make gpu-test`
after any `src/gpu.cyr` change — the release gate doesn't build the gpu harnesses).

**Gate:** unchanged + re-verified — lint 0 warnings, 1056 grad-checks (x86_64 + aarch64/qemu),
11-test gpu suite, agnos main+tcyr, fuzz, smoke, plain `--gpu` byte-identical. **The M18 GPU arc
(1.8.0 → 1.8.11) is complete.** Future (post-M18): tiling the attention backward + the head ops for
preset-scale on-device coverage; device-resident tensors + fused kernels for an actual speedup (a
later mabda capability). cyrius pin stays **6.2.29**; `mabda = 3.4.1`.

## [1.8.10] - 2026-06-20

**M18 1.8.10: attention backward on the GPU — the last op; the FULL training step now runs
end-to-end on the GPU (E-infra; ADR 0016, X038). THE M18 SOVEREIGN MILESTONE.** Adds
**`gpu_attn_core_bwd`** at the `attn_core_bwd` seam (causal MHA) — the scaled-dot-product
attention backward. With it, **every heavy op of a training step** (forward + backward + Adam)
can execute on the native-AMD f64 SPIR-V path: a `--bpe 7 --gpu-tc` step dispatches matmuls +
layernorms + Adam + head-bwd + ln-bwd (bit-exact) and GELU + head + attention + linear-bwd +
attn-bwd (tolerance) all on-device, no NaN. Gradient-based learning — the project's whole point —
is now expressible and validated on the sovereign, assembly-up, no-BLAS/no-autodiff GPU stack.

**6 passes / 5 kernels** (the hardest op). The key simplification: the forward zeroed `Pc`'s upper
triangle (`Pc[h,i,j]=0` for `j>i`), so every reduction and the dV/dK **gather-over-queries** loop
the full range **unmasked** — the `j>i` / `i<j` terms zero out:
- **A** `dP[h,i,j] = Σ_d dconcat·V` (grid nh·T·T) · **B** `dotPdP[h,i] = Σ_j P·dP` (grid nh·T) ·
  **C** `sds = scale·P·(dP − dotPdP)` (grid nh·T·T, in-place) · **D** `dQ = Σ_j sds·K` (grid nh·T·hd) ·
  **G gather** `out[j] = Σ_i A[…i·T…]·B[…i·C…]` — used for **E** dV (A=P,B=dconcat) and **F** dK
  (A=sds,B=Q) (grid nh·T·hd). 6 dispatches; buffers juggle the 7-BO pool (x=dconcat→P, y=dP/sds, W
  cycles V/K/dconcat/Q, γ=dQ/dV/dK, β=dotPdP). TOLERANCE (P carries the in-shader-exp tolerance;
  sequential dots vs the CPU 4-lane-tree; the softmax-Jacobian's cancellation) → rides `--gpu-tc`.

**Scope + the one type-id bug.** Untiled (the reductions loop T) → gated **T ≤ 20** (the D/G
kernels' 8-ids/iter + 2 UDiv-synth fit the 256-id cap there; default T=16 engages, preset T=64
falls back to CPU — tiling is a follow-up). Caught a real bug: `_gpu_ecf` hardcodes the f64
const's result-type as `%7`, which is `double` in the attn preamble but `runtimearray` in
`_gpu_pre` (where double is `%6`) — sds's `scale` const got the wrong type (`−21
MIR_ERR_UNSUPPORTED_TYPE`); fixed with a `_gpu_ecf6` (`%6`) variant.

**Validation (X038).** New `tests/gpu_attn_bwd.cyr` (`make gpu-test`): `gpu_attn_core_bwd` vs a
sequential `attn_core_bwd` replica — dQ, dK, dV **0 bit-diff** at (T,C,nh) ∈ {(16,32,4),(8,32,4),
(16,64,4)} (the GPU's sequential reduction matches the sequential ref exactly; vs the production
SIMD-tree CPU it's ~1e-13, hence `--gpu-tc`). Full **11-test** gpu suite passes. Plain `--gpu`
40-step checkpoint byte-identical to no-flag (attn-bwd is `--gpu-tc`-only). Full gate green: 1056
grad-checks (x86_64 + aarch64/qemu — CPU path unchanged), agnos main+tcyr, lint (0 warn), fuzz,
smoke. **Next (1.8.11): the honest backward perf X-entry + the P(-1) hardening close-out** (and,
optionally, tiling attn-bwd for preset). cyrius pin stays **6.2.29**; `mabda = 3.4.1`.

## [1.8.9] - 2026-06-20

**M18 1.8.9: layernorm backward on the GPU — BIT-EXACT, the most complex bit-exact op (E-infra;
ADR 0016, X037).** Adds **`gpu_ln_bwd`** at the `ln_bwd` seam: dx + dgamma/dbeta from the saved
mean/rstd. Since rstd is a precomputed **input**, the kernels use only sequential mul/add/sub
reductions (no transcendental, no SIMD tree) → they match the CPU **bit-for-bit** → plain `--gpu`,
keeps byte-identity. Three passes (no GLSL preamble; tile TK=8):
- **P1 row-reduce** — `Mpack[m]=Σ_i dxhat`, `Mpack[M+m]=Σ_i dxhat·xhat` (grid M, j-tiled over C;
  the two row-scalars packed into one buffer at `[m]` and `[M+m]`; host ×invC). seed+pure-Σ.
- **P3 dx** — `dx = rstd·(dxhat − mdxhat − xhat·mdxhat_xhat)` (grid M·C, elementwise).
- **P2 dgamma/dbeta** — `dgamma[i]+=Σ_m dy·xhat`, `dbeta[i]+=Σ_m dy` (grid C, j-tiled over M,
  RMW-from-seed — CPU's interleaved `+=` order). Run order **1→3→2** so the 7-BO pool juggles
  (dx→β after P1, then dgamma→γ / dbeta→y reuse).

**The `CMP_ERR_FLAT_NONVGPR` (−78) bug + the VGPR-taint fix (the lesson).** P1/P2 first failed to
compile: gfx9 rejects a memory load whose address is **uniform** (an SGPR), and P1's `gamma[c]` /
P2's `mean[m]`,`rstd[m]` are indexed by the *loop* variable (the contracted dim), which is a
compile-time constant per dispatch — uniform across the grid, unlike every prior kernel where
every index is thread-derived (a VGPR). Fix: **taint the uniform index with a VGPR-zero** —
`vz = gid − gid` (a runtime ISub of the thread id with itself → a VGPR 0 the compiler won't
const-fold), then `idx = loop_const + vz` materializes into a VGPR. (Now recorded as a reusable
rule for any GPU reduction that indexes a buffer purely by the contracted dim.)

**Validation (X037).** New `tests/gpu_ln_bwd.cyr` (`make gpu-test`): `gpu_ln_bwd` vs a `ln_bwd`
replica, **bit-exact** (0 diff in dx, dgamma, *and* dbeta, with nonzero-seeded dgamma/dbeta) at
(M,C) ∈ {(16,32),(64,64),(16,64)}. Full **10-test** gpu suite re-passes. Plain `--gpu` 40-step
checkpoint byte-identical to no-flag — now with **4480 ln-bwd ops on-device** (default M16·C32 are
%8). Full gate green: 1056 grad-checks (x86_64 + aarch64/qemu — CPU path unchanged), agnos
main+tcyr, lint (0 warn), fuzz, smoke. With ln_bwd, **only `attn_core_bwd` remains** before the
full training step runs end-to-end on the GPU. cyrius pin stays **6.2.29**; `mabda = 3.4.1`.

## [1.8.8] - 2026-06-20

**M18 1.8.8: LM-head backward on the GPU — BIT-EXACT, the second bit-exact gradient op (E-infra;
ADR 0016, X036).** Adds **`gpu_head_bwd`** at the `head_bwd` seam — the tied-embedding gradients:
- **D_f[t,c] = Σ_v D_logits[t,v]·emb[v,c]** (contract V) — reuses the **forward matmul tile**
  `_gpu_build_tile` (K=V, N=C, grid T·C, RMW from 0).
- **gemb[v,c] += Σ_t D_logits[t,v]·A_f[t,c]** (contract T) — reuses **`_gpu_build_tile_dw`** (K=V,
  N=C, grid V·C) from 1.8.7.

The CPU `head_bwd` is **pure-scalar sequential** (unlike the SIMD-tree forward head), so the GPU's
sequential tiles match it **bit-for-bit** → head_bwd rides **plain `--gpu`** and keeps the
checkpoint byte-identical (the second bit-exact *gradient* op, after the bit-exact ops Adam/ln).

**The accumulation-order bug the bit-exact test caught (the lesson).** dW (1.8.7) and gemb (here)
are both `+=` accumulators, but their CPU functions accumulate in **different orders**:
`linear_bwd` does `dW[k,n] += term` *interleaved inside the m-loop* (RMW-from-seed), while
`head_bwd` does `acc = Σ_t` *from 0* then `gemb += acc` (**seed + pure-Σ**). Float add is
non-associative, so `(seed+t0)+t1+…` ≠ `seed+(t0+t1+…)` — reusing 1.8.7's upload-seed+RMW path for
gemb gave a 68% bit-mismatch. Fix: gemb does **zero-init → pure Σ on device → host `f64_add` onto
the caller's gemb**, matching the CPU's order exactly. (D_f overwrites, no accumulator issue.)
So the RMW-onto-seed vs zero-then-host-add choice must follow *each CPU op's own* order.

**Engagement gate.** D_f tiles over V, so V%16==0 is required; the default byte vocab (V≈25) and
`--bpe 256` (base+256) don't qualify → clean CPU fallback. A `--bpe 7` run (V=32) engages it
on-device. T%16 (gemb) and the V·C/T·C ≤ 65535 grid bounds also gate; else CPU.

**Validation (X036).** New `tests/gpu_head_bwd.cyr` (`make gpu-test`): `gpu_head_bwd` vs a
`head_bwd` replica, **bit-exact** (0 diff in D_f *and* gemb, with a nonzero-seeded gemb) at V∈{256,
768}, plus the V%16≠0 CPU-fallback check. Full **9-test** gpu suite re-passes. Byte-identity proven
two ways: default `--gpu` (head_bwd CPU fallback) AND `--bpe 7 --gpu` (head_bwd **on-device**, 96
dispatches) — both 40/30-step checkpoints byte-identical to no-flag. Full gate green: 1056
grad-checks (x86_64 + aarch64/qemu — CPU path unchanged), agnos main+tcyr, lint (0 warn), fuzz,
smoke. cyrius pin stays **6.2.29**; `mabda = 3.4.1`.

## [1.8.7] - 2026-06-20

**M18 1.8.7: linear backward on the GPU — the highest-FLOP backward op + the shared matmul-bwd
infra (E-infra; ADR 0016, X035).** Adds **`gpu_linear_bwd`** at the `qlinear_bwd` seam (dense +
ternary), running all three gradients of a linear on the native-AMD f64 path:
- **dx = dy·Wᵀ** (contract N) — reuses the proven transposed tile `_gpu_build_tile_t` (output
  M×K, GPU_TK-tiled, RMW from 0). TOLERANCE (~1e-13): the GPU's sequential reduction vs the CPU's
  4-lane-partial + tree dot — the same reason the forward LM head is tolerance.
- **dW += xᵀ·dy** (contract M) — a NEW `_gpu_build_tile_dw` (clone of the forward tile, but both
  operands stride by their row width over the contracted m: x +K, dy +N, write k·N+n), **RMW
  onto the caller's pre-uploaded running dW**. Because the kernel accumulates sequentially in m
  starting from the uploaded gradient, dW comes out **bit-identical** to the CPU's `+=` (0 error
  measured, not just within tolerance).
- **db += colsum_m(dy)** — on the host (N is tiny; sequential m → also **bit-identical**).

Because dx forces tolerance, the whole op rides **`--gpu-tc`** (never plain `--gpu`). It is the
highest-FLOP backward (the Q/K/V/O + MLP-up/down linears, ~2–3 per layer), and the first consumer
of the shared matmul-bwd infra (`_gpu_build_tile_dw` + the RMW-accumulate-onto-uploaded-grad
protocol) that head_bwd/ln_bwd will reuse. The accumulator-clobber trap the design flagged is
solved by the upload-then-RMW pattern (no host-side re-add, so the accumulation order matches the
CPU exactly). Buffers reuse the 7-BO pool, re-bound per phase (dx: dy→x, W→W, dx←y; dW: x→x,
dy→W, dW↔y RMW). Gates: `N%16==0` (dx tiles N), `M%16==0` (dW tiles M), grids `M·K`/`K·N` ≤ 65535
— all default/preset linear shapes qualify; else CPU fallback.

**Validation (X035).** New `tests/gpu_linear_bwd.cyr` (`make gpu-test`): `gpu_linear_bwd` vs the
CPU `linear_bwd` across default + preset linear shapes, with a **nonzero seeded dW/db** to exercise
the `+=` accumulation — **dx within ~1e-13, dW and db bit-identical (0 error)**. The full **8-test**
gpu suite re-passes. Plain `--gpu` 40-step checkpoint byte-identical to no-flag (linear_bwd is
`--gpu-tc`-only); a `--gpu-tc` run dispatches 2880 linear-bwd ops in the backward pass, no NaN.
Full gate green: 1056 grad-checks (x86_64 + aarch64/qemu — CPU path unchanged), agnos main+tcyr,
lint (0 warn), fuzz, smoke. cyrius pin stays **6.2.29**; `mabda = 3.4.1`.

## [1.8.6] - 2026-06-20

**M18 1.8.6: GELU backward on the GPU — TOLERANCE, the second backward-arc op (E-infra; ADR
0016, X034).** Adds **`gpu_gelu_bwd`** at the `gelu_bwd` seam: `dx = dy·gelu'(x)` (with
`gelu'(x) = 0.5(1+t) + 0.5·x·(1−t²)·c(1+3a·x²)`, `t = tanh(c(x+a·x³))`) runs on the native-AMD f64
SPIR-V path. Elementwise (one thread per element — no reduction, no tiling, no index
decomposition), reusing the proven `_gpu_emit_exp` for the two `exp`s of `tanh`. TOLERANCE (the
in-shader `exp` ≠ x86 `exp`, ~1e-13), so it rides **`--gpu-tc`** alongside the forward GELU, never
plain `--gpu`. Bindings x→x, dy→W, dx→y on the 7-BO pool; the 3rd binding pushes `uint0` to %37 and
the GELU consts to %31–36 so `_gpu_emit_exp`'s exp consts stay at the fixed %17–30 it expects.

**Fix: `gpu_adam_step` no longer reads model globals (a 1.8.5 layering bug).** 1.8.5's
`gpu_adam_step` read `g_params`/`g_grads`/`g_adam_m`/`g_adam_v`/`g_NP` directly, so `src/gpu.cyr`
depended on `src/model.cyr` — which silently broke **every standalone gpu test** that includes
gpu.cyr without model.cyr (`undefined variable 'g_NP'`); it went unnoticed because `make release`
doesn't build the gpu-test harnesses and `make gpu-test` wasn't re-run after the Adam landing. The
signature is now `gpu_adam_step(params, grads, m, v, NP, lr, step)` — the caller (the
`model_adam_step` hook) passes the buffers, so gpu.cyr is self-contained again and all gpu tests
build. (No behavior change — the byte-identical `--gpu` checkpoint is preserved.)

**Validation (X034).** New `tests/gpu_gelu_bwd.cyr` (`make gpu-test`): `gpu_gelu_bwd` vs a
`gelu_bwd` replica via **allclose** (`atol=rtol=1e-10`) at the default MLP hidden width (T16·4C=2048),
preset (T64·4C=16384), and a tiny width — all within ~1e-13. The **full 7-test gpu suite** re-passes
(matmul + ln + Adam bit-exact; GELU/head/attention/gelu_bwd tolerance). Plain `--gpu` 40-step
checkpoint byte-identical to no-flag (gelu_bwd is `--gpu-tc`-only); a `--gpu-tc` run dispatches the
gelu backward in-pass, no NaN. Full gate green: 1056 grad-checks (x86_64 + aarch64/qemu — CPU path
unchanged), agnos main+tcyr, lint (0 warn), fuzz, smoke. cyrius pin stays **6.2.29**; `mabda = 3.4.1`.

## [1.8.5] - 2026-06-20

**M18 1.8.5: the Adam optimizer step on the GPU — BIT-EXACT, the first backward-arc op (E-infra;
ADR 0016, X033).** Adds **`gpu_adam_step`** at the `model_adam_step` seam: the per-parameter Adam
update (`m=b1·m+om1·g`; `v=b2·v+om2·g²`; `p-=lr·(m/bc1)/(√(v/bc2)+eps)`) runs on the native-AMD
f64 SPIR-V path, **bit-for-bit identical** to the CPU. Because it is bit-exact it rides **plain
`--gpu`** (not `--gpu-tc`) and **keeps a `--gpu` run's checkpoint byte-identical to the CPU's** —
now including the optimizer state, not just the forward. This is the first step of the
backward+Adam arc toward a full training step on-device.

**Bit-exactness verified, not assumed.** No prior bit-exact kernel used an in-shader f64 `sqrt`
or `FDiv` (layernorm does its `1/sqrt` on the host; GELU's `FDiv` rides tolerance). Adam needs
both per element (`√(v/bc2)`, three divisions), so before wiring it I spiked them on the hardware:
mabda's Newton-Goldschmidt `sqrt` and Newton-reciprocal `FDiv` are **correctly-rounded** — 1000/1000
random inputs bit-identical to `f64_sqrt`/`f64_div`, and the full Adam formula 1000/1000 (m, v, and
param all exact). So the bit-exact claim is hardware-proven.

**Design.** Elementwise (one thread per parameter), so the simplest GPU op yet — no reduction, no
index decomposition (zero synth-id pressure from div/mod). The 8 scalars (`b1 b2 om1 om2 eps bc1
bc2 lr`) are **host-computed identically** to the CPU (including `bc{1,2}=1−β^t` via `f64_pow`) and
passed as a **uniform buffer** — never baked as hex consts, so the inputs are guaranteed
bit-identical and the shader never recompiles per step. The grid is **host-tiled in
`MABDA_MAX_DISPATCH_DIM` (65535) chunks** (preset `g_NP`≈208 k exceeds the 1-D dispatch cap); the
chunk base is baked + cached (`kind=12`, keyed by base). Buffers reuse the 7-BO pool by role
(grads→x, params→W, m→γ, v→β, scalars→S); params/m/v are RMW in place, then read back.

**Reordered from the design plan.** The backward-arc design (a 6-agent workflow) sequenced shared
matmul-bwd infra first; but Adam needs none of it, is the easiest op, and is bit-exact — so it
ships first (every version carries a real, validatable consumer), and the shared infra lands with
its first real consumer (linear_bwd) later.

**Validation (X033).** New `tests/gpu_adam.cyr` (`make gpu-test`): `gpu_adam_step` vs a
`model_adam_step` replica, **bit-exact** at NP ∈ {1000, 39488 (default), 100000 (>65535 →
grid-tiled, 2 chunks)} — 0 bit differences in params/m/v. End-to-end: a plain `--gpu` 40-step run's
checkpoint is **byte-identical** to the no-flag run (now with 40 Adam steps + matmuls + layernorms
all on-device). Full gate green: 1056 grad-checks (x86_64 + aarch64/qemu — CPU path unchanged),
agnos main+tcyr, lint (0 warn), fuzz, smoke. Adam rides `g_gpu` (bit-exact); the tolerance forward
ops stay on `g_gpu_tc`. cyrius pin stays **6.2.29**; `mabda = 3.4.1`.

## [1.8.4] - 2026-06-20

**M18 1.8.4: the FULL fused attention core on the GPU — the whole forward now runs on-device,
TOLERANCE-gated (E-infra; ADR 0016, X031).** Adds **`gpu_attn_core`** at the `attn_core_fwd`
seam (causal MHA): the scaled-dot-product attention — QK scores, the causal softmax, and the
PV weighted-sum — all execute on the native-AMD f64 SPIR-V path. With this, every heavy forward
op (QKV/O/MLP matmuls, layernorm, GELU, LM head, **and now attention**) can run on the GPU; the
CPU `attn_core_fwd` stays the reference oracle. Rides `--gpu-tc` (the in-shader `exp` in the
softmax ≠ x86 hardware `exp` → tolerance, never plain `--gpu`).

**Four passes (the 256-id cap + no-transcendental constraints shape all of them).** A single
fused per-(head,query) kernel is ~900 ids (16 in-shader `exp` + the dots) — far past the cap —
so attention is decomposed into four host-orchestrated passes over the Qc/Kc/Vc the QKV matmuls
produced, with `Pc` as the score scratch:
1. **scores** (grid `nh·T·T`) — `P[h,i,j] = scale·Σ_d q·k`, causal-masked.
2. **rowmax** (grid `nh·T`, j-tiled) — `M[h,i] = max_j P` (the softmax shift).
3. **exp+sum** (grid `nh·T`, j-tiled) — `P := exp(P−M)`, `L[h,i] = Σ` (reuses `_gpu_emit_exp`).
4. **PV** (grid `nh·T·hd`, j-tiled RMW) — `concat = (1/L)·Σ_j P·V`; host pre-inverts `1/L` and
   does the final normalize.

**Three hard-won facts (new this increment).**
- **Causal mask without integer compares.** `gfx9_compile` lowers `OpSelect` and *float*
  compares (`OpFOrd*`) but **not** standalone integer compares (`_spirv_alu_to_mir` omits
  them → `MIR_ERR_UNSUPPORTED_OP`). The `j≤i` mask is therefore built as
  `OpConvertSToF` + `OpFOrdGreaterThanEqual` + `OpSelect`.
- **A finite −∞ sentinel.** Masked entries (`j>i`) store **−1e8**, not 0 or true −∞: 0 would
  pollute the row max, and a magnitude past ~1e8 overflows the i32 in `exp`'s range reduction
  (`ConvertFToS`). −1e8 sits far below any real score yet underflows `exp→0` cleanly, so
  passes 2–4 need **no per-element masking**.
- **Synth-id budget.** The integer div/mods that decompose the 1-D `gid` each expand to a
  Newton-reciprocal macro whose hidden ids count against the 256 cap; an un-tiled PV
  (id_bound 175) overflowed (`MIR_ERR_ID_OOR`). Fix: **tile every reduction** (drops id_bound
  to ~80) and move `1/L` to the host (kills the FDiv macro). A 3-D dispatch was rejected —
  mabda doesn't populate `gid.y/z` (uninitialised TGID SGPRs → garbage).

**Scope + fallback.** GPU path is **causal MHA** (`nkv==nh`, `g_bidir==0`); GQA (kvb mapping),
bidirectional diffusion, and a non-`TK`-divisible `T` self-fall-back to the CPU core. Plain
`--gpu` is unchanged and **still byte-identical** to the no-flag run (attention is `--gpu-tc`
only). Buffers reuse the 7-BO GTT pool by role (Q=x, K=W, V=γ, P=β, M=S, L=V, concat=y).

**Validation (X031).** New `tests/gpu_attn.cyr` (`make gpu-test`): `gpu_attn_core` vs an
`attn_core_fwd` replica via **allclose** (`atol=rtol=1e-10`) at default (T16·C32·nh4) and preset
(T64·C64·nh8) — both within ~1.5e-13; engagement proven (2 cores on-device). Full gate green:
1056 grad-checks (x86_64 + aarch64/qemu — CPU path unchanged, attention is gated), agnos
main+tcyr build, fuzz, smoke; plain `--gpu` checkpoint byte-identical; a `--gpu-tc` run dispatches
384 attention cores and tracks the CPU bits/byte (no NaN). Detail:
`docs/architecture/011-gpu-attention.md`.

## [1.8.3] - 2026-06-20

**M18 1.8.3: the LM head on the GPU — a transposed-weight matmul, TOLERANCE-gated (E-infra;
ADR 0016, X030).** Adds **`head_fwd`** (`logits = f · tokembᵀ`, the tied-embedding output
projection) to `--gpu-tc`, alongside GELU. It reuses 1.8.0's `GPU_TK`-tiled matmul host path
with a **transposed-weight** kernel variant (`_gpu_build_tile_t`): the embedding is contracted
on its last dim, so the weight index is `n·K+k` (advance +1) instead of matmul's `k·N+n`
(advance +N). The reduction is **sequential**, so vs the CPU head's **4-lane-partial + tree**
dot (`head_fwd_row`, the M9 SIMD head) it matches only to ~1e-15 — hence TOLERANCE, on the
`g_gpu_tc` gate (never plain `--gpu`).

**Why it's not bit-exact (the head's reduction order).** Unlike the QKV/O/MLP matmuls (whose
`linear_fwd` accumulates sequentially per output → 1.8.0 bit-exact), `head_fwd_row` uses
`f64v_fmadd` into a 4-lane accumulator + a tree horizontal sum. Replicating that order on the
GPU is possible but needs a 2-pass tiled tree (the 256-id cap blocks a per-output unroll even at
C=32); the sequential transposed-matmul is the low-cost path and tolerance is already the
`--gpu-tc` contract. So the LM head joins GELU there rather than gaining a bespoke tree kernel.

**Validation (X030).** New `tests/gpu_head.cyr` (`make gpu-test`): `gpu_head_fwd` vs `head_fwd`
via **allclose** (`atol=rtol=1e-10`) across default (T16·V25·C32), preset (T64·V256·C64), and
max-BPE (T64·V768·C64) shapes — worst ~4.5e-13; engagement proven (non-zero return = silent
fallback = failure). Statistical: a `--gpu-tc` 500-step run's loss + eval bits/byte match the CPU
run to print precision (`0.17790`; `0.29942`), never NaN. The 1.8.0/1.8.1/1.8.2 tests re-pass.

**Gate.** Plain `--gpu` **byte-identical** to the no-flag run (head NOT engaged — verified);
**1056** grad-checks green on x86_64 **and** aarch64/qemu; AGNOS static-ELF builds clean (GPU
path incl. head guarded out); lint clean; fuzz + `make smoke` green. `gpu_head_fwd` hooked at
`head_fwd_n` (`model.cyr`); pin `mabda = 3.4.1`. cyrius pin stays **6.2.29** (installed cycc
rolled to 6.2.31; benign drift, builds + runs clean — separate realign).

**Remaining for the full forward (1.8.4):** **softmax** (attention scores + masked-CE) — the
fine-grained, fused-attention piece (per-head, per-query — needs `_gpu_emit_exp` + an online/max-sum
reduction). Then backward + Adam + the honest perf X-entry.

## [1.8.2] - 2026-06-20

**M18 1.8.2: GELU on the GPU via an in-shader f64 `exp` — the first TOLERANCE-validated op
(E-infra; ADR 0016, X029).** Crosses the transcendental wall (X028): f64 `exp` is an x86
hardware builtin with no bit-exact SPIR-V equivalent, so this is the first `--gpu` op that is
**not** bit-exact. To protect the byte-identical invariant, GELU rides a **separate gate** —
`--gpu-tc` (implies `--gpu`); plain `--gpu` stays matmul + layernorm only and remains
**byte-identical** to the no-flag run.

**The in-shader f64 exp.** Transliterated from `lib/math.cyr`'s aarch64 `_f64_exp_polyfill`:
Cody-Waite range reduction (`n = round(x/ln2)` via the `1.5·2⁵²` magic-rounding trick;
`r = x − n·ln2`), an 11-term Taylor Horner for `exp(r)`, then `ldexp(p, n)` (GLSL Ldexp 53,
HW-proven X025) — built from the proven f64 primitives (FMul/FAdd/FSub/ConvertFToS/Ldexp), no
device transcendental needed. Measured **~2.3e-13** max relative error vs the CPU `f64_exp`
over `[−16, 0]`. GELU composes it twice (`tanh(z) = (eᶻ−e⁻ᶻ)/(eᶻ+e⁻ᶻ)`, FDiv proven):
`gpu_gelu_fwd` is **~3e-14 absolute** vs `gelu_fwd`. Single elementwise kernel (one thread per
element); the generator shares an `_gpu_emit_exp` helper (emitted inline twice) + the GLSL
import + signed-int type in a transcendental preamble.

**Validation (X029).** New `tests/gpu_gelu.cyr` (`make gpu-test`): `gpu_gelu_fwd` vs `gelu_fwd`
via **allclose** (`atol = rtol = 1e-10` — pure relative error is the wrong gate near GELU's
zero-crossings, where `|ref|→0` blows it up while abs error stays ~1e-14); engagement proven
(non-zero return = silent fallback = failure); default (2048), preset (16384), decode (128)
widths. The **statistical gate**: a `--gpu-tc` 500-step training run's loss and eval bits/byte
match the CPU run to print precision (`0.30858 → 0.17790`; bits/byte `0.29942`), never NaN —
the ~1e-13 per-op divergence is invisible at 5 decimals. The 1.8.0 matmul + 1.8.1 layernorm
tests re-pass.

**Gate.** Plain `--gpu` run **byte-identical** to the no-flag run (GELU NOT engaged — verified);
`--gpu-tc` engages GELU (loss tracks CPU, no NaN); **1056** grad-checks green on x86_64 **and**
aarch64/qemu; AGNOS static-ELF builds clean (the whole GPU path incl. GELU is
`#ifndef CYRIUS_TARGET_AGNOS`-guarded); lint clean; fuzz + `make smoke` green. New `g_gpu_tc`
gate + `--gpu-tc` flag; `gpu_gelu_fwd` hooked at the `gelu_fwd` seam. Binary unchanged in
character; pin `mabda = 3.4.1`. cyrius pin stays **6.2.29** (installed cycc rolled to 6.2.31;
benign drift, builds + runs clean — separate realign). Invariants:
[`docs/architecture/010-gpu-transcendentals.md`](docs/architecture/010-gpu-transcendentals.md).

**Still CPU (the rest of the forward):** softmax (attention scores + masked-CE — reductions +
exp) and `head_fwd`/QK dots (SIMD tree-reduction order) are the next increment (1.8.3); then
backward + Adam + the honest perf X-entry.

## [1.8.1] - 2026-06-20

**M18 1.8.1: layernorm forward on the GPU — bit-exact, the second `--gpu` op (E-infra;
ADR 0016, X028).** Extends the `--gpu` forward from matmul (1.8.0) to **`ln_fwd`** (run
~2×/layer — the most frequent non-matmul op). Like the matmul, it rides mabda 3.4.1's
native-AMD f64 SPIR-V path and is **bit-exact** vs the CPU `ln_fwd` oracle: a `--gpu`
training run's checkpoint stays **byte-identical** to the no-flag run (now with both matmul
*and* layernorm on-device — verified through 30 steps: 17,514 matmuls + 6,811 layernorms
dispatched, identical checkpoint). The CPU path stays the oracle + automatic fallback.

**Why layernorm and not the rest of the forward — the transcendental wall (the gating
finding).** `ln_fwd` uses **sequential** reductions (`mu += x`, `v += (x-mu)²`), so a tiled
sequential-sum GPU kernel matches it op-for-op, and it needs only sqrt/div (no
transcendental) — both bit-exact on the native path (X025 proved the sqrt/div core). The
*other* forward ops are blocked from bit-exactness: **softmax** (attention scores, masked-CE)
and **GELU** (which is `tanh` = `(eˣ−e⁻ˣ)/(eˣ+e⁻ˣ)`) need **`f64_exp`**, an **x86 hardware
builtin** (`math.cyr` only has an *aarch64 polyfill*) — replicating it bit-for-bit in SPIR-V
is infeasible, and mabda's native path has no f64 transcendentals anyway. And **`head_fwd`**
/ the attention QK dots use **SIMD 4-lane-tree** reductions (`f64v_fmadd` + tree-sum), a
different rounding order than a sequential kernel. So `ln_fwd` is the clean bit-exact op that
**preserves the byte-identical invariant**; softmax/GELU (and an in-shader polynomial exp with
*tolerance* validation) are the next, separately-gated increment. See
[`docs/architecture/009-gpu-layernorm-and-the-transcendental-wall.md`](docs/architecture/009-gpu-layernorm-and-the-transcendental-wall.md).

**How it works.** The 256-id native-compile cap forbids a full per-row unroll, so the
contraction is **host-tiled** in 3 passes: (1) tiled Σx → per-row `S` (RMW), host `mean =
S/C`; (2) tiled Σ(x−mu)² → per-row `V` (RMW, reads mean), host `rstd = 1/√(V/C+eps)`; (3)
elementwise normalize (one thread per (m,c)). The per-row scalars are computed host-side
identically to `ln_fwd` (bit-exact); `mean`/`rstd` are written for the CPU backward. Three
generated SPIR-V kernels (`_gpu_build_mean`/`_gpu_build_var`/`_gpu_build_norm`) share a new
`_gpu_pre` preamble helper; the buffer set grew from 3 to 7 (a clean alloc/teardown pair
replaced the matmul-only ladder, with matmul re-validated). New `gpu_ln_fwd` hooked at
`ln_fwd` (`ops.cyr`), `g_gpu`-gated and `#ifndef CYRIUS_TARGET_AGNOS`-guarded; per-shape CPU
fallback (no device / `C` not a `GPU_TK` multiple / over limits).

**Gate.** `gpu_ln_fwd` bit-exact vs `ln_fwd` across attn11's real shapes (default 16×32,
preset 64×64, single-row decode, wide 8×128; y + mean + rstd; `C=24` CPU-fallback checked) —
new `tests/gpu_ln.cyr` (`make gpu-test`, X028); engagement proven (non-zero return = silent
fallback = failure). The matmul test (`tests/gpu_matmul.cyr`) re-passes (the 7-buffer pool
refactor didn't regress 1.8.0). `--gpu` run byte-identical to the no-flag run; **1056**
grad-checks green on x86_64 **and** aarch64/qemu; AGNOS static-ELF builds clean (main +
suites — the GPU path is guarded out, the `SYS_IOCTL` stub keeps the auto-prepended mabda
compiling); lint clean; fuzz + `make smoke` green. Binary unchanged in character (mabda
already vendored at 1.8.0); pin `mabda = 3.4.1`. cyrius pin stays **6.2.29** (installed cycc
6.2.30 warns of drift but builds + runs clean — the realign is separate maintenance).

## [1.8.0] - 2026-06-20

**M18: the GPU compute backend — `--gpu` forward matmul on the native-AMD f64 SPIR-V
path, bit-exact vs the CPU oracle (E-infra; ADR 0016, X027).** The first execution-target
milestone: attn11's hand-derived forward matmul now dispatches to the GPU behind `--gpu`,
riding **mabda 3.4.1**'s in-tree SPIR-V→GFX9 f64 emitter (launcher-free, pure-Cyrius —
proven bit-exact on the dev AMD Cezanne, X025/X026). The CPU scalar/SIMD path stays the
f64 **reference oracle** and the byte-identical no-flag default; a `--gpu` run **reproduces
the no-flag run byte-for-byte** (the GPU matmul is bit-exact, not merely f32-tolerant), so
the milestone validates at the *strongest* possible tolerance.

**Sequencing inverted (ADR 0016):** 1.8.0 was scoped as the *portable f32 wgpu* path, but
that path doesn't run compute on this toolchain (`MABDA_WGPU_COMPUTE = 0`, the dispatch is a
`GPU_ERR_OTHER` stub) **and** needs a C launcher + loses f64. The **native-AMD f64 path**
keeps attn11's charter (bit-exact f64, launcher-free, single static ELF), so it shipped
**first**; portable f32 becomes the route for non-AMD GPUs (a later increment).

**The kernel is generated, not authored.** `gfx9_compile` accepts straight-line SPIR-V only
(no `OpLoopMerge`/`OpPhi`) and mabda's public native-compile path caps a module at 256 ids —
so `src/gpu.cyr` **generates** the SPIR-V word-by-word with the dot product **unrolled**, and
**host-tiles** the contraction: a bounded `GPU_TK = 16`-term read-modify-write kernel, the
host pre-filling `y` with the bias and looping `k0` in `ceil(K/16)` serialized dispatches (no
race on `y`). One thread per output (1-D grid `M·N`, `idx = GlobalInvocationId.x`,
`m = idx/N`, `n = idx%N`); incremental indexing (`xi += 1`, `wi += N`) so the kernel needs
only `{0,1,K,N,k0,k0·N}`. Tile kernels are cached by `(K,N,k0)`. GTT buffers are CPU-visible
(Cezanne unified memory: upload/readback by pointer, no copy), mapped at fixed VAs clear of
mabda's reserved IB/fence/RT/texture regions. Invariants: [`docs/architecture/008-gpu-matmul-spirv.md`](docs/architecture/008-gpu-matmul-spirv.md).

**Seam + scope.** Hooked at `qlinear_fwd` (`ops.cyr`) — the ~80%-of-FLOPs matmul (QKV / O /
MLP up+down); with `g_gpu == 0` it is the unchanged CPU path (byte-identical). Per-shape
self-fallback to CPU when: no device, `K` not a `GPU_TK` multiple, or over the buffer/dispatch
limits. The tied-weight LM head and the attention-core / mixers stay CPU; backward
(`qlinear_bwd`) stays CPU until 1.8.2. New `--gpu` flag (lazy device bring-up on first use) +
a post-run engagement report (matmuls actually dispatched on-device, so a silent CPU fallback
is never mistaken for a GPU run).

**Validation (X027).** `tests/gpu_matmul.cyr` (`make gpu-test`): `gpu_matmul_fwd` vs
`linear_fwd` **bit-exact** across attn11's real shapes (default 16×32×{32,128}, preset
64×{64,256}, single-row decode) with engagement proven (a non-zero return = silent fallback =
failure) and the `K=24` CPU-fallback path checked. It is a **separate** harness from the
grad-check suite (device-dependent — it skips cleanly where no GPU exists, so the counted
check total stays environment-independent) and is **not** in the CI release gate. End-to-end:
a `--gpu` 40-step training run's checkpoint is **byte-identical** to the CPU run's; the GPU
dispatched 17 514 forward matmuls in a default 30-step run.

**Gate.** `--gpu` matmul bit-exact vs `linear_fwd` (X027); no-flag run byte-identical to
pre-M18 (proven against the HEAD binary); **1056** grad-checks green on x86_64 **and**
aarch64/qemu (mabda cross-compiles; the device is absent under qemu → clean CPU fallback);
**AGNOS static-ELF builds clean** (main + grad-check/fuzz/bench suites); lint clean; fuzz +
`make smoke` green.

**AGNOS cross-target note.** cyrius auto-prepends a dep's `modules` on *every* target
(including `--agnos`), with no target-conditional dep syntax — so mabda is injected into the
AGNOS build even though it is Linux-only (`syscall(SYS_IOCTL, …)` for DRM, a constant the
AGNOS syscall peer omits). The whole GPU path is `#ifndef CYRIUS_TARGET_AGNOS`-gated (the
`src/gpu.cyr` include, the `--gpu` flag, the `g_gpu`/`gpu_matmul_fwd` refs in `qlinear_fwd`),
so mabda's ioctl code is dead code on AGNOS — a one-line `#ifdef CYRIUS_TARGET_AGNOS
var SYS_IOCTL = 16;` lets the auto-prepended dep type-check there. See
[`docs/architecture/008-gpu-matmul-spirv.md`](docs/architecture/008-gpu-matmul-spirv.md). **Cost (not a gate):** `qlinear_fwd` now pulls in
`lib/mabda.cyr`, so every binary that includes `ops.cyr` carries mabda's ~1 MB dist (binary
~373 KB → ~1.34 MB) until cyrius ships `dep-module-call` (slims back with zero attn11 change).
mabda is **consumed, never modified** (ADR 0016). Pin `mabda = 3.4.1` (the collision-fixed
release). The cyrius toolchain pin stays **6.2.29**; the installed cycc (6.2.30) warns of
drift but builds + runs clean on both arches (the pin realign is separate maintenance).

## [1.7.4] - 2026-06-19

**Toolchain realign (cyrius 6.2.27 → 6.2.29) + M18 GPU-arc unblock verified (mabda 3.4.1).**
A maintenance cut with one milestone-status finding. The installed cycc had rolled ahead of
the pin (local builds warned of drift at 6.2.27 vs 6.2.29); bumped `cyrius.cyml` and resynced
the gitignored `lib/` snapshot + `cyrius.lock`. The 6.2.27 → 6.2.29 stdlib snapshot differs in
**only 5 files**, four off attn11's compile path entirely (`bayan`, `fdlopen`, `hashmap_fast`,
`tls_native_conn`); the fifth, `syscalls_aarch64_linux.cyr`, is a genuine upstream **bugfix** —
`SYS_FACCESSAT` renumbered 48 → 269 to dodge an ESYSXLAT collision that made native-aarch64
`sys_access()` return -EBADF (it remapped to `setsockopt`). attn11 calls no `sys_access`, so the
fix is in uninvoked code: the **x86_64 binary is byte-identical** across the bump (proven —
`1f8683b0…` ≡ `1f8683b0…`, 373,504-byte static ELF), and the aarch64 binary differs *only* in
that one constant with a **byte-identical default run**. **1056** checks green (x86_64 +
aarch64/qemu); lint + fuzz + `make smoke` exit 0. `src/*.cyr` unchanged except `CFG_VERSION`.

The milestone finding (X026): the **M18 GPU arc is unblocked**. An isolated-worktree
integration probe against cyrius 6.2.29 + **mabda 3.4.1** proved the one real blocker — the
`F64_HALF`/`F64_TWO` symbol collision with the `math` stdlib that statically zeroed those
constants → NaN in ganita tanh/GELU — is **fixed**: mabda 3.4.1 renames its copies to
`MABDA_F64_*`, so `include "lib/mabda.cyr"` now builds clean and the no-`--gpu` CPU path is
byte-identical (finite loss, no NaN). `gpu_probe` (src/gpu.cyr) brings the **native-AMD Cezanne
f64 SPIR-V device online** (launcher-free, pure-Cyrius; X025). The previously-listed second
item — cyrius `dep-module-call` — is **reclassified as a transient binary-size cost, not a
gate**: without it, including mabda amalgamates its ~1 MB dist (binary 373,504 → 1,338,344 B
measured) even when `--gpu` is unused; it is slated for the 6.2.x line and slims back with zero
attn11 change. So M18 is **GO**; mabda stays staged in the default build only to keep it lean
until the landing approach is chosen. Binary unchanged this cut (mabda not yet included).

## [1.7.3] - 2026-06-19

**Toolchain realign (cyrius 6.2.6 → 6.2.27) + dependency bump (tyche/rosnet 0.1.0 → 0.1.1).**
A maintenance cut. The installed cycc had rolled well ahead of the pin (local builds warned
of toolchain drift at 6.2.6 vs 6.2.27); bumped `cyrius.cyml` and ran `cyrius update` to
resync the gitignored `lib/` snapshot + `cyrius.lock`. Both consumed AGNOS crates moved with
it: **tyche 0.1.0 → 0.1.1** and **rosnet 0.1.0 → 0.1.1** — each is itself a pure
toolchain-realign (6.2.11 pin + `dist/` regen, no API change), so attn11's call surface is
untouched. The default training run is **byte-identical** to 1.7.2 (verified: baseline binary
built pre-bump, diffed against the post-bump binary). **1056** checks unchanged green; no pin
drift warning. `src/*.cyr` unchanged except `CFG_VERSION`.

## [1.7.2] - 2026-06-14

**Competitor benchmarks (the B-series, B0) + toolchain realign (cyrius 6.2.5 → 6.2.6).**
The wrap-up cut before the GPU work pauses on the mabda 3.x Vulkan-f64 dependency. Two
binary-neutral threads:

1. **B-series B0 — the competitor-benchmark harness.** New `scripts/compete-bench.sh`
   (+ `make compete-bench`) adds the axis the self-bench lacks: attn11 vs external
   references (llm.c / nanoGPT / llama2.c / micrograd) on the training + decode surfaces,
   plus the normalized **zero-deps** story. It clones + builds competitors at a **recorded
   upstream commit** into a gitignored `bench/` (no vendoring), enforces the fairness rules
   (matched config with the **param count asserted**, `taskset` + warmup, attn11
   single-thread first, competitor thread/deps recorded), and — per the "no silent caps"
   discipline — emits an **explicit status row** (built-only / skip + reason) for any
   competitor it can't match/build/run, never a fabricated number. New
   `competitor-bench.csv` (append-per-run, like `bench-history.csv`); the self-bench track
   is untouched. **B3 (zero-deps) is complete + real**: attn11 ships as **one 372,896-byte
   static ELF, `ldd` = "not a dynamic executable"** (no BLAS/libc/CUDA) vs every
   competitor's runtime stack. The harness validated here by cloning + **building llm.c and
   llama2.c** at recorded refs (`f1e2ace` / `350e04f`) + emitting attn11's real row
   (~4 393 tok/s, 39 488 params); the **matched-config comparison runs (B1/B2) are
   harness-ready but unpopulated** — they need each competitor's stack + GPT-2 data-prep on
   a bench machine (this host has no PyTorch; nanoGPT skipped with a reason). **B4 (GPU)**
   rides M18. Write-up: `docs/benchmarks.md` ("Competitor benchmarks").
2. **Toolchain realign: cyrius pin 6.2.5 → 6.2.6** (cycc rolled forward again, faster than
   the pin). `cyrius.cyml` bumped + `cyrius update` resynced the `lib/` snapshot + lock; the
   default / RL / ternary runs are **byte-identical** to 1.7.1 (verified), grad-checks green
   on the realigned snapshot.

**1014 → unchanged: 1056** checks green x86_64 + aarch64/qemu (no new src tests — the B0
harness is tooling/data/docs); lint + fuzz + `make smoke` green; `make release` exit 0.
`src/*.cyr` unchanged except `CFG_VERSION`.

### Added
- **`scripts/compete-bench.sh`** + **`make compete-bench`** (B0 harness) and
  **`competitor-bench.csv`** (the data track).
- **`docs/benchmarks.md`** — "Competitor benchmarks (the B-series, 1.7.2)" section: the
  fairness rules, the zero-deps table (B3), attn11's baseline, and the honest competitor
  coverage (built vs harness-ready vs skip).
- `.gitignore` += `bench/` (the gitignored competitor clone dir).

### Changed
- `cyrius.cyml` pin **6.2.5 → 6.2.6** + `cyrius.lock`/`lib/` resynced (`cyrius update`); no
  source/behavior change beyond `CFG_VERSION`.

## [1.7.1] - 2026-06-14

**Toolchain realignment (maintenance): cyrius pin 6.2.2 → 6.2.5.** The installed `cycc`
had moved ahead of the pin (local builds warned "cyrius.cyml pins 6.2.2 but cycc is
6.2.5 — toolchain drift"). Bumped the pin in `cyrius.cyml` and ran `cyrius update` to
resync the vendored `lib/` snapshot + `cyrius.lock` to 6.2.5. `lib/` is gitignored (CI
regenerates it from the pin via `cyrius deps`), so the tracked diff is **`cyrius.cyml` +
`cyrius.lock`** only. The 6.2.5 snapshot does differ from 6.2.2 — but **only in files
attn11 does not use on its Linux training/inference path**: networking / TLS
(`net`, `tls_native*`, +6 new TLS files), threading (`thread`, `thread_local`,
`thread_agnos`), `chrono`, and `syscalls_x86_64_agnos`. attn11's core libs are
**unchanged** (`rosnet`, `tyche`, `alloc`, `fmt`, `string`, `io`, `math`, `simd`,
`bounds`, …), so the binary and every run are **byte-identical** to 1.7.0 (verified:
default / preset / BPE / diffusion / ternary / RL). The pin + snapshot + lock move
together per the standing rule (a new-compiler / old-lib mismatch can reproduce the AGNOS
`argc()==0` trap — and `syscalls_x86_64_agnos` is among the changed files), so the agnos
target was rebuilt and the full gate re-run on the realigned snapshot. **1056** checks
unchanged, green x86_64 **and** aarch64/qemu; lint + fuzz + `make smoke` green; `--agnos`
build OK; `make release` exit 0. `src/*.cyr` is unchanged except `CFG_VERSION`.

### Changed
- `cyrius.cyml`: `[package].cyrius` pin **6.2.2 → 6.2.5** (the single source of truth; CI
  and the release gate read it). `cyrius.lock` resynced via `cyrius update` to the 6.2.5
  hashes; `lib/` (gitignored) regenerated from the new pin. The 6.2.5 lib diff touches
  only networking/TLS/threading/chrono/agnos-syscall files — none on attn11's Linux path
  — so the binary and all runs are byte-identical. No `src/` change beyond `CFG_VERSION`.

## [1.7.0] - 2026-06-14

**M17 — Reinforcement learning (REINFORCE), E9; the last milestone in the chain.**
`--objective rl` trains the policy toward a *reward* instead of a corpus, via on-policy
**REINFORCE** (Williams 1992): each step samples `batch` rollouts from the current policy
(temperature 1), scores each with a deterministic reward, and weights its log-prob
gradient by the advantage `(R − b)` (`b` = an EMA of past mean rewards). The key
simplification — and why RL is a *small* milestone — is that for a softmax policy
`∇log π(a) = −∇CE(a)`, so the policy gradient IS the existing softmax-CE backward over the
sampled rollout **scaled by `(R − b)`**: no new forward, no new backward op, no autodiff.
The model stays a plain AR transformer and an RL-trained image is a **normal v5 checkpoint**
(no format bump). The reward is a simple in-process function: the count of a target char
(`--rl-target C`, default space) per rollout. **Gate met (X024):** the policy moves
decisively toward the reward — target-char frequency rises **9–19% (SFT) → ~99.7% (RL)**
across common/rare/space targets — at the cost of the SFT→RL alignment tax (corpus
bits/byte 0.24 → ~13, honest reward hacking from the naive count reward). The advantage
scale is gated on `g_rl`, so AR and diffusion training are untouched and the no-flag run is
**byte-identical** to 1.6.5. **1045 → 1056** checks green x86_64 + aarch64/qemu; lint +
fuzz + `make smoke` (valid `--objective rl` + error cases) green. See
[ADR 0015](docs/adr/0015-reinforcement-learning.md), [X024](docs/development/experiments.md),
and `docs/sources.md` (Williams 1992). PPO/GRPO + richer rewards are the documented
follow-on.

### Added
- **`--objective rl`** (`src/main.cyr`, `src/train.cyr`, `src/model.cyr`): REINFORCE
  policy-gradient training over the plain AR model. **`--rl-target C`** sets the reward
  target char (default space).
- **`rl_train` / `rl_rollout` / `rl_reward` / `rl_prompt` / `rl_eval`** (`src/train.cyr`):
  the RL training loop (rollout → reward → advantage → reward-weighted backward → EMA
  baseline), the on-policy rollout sampler (lays a sampled sequence out as AR
  `A_tokens`/`A_targets`), the count reward, the random-corpus-token prompt, and a
  rollout-frequency report (the X024 metric, run after `--save`).
- **`g_rl` / `g_reinforce_scale`** (`src/model.cyr`): the advantage scale on the seeded
  logit gradient `D_logits` in `model_backward` (gated on `g_rl`).
- **`test_rl_op` / `test_rl_rollout`** (`tests/attn11.tcyr`): the RL backward grad-checked
  three ways (RL grad == advantage × AR grad to rounding; FD vs the numeric gradient of
  `advantage × CE`; sign-flip + zero-advantage limits), plus the rollout layout /
  reward / prompt structural checks. **+11 checks** (1045 → 1056), dead-last.
- **`scripts/m17-rl.sh`**: the reproducible X024 runner (SFT vs RL per target char).
- **[ADR 0015](docs/adr/0015-reinforcement-learning.md)** and a Williams-1992 citation in
  `docs/sources.md`. **Smoke**: valid `--objective rl` (+ `--rl-target`) runs and the
  `--rl-target`-without-`--objective rl` / bad-objective rejections.

### Changed
- `model_backward` (`src/model.cyr`) scales `D_logits` by `g_reinforce_scale` when
  `g_rl != 0` (the policy-gradient term); the AR/diffusion paths (`g_rl == 0`) are
  untouched and byte-identical. The `--objective` flag now accepts `rl` alongside
  `ar`/`diffusion`.

## [1.6.5] - 2026-06-14

**X021 — the data-volume held-out win (experiment; binary unchanged).** The run X019
wanted and X020 unblocked but couldn't reach: does training on MORE clean data generalize
better to a THIRD disjoint held-out set? It only shows once the model **overfits** the
small corpus (X020 found <1.3% own→held at sub-epoch — nothing to convert), so X021 forces
that regime — a 256 KB train slice (many epochs) vs a disjoint 4 MB slice at matched
compute (4000 steps, BPE 256, seed 1337), both scored on a third disjoint 512 KB slice of
one curated 12 MB C4-en pool. Rides the shipped `--eval-corpus` + `c4_sample.py`; **no new
binary surface** — the binary is byte-identical to 1.6.4 (CFG_VERSION bump only), and the
new reproducible runner is `scripts/x021-heldout.sh`. **Result (held-out bits/byte):** at
**preset** capacity, training on 4 MB beats 256 KB by **−14.2%** (2.383 vs 2.776) — the
data-volume generalization win; at **default** (tiny) capacity it is a **tie** (−0.06%), so
the win is a **capacity lever** (the X017/X019 thesis, now on held-out text). The overfit
regime is reached and exposes the headline caveat: preset·256 KB has a **+40.4%** own→held
gap (own 1.977 ≪ held 2.776) — on its own corpus it looks *better* than the 4 MB model
(1.977 vs 2.366), but that is memorization; on held-out the 4 MB model wins decisively. So
**own-corpus bits/byte inverts the truth above the overfit threshold** — exactly when a
held-out metric earns its keep — while remaining trustworthy below it (validating X020's
read of the 1.5.x numbers). Closes the data-ingestion story (X016→X021). Full write-up:
[X021](docs/development/experiments.md).

### Added
- **`scripts/x021-heldout.sh`**: the reproducible X021 runner — curate a C4 pool, cut three
  disjoint slices (byte-offset gaps), train {default, preset} × {small, large} at matched
  compute, and report own vs held-out bits/byte + the own→held gap. Deterministic; the
  slice sizes / step budget are env-overridable.

### Changed
- Nothing in the binary — `src/*.cyr` is unchanged except `CFG_VERSION` (the default run,
  every checkpoint, and all 1045 grad-checks are byte-identical to 1.6.4).

## [1.6.4] - 2026-06-14

**BPE GB-scale shards (`--stream-encode`); the second 1.6.2 fast-follow.** The in-RAM
`--encode-shard` path caps the corpus at 64 MB (it loads it whole), so BPE shards were
limited to that. **`--corpus FILE --bpe K --encode-shard OUT --stream-encode`** now
pre-encodes an arbitrarily large file to a BPE (u16) token-shard in **bounded RAM**
(~the 64 MB learn budget, independent of total corpus size). Two passes over the file:
(0) learn the byte vocab + K merges from a bounded prefix; (1) re-read the whole file in
1 MB chunks, apply the tokenizer with `tok_encode`, and emit only the **stable** prefix
of each chunk's ids while carrying the trailing raw bytes. The header's `ntokens` (not
known until the end) is written as a placeholder and patched via `lseek` before the
atomic rename. Byte-level `--stream-encode` works too (no merges → no carry).

The hard part is **chunk-boundary exactness**: BPE merges cross chunk boundaries, so a
naive chunked encode diverges from a whole-corpus encode. The fix rests on a property of
greedy left-to-right BPE: a final token spans ≤ `BPE_MAX_TOKLEN` bytes, and a token
ending ≥ `BPE_MAX_TOKLEN` from the right edge can never change as more bytes arrive (it
cannot be absorbed into a boundary-crossing token, and greedy-LTR never re-pairs to its
left). So carrying the trailing `2*BPE_MAX_TOKLEN` raw bytes — always re-encoded from a
**true token boundary** — makes the chunked encode byte-identical to a single-buffer
encode. Verified: `--stream-encode` produces a shard **byte-identical to in-RAM
`--bpe K --encode-shard`** on the same corpus, across real 1 MB chunk boundaries (a
2.6 MB BPE-128 corpus) and across hundreds of boundaries at a 7-byte forced chunk
(`test_stream_bpe_encode`). The default run stays byte-identical to 1.6.3.
**1039 → 1045** checks green x86_64 + aarch64/qemu; lint + fuzz + `make smoke` (new
`--stream-encode` BPE round-trip + error cases) green.

### Added
- **`--stream-encode`** (`src/main.cyr`, `src/stream.cyr`): a one-shot mode that, with
  `--corpus FILE` + `--encode-shard OUT` (+ optional `--bpe K`), streams a large corpus
  into a token-shard in bounded RAM. Requires a seekable file (not `--stdin`); excludes
  `--load` / `--stream-corpus`.
- **`shard_stream_encode`** (`src/stream.cyr`): the bounded-RAM encoder — bounded-prefix
  tokenizer learn, chunked `tok_encode` with a `2*BPE_MAX_TOKLEN` raw-byte carry, a
  streaming shard writer with an `lseek` header patch for `ntokens`, and a crash-atomic
  rename. `g_stream_enc_chunk` overrides the 1 MB chunk for tests; `_enc_write` loops
  short writes.
- **`test_stream_bpe_encode`** (`tests/attn11.tcyr`): the chunked encode (forced 7-byte
  chunk, ~6 KB synthetic corpus) is byte-identical to the whole-corpus in-RAM encode, at
  BPE and byte width. **+6 checks** (1039 → 1045), dead-last (RNG-neutral).
- **Smoke** (`Makefile`): a `--stream-encode` BPE round-trip (encode → train from the
  shard) plus the `--stream-encode` error cases (no `--encode-shard`, no `--corpus`,
  with `--stdin`).

## [1.6.3] - 2026-06-14

**Resume-from-stream (`--load` + `--stream-corpus`); the first 1.6.2 fast-follow.**
A checkpoint saved mid-stream can now be reloaded against the same token-shard to
continue training — the shard supplies the corpus, the checkpoint supplies the
weights / optimizer moments / step / RNG. Resume is **bit-for-bit deterministic**:
`train(K)` streamed in one go equals `train(K1)` → checkpoint → `train(K)` streamed,
verified at byte **and** BPE width (the streamed path touches no RNG, and the schedule
horizon is held fixed, exactly like the in-memory resume). Because a streamed corpus
holds the tokens on disk (`g_data == 0`) and never re-encodes, the loader requires the
shard to carry the **EXACT** tokenizer the checkpoint trained with — kind, base size,
merge count, every base-vocab byte, and every merge pair — not just the base vocab the
in-memory resume path checks (which adapts via re-encode). This closes a real hole the
naive check would miss: a BPE shard whose base vocab happens to match a byte checkpoint
would otherwise load and then stream ids ≥ Vb straight past the byte model's embedding
table; now both directions reject cleanly with `-15`. The in-memory resume path is
unchanged (its grad-checks stay green), and the default run is byte-identical to 1.6.2.
**1032 → 1039** checks green x86_64 + aarch64/qemu; lint + fuzz + `make smoke` (new
resume-from-stream round-trip + vocab-mismatch cases) green.

### Added
- **`--load` + `--stream-corpus`** (resume-from-stream): supported in `src/main.cyr`
  (the prior rejection is removed); the corpus streams from the shard while the
  checkpoint restores the model.
- **`test_resume_stream`** (`tests/attn11.tcyr`): `train(K)` streamed == `train(K1)` →
  in-memory checkpoint round-trip → `train(K)` streamed, params bit-for-bit; plus the
  tokenizer-mismatch rejection (`-15`). **+7 checks** (1032 → 1039), dead-last.
- **Smoke** (`Makefile`): a valid `--stream-corpus --save` → `--stream-corpus --load`
  resume round-trip, and a BPE-shard-against-byte-checkpoint mismatch reject.

### Changed
- `ckpt_load_buf` (`src/persist.cyr`): the corpus-vocab consistency check splits into
  an in-memory branch (`g_data != 0`, base-vocab match, the existing re-encode path)
  and a **streamed branch** (`g_stream != 0`, full-tokenizer identity: kind + Vb + K +
  base vocab + all merge pairs, exempt from the `-39` retained-bytes requirement since
  the shard reads directly). The in-memory branch is behaviorally identical to 1.6.2.

## [1.6.2] - 2026-06-14

**Streaming token-shard ingestion (1.6.x group; the RAM-independent large-corpus
path).** Two new flags decouple corpus size from RAM. **`--encode-shard PATH`**
pre-encodes the loaded corpus (byte-level or `--bpe`) to a self-describing
**token-shard** — a small header + the tokenizer (byte vocab + BPE merges, exactly
as a checkpoint carries it) + the packed token ids — then exits.
**`--stream-corpus PATH`** trains / evals *from* a shard **without loading the
tokens into RAM**: `gd_ld` pulls corpus windows by offset through a single 64 K-token
chunk cache (file `lseek`+`read`, or a memory blob in the test), so RAM is
O(model + chunk) regardless of corpus size — a GB shard trains in ~13 MB. The key
design property: `gd_ld` is the *only* corpus-token reader, so streaming is a
read-through cache inside it and **`sample_window` / `eval_corpus` / the model are
untouched** — byte-identity is structural, not re-verified per call site. Verified
bit-for-bit: a streamed run reproduces the in-memory run's params at byte + BPE
width, across chunk boundaries, on x86_64 **and** aarch64/qemu (the real
`open`/`lseek`/`read` path). `scripts/c4_sample.py --emit-shard` is the GB-scale
producer: it streams C4 and writes a byte-level shard in bounded RAM, **byte-identical
to `attn11 --encode-shard`** on the same text (matching adaptive first-appearance
vocab). Hostile shards are rejected before the tokenizer is installed (a distinct
`-60..` code range, mirroring the checkpoint loader's tokenizer/merge-DAG checks)
and validated against the real file size, so a window seek can never pass EOF; the
fuzz harness adds 500 shard-metadata rounds. The **default run stays byte-identical**
to 1.6.1 (default / preset / BPE / ternary / diffusion / ssm-hybrid all verified).
Streaming is Linux-only (`lseek`); the agnos target rejects `--stream-corpus` (-73).
Resume-from-stream (`--load` + `--stream-corpus`) and BPE GB-scale shards are
documented fast-follows. **1014 → 1032** checks green x86_64 + aarch64/qemu; lint +
fuzz + `make smoke` (new encode/stream + bad-shard cases) green. See
[`docs/architecture/007-streaming-token-shards.md`](docs/architecture/007-streaming-token-shards.md).

### Added
- **`--encode-shard PATH`** (`src/main.cyr`, `src/stream.cyr`): write the in-memory
  corpus (byte or BPE) to a token-shard, then exit — a one-shot pre-encode.
- **`--stream-corpus PATH`** (`src/main.cyr`, `src/stream.cyr`, `src/train.cyr`):
  train / eval from a token-shard with RAM independent of corpus size.
- **`src/stream.cyr`**: the token-shard format — `SHARD_MAGIC` "ATTNSH01", the
  serializer (`shard_serialize` / `shard_save_file`), the hostile-input-safe reader
  (`shard_open`), and the shared metadata validator (`shard_validate_buf` /
  `shard_validate_tok`, the merge table as a well-founded DAG with bounded expansion).
- **Streaming chunk cache** (`src/train.cyr`): `g_stream*` state + `stream_tok` (a
  read-through single-chunk cache) behind a `gd_ld` branch; `STREAM_CHUNK()` = 65536.
- **`file_seek`** (`src/fileio.cyr`): a raw `lseek`(SEEK_SET) wrapper, arch-dispatched
  like `_fdatasync` (the stdlib ships none).
- **`scripts/c4_sample.py --emit-shard PATH`**: emit a byte-level GB-scale shard in
  bounded RAM (two streaming passes), byte-identical to `attn11 --encode-shard`.
- **`test_stream_ingest`** (`tests/attn11.tcyr`): pins streamed-vs-in-memory training
  bit-for-bit (byte + BPE), round-trip fidelity across chunk boundaries (tiny forced
  cap), and hostile-metadata rejection. **+18 checks** (1014 → 1032), dead-last
  (RNG-consuming + `model_init`-reseeding, X019/X015 discipline).
- **Fuzz** (`tests/attn11.fcyr`): 500 shard-metadata rounds (wild triples, clobbered
  merges, truncation, random headers) — `shard_validate_buf` must reject, never crash.
- **Smoke** (`Makefile`): a valid `--encode-shard` → `--stream-corpus` round-trip plus
  missing / non-shard / conflicting-flag cases (reject cleanly, never crash).

### Changed
- `gd_ld` (`src/train.cyr`) routes through the chunk cache when `g_stream != 0`
  (never taken on the default path — the no-flag run is byte-identical); the
  training/eval guards (`eval_corpus`, `eval_diffusion`, `main`) accept a streamed
  corpus; `eval_corpus_buf` disables streaming for the held-out pass so it reads the
  in-memory held-out buffer, then restores.

## [1.6.1] - 2026-06-14

**M16 — the i64-add ternary matmul + bench, increment 2 (E6); closes the M16 gate.**
The BitNet realization of `--ternary`: `x·W_eff = γ·(x·t)`, `t ∈ {−1, 0, +1}`, collapses
the contracted-dim multiply to **add / subtract / skip** with one γ-scale per output
(M·N multiplies vs the dense M·K·N). Two attn11-local reference kernels
`ternary_matmul_fwd` / `ternary_matmul_dx` (in `ops.cyr`) implement the collapse and are
**grad-checked** (`test_ternary_matmul`: the forward and `dx` both pinned against the
SIMD-f64 `W_eff` path at **maxrel 0** — exact to rounding — and `dx` FD-checked at 1e-5;
`dW` is the unchanged STE pass-through already pinned in `test_ternary_quant`), then
**benched head-to-head** against the 1.6.0 SIMD-f64 path. **Honest result (X023):** on
x86_64 the collapse is **~3.0× slower** (matmul) / **~2.4× slower** (end-to-end) than the
SIMD-f64 path — `f64v_fmadd` does 4 fused multiply-adds per instruction while the collapse
is scalar add/sub/skip, so the wide-SIMD f64 multiply is already cheaper per element than
a scalar add (the integer-add win needs **activation quantization** and/or hardware
without wide FMA — the documented heavier follow-on, ADR 0014). So the **default ternary
forward keeps the SIMD-f64 path**; the collapse ships as the grad-checked + benched
reference kernel, wired into no run — **ternary *and* default runs stay byte-identical to
1.6.0** (default, preset, BPE all verified). **1010 → 1014** checks, green x86_64 **and**
aarch64/qemu; lint + fuzz + `make smoke` green. See ADR 0014 (updated consequence) and X023.

### Added
- **`ternary_signs` / `ternary_matmul_fwd` / `ternary_matmul_dx`** (`src/ops.cyr`).
  `ternary_signs(W, t, K, N)` fills `t` with the i64 signs (−1/0/+1) of `W` and returns
  `γ = absmean(W)` (γ·t reproduces `ternary_quant`'s `W_eff` value-for-value);
  `ternary_matmul_fwd` computes `y = b + γ·(x·t)` with the contracted dim as add/sub/skip;
  `ternary_matmul_dx` computes `dx = γ·(dy·tᵀ)` the same way. Reference kernels — the
  default ternary forward (`qlinear_fwd`/`qlinear_bwd`) is unchanged, so no run's numerics
  move.
- **`test_ternary_matmul`** (`tests/attn11.tcyr`, registered dead-last after the other
  ternary tests — the shared-RNG-stream discipline). Pins `signs·γ == W_eff` (value-exact),
  the collapse forward == SIMD-f64 `W_eff` forward, the collapse `dx` == `W_eff` `dx`, and
  FD-checks `dx` through the collapse. **+4 assertions (1010 → 1014).**
- **Ternary matmul bench** (`tests/attn11.bcyr`). Head-to-head at T×C×F = 16×32×128:
  SIMD-f64 vs i64-add, matmul-only and end-to-end (quant + matmul), with the `(x100)`
  ratio printed.

### Notes
- **X023** (the increment-2 bench): the honest negative above — the collapse is exact and
  grad-checked but ~2.4–3× slower than wide-SIMD f64 at this scale/hardware; the integer-add
  advantage lives at activation-quantized / non-FMA regimes (and the orthogonal *memory*
  win, 1.58 bits/weight). See `experiments.md`.
- ADR 0014's "Neutral" consequence is updated: increment 2 is shipped as a benched
  reference kernel with the measured result, not an assumed speedup.

## [1.6.0] - 2026-06-14

**M16 — ternary (BitNet-style) training, increment 1 (E6).** `--ternary` trains with
weights quantized to **{−1, 0, +1}** (BitNet b1.58, arXiv:2402.17764): each quantized
weight matrix `W` is replaced in the forward by `W_eff = γ·clamp(round(W/γ),−1,+1)`,
`γ = absmean(W)`, while the **master weights stay f64** (fake-quant). The backward is a
**straight-through estimator** that costs no new gradient math — `dx` flows through the
fixed `W_eff` (a normal linear backward) and `dW = xᵀ·dy` is the pass-through, which
rosnet's `linear_bwd` already computes without reading `W`. Scope for v1.6.0 is narrow —
**MHA + dense MLP + uniform + AR + learned-abs** (the other axes are documented
fast-follows) — so it lands one idea behind a tight grad-check, the way M15 diffusion
did. The no-flag/default run is **byte-identical** to 1.5.5/1.5.6 (default, preset, and
BPE runs all verified bit-for-bit). The **i64-add ternary matmul + a bench vs the
SIMD-f64 path** (the remaining M16 gate) is deferred to increment 2 — increment 1 reuses
the f64 `linear_fwd` for correctness first. See ADR 0014 and X022.

### Added
- **`--ternary`** (`src/main.cyr`, `src/ops.cyr`, `src/model.cyr`). Two attn11-local
  wrappers `qlinear_fwd`/`qlinear_bwd` (in `ops.cyr`, since the vendored
  `lib/rosnet.cyr` may not be modified) quantize `W` into a pre-allocated scratch
  `g_qscratch` (sized `C·F`, reused sequentially) and run the matmul/backward against
  `W_eff`; with `g_ternary == 0` they are exact passthroughs (byte-identical default).
  Wired into the 16 MHA + dense-MLP call sites (train / cached-decode / eval). Gated to
  mha + dense + uniform + AR + learned-abs at the CLI, with a `model_init_full` backstop.
- **Checkpoint v8** (`src/persist.cyr`). One `g_ternary` field at slot [23] (objective at
  [22], both written; a v8 image is AR). A ternary model writes v8; non-ternary AR still
  writes v5, hybrid v6, diffusion v7 — all **byte-identical**. v≤7 synthesize
  `ternary = 0`. Code `-48` rejects `ternary ∉ {0,1}`, `-49` a ternary image paired with
  mla/lin/ssm/rope/MoE/diffusion (validated before any allocation). The weight blob is
  unaffected — master weights serialize as f64 verbatim.
- **`test_ternary_quant`, `test_model_ternary`, `test_ckpt_ternary`** (`tests/attn11.tcyr`,
  registered dead-last — the shared-RNG-stream discipline). The op test FD-checks the
  `dx` path (smooth in `x` through the fixed `W_eff`, 1e-5) and the full-precision bias,
  pins `W_eff ∈ {−γ,0,+γ}` and `γ = absmean`, and pins the STE `dW` **bit-for-bit**
  against a plain `linear_bwd` (its definition — a naive FD of `dW` through the
  quantizer is meaningless). The full-model test FD-checks the smooth params (embeddings,
  final LN, biases) end-to-end through the quantized stack. The ckpt test round-trips v8
  and pins the `-48`/`-49` rejections. **986 → 1010** checks, green x86_64 **and**
  aarch64/qemu.
- **`make smoke`** gains ternary cases: hostile `--ternary --experts/--objective/--attn-kind`
  reject cleanly, a valid `--ternary` run builds + trains.

### Notes
- **X022** (the ternary-vs-f64 accuracy run): at reference scale ternary is **competitive
  with f64** (default config, 2000 steps: f64 **0.254** bits/byte — bit-for-bit X015 —
  vs ternary **0.228**; the ~1.58-bit constraint acts as a regularizer on the memorizable
  tiny corpus). Read honestly as "the grad-checked ternary trains and is competitive at
  this scale", NOT a general win — BitNet's real advantage is the memory/compute of the
  i64-add matmul at large scale (increment 2 + M16's scale work). See `experiments.md`.
- ADR 0014 documents the STE design and why `dW` is pinned, not FD'd.

## [1.5.6] - 2026-06-13

**Held-out (cross-corpus) eval — the X019 generalization follow-on.** A new
`--eval-corpus PATH` flag scores the model on a **disjoint** corpus: re-encode the
file through the **currently loaded tokenizer** (the same byte vocab / BPE merges,
no vocab-order check) and run the active objective's eval over it. This is the
apples-to-apples generalization metric X019 called for — bits/byte-on-own-corpus
penalizes a higher-entropy training set in absolute terms, so it can't show "more
clean data → better generalization"; a held-out pass can. Additive and surgical:
the no-flag/default run is **byte-identical** to 1.5.5; no new backward op, so the
grad-check count is structurally unchanged (the new test adds eval-only assertions).

### Added
- **`--eval-corpus PATH`** (`src/main.cyr`, `src/train.cyr`). Re-encodes a disjoint
  corpus through the loaded tokenizer into a packed buffer at the active token width
  (`g_data_w`: u8 byte-level / u16 BPE), temporarily swaps it in as the corpus, runs
  the objective-appropriate eval (AR `eval_corpus` → CE/token + bits/byte; diffusion
  → the masked-CE denoising grid + ELBO bound), and restores `g_data`/`g_datalen`.
  RNG-neutral (eval sets `g_training = 0`), so it never perturbs subsequent sampling.
  Combines with `--eval` (own-corpus then held-out both print) and works under
  `--gen-only --load` (score a saved checkpoint on unseen text). Unknown bytes (absent
  from a byte-level vocab) map to id 0; BPE simply replays its merges — the same
  idempotent re-encode the checkpoint loader already relies on. An explicitly-requested
  held-out eval that can't run (missing/empty/too-short file) sets a **non-zero exit**
  (mirrors `--save`), so a script can detect it; a hostile/missing path **never
  crashes** (new `make smoke` case).
- **`test_eval_held`** (`tests/attn11.tcyr`, registered dead-last — RNG-neutral, so the
  earlier tests' shared-stream positions are byte-for-byte unchanged). Pins the core
  invariant: fed the training corpus's **own** raw bytes, the held-out path reproduces
  `eval_corpus()` **bit-for-bit** (same bytes + same tokenizer ⇒ same id stream ⇒ same
  nats/bytes) for byte-level **and** BPE, restores `g_data`/`g_datalen`, and rejects a
  too-short buffer (−1) without indexing out of bounds. **977 → 986** checks, green on
  x86_64 **and** aarch64/qemu.

## [1.5.5] - 2026-06-13

**Hardening / audit / security pass (P(-1)) — closes the data-ingestion & curation
1.5.x arc.** A security/correctness audit of the surface the 1.5.x arc added: the
packed `g_data` token store + raised 64 MB cap (1.5.3), the `c4_sample.py` curation
script ingesting untrusted shards (1.5.1/1.5.2/1.5.4), and the char-diffusion path
(1.5.0). Adversarial multi-agent review — five read-only dimensions, each medium+
finding adversarially verified against the committed code. **One** confirmed finding,
fixed; four dimensions clean. The Cyrius binary is **unchanged** (the fix is
Python-side; CFG_VERSION bump only) — **977** checks unchanged.

### Fixed
- **Gzip-bomb / unbounded line buffering in `scripts/c4_sample.py`** (the one confirmed
  finding; medium). The script ingests untrusted gzipped JSON-lines shards and iterated
  them with `for line in gz:`, which materializes a whole line before yielding — a
  malformed/MITM'd member with a giant no-newline run (DEFLATE ~1000:1) decompresses to
  hundreds of MB in memory (**OOM**), and the `--max-bytes` guard runs only *after* the
  line is buffered. Fix: a bounded `iter_lines()` reading fixed 1 MB chunks, splitting
  on `\n` locally, **dropping** any runaway line over an 8 MB cap (real C4 docs are a
  few KB) and resyncing at the next newline — memory capped at ~chunk+max_line, the drop
  count reported (`oversized=N`), a valid doc after a bomb still recovered. Regression-
  verified: normal extraction unchanged (`oversized=0`); a 12 MB bomb completes (exit 0,
  no OOM, `oversized=1`); **re-curating the 4 MB sample is byte-identical to before**
  (well-formed shards yield identical text → X016/X017/X019 reproducibility preserved).

### Audit
- **`docs/audit/2026-06-13-1.5.x-hardening-audit.md`** (the ninth audit). Verdict
  **GO**, 0 residual blockers. Four dimensions returned zero findings with explicit
  coverage: the **packed store** (no integer overflow, no OOB, width-decision sound,
  alloc-fail handled, re-encode buffer sizing correct), the **corpus loaders + 64 MB
  cap** (clean over-cap rejection, every allocation under the 256 MB `ALLOC_MAX`), the
  **diffusion path** (in-bounds indexing, masked-CE div-by-zero guarded three ways, v7
  hostile-load rejects, NaN guard), and **checkpoint back-compat / memory** (packing is
  in-RAM only — format unchanged, v1–v7 load; the cap raise is a pure relaxation; the
  one-time u8→u16 widen is bounded). One finding refuted (the `--max-bytes`
  one-document overshoot — a documented streaming-stop semantic, binary hard-bounds
  ingestion regardless); two low advisories accepted (dedup sets bounded by
  `--max-bytes`; `--out` is expected dev-CLI behavior).

### Verified
- Cleanliness baseline + post-cut: `cyrius build` OK, lint 0 warnings, **977** grad-
  checks green on x86_64 AND aarch64/qemu; fuzz green; `make smoke` green; `make
  release` exit 0. Benchmark baseline captured (default step ~3.58 ms) — binary
  byte-identical across the cut, so no perf regression.

### Noted (deferred follow-on)
- A held-out **`--eval-corpus FILE`** flag (eval on a disjoint corpus through the
  loaded tokenizer) remains the clean way to score data's *generalization* value
  (X019's own-corpus-metric caveat) — a small additive feature for a future point
  release, out of this hardening pass's scope.

## [1.5.4] - 2026-06-13

**Curation at scale** (data-ingestion & curation 1.5.x arc, step 3; X019). The first
run to use 1.5.3's raised corpus ceiling: curate a **24 MB multi-shard** C4-en corpus
(6× the old 4 MB cap) and run the scaled data+capacity experiment vs the 4 MB
baseline. **Data + experiment only — the binary is unchanged** (CFG_VERSION bump for
`--version`; **977** checks unchanged).

### Added
- **X019** — scaled data+capacity experiment. Two curated C4-en corpora (4 MB/1-shard
  and **24 MB/12-shard**, both `c4_sample.py --curate`, BPE 256) × two model sizes
  (default ≈53 K, preset ≈232 K), matched compute. Eval bits/byte:

  | model | 4 MB curated | 24 MB curated |
  |-------|--------------|---------------|
  | default | 3.232 | 3.405 |
  | preset  | 2.666 | 2.741 |

  **Finding**: capacity is the dominant lever (default→preset −17.5% on 4 MB, −19.5%
  on 24 MB), and the diversity/volume penalty **halves with capacity** — the tiny
  model pays +5.4% bits/byte on the bigger diverse corpus (and its samples get more
  garbled), the preset only +2.8% (fluent, richer vocabulary). First attn11 evidence
  that diversity/volume starts paying off as capacity grows — validating the roadmap's
  sequencing of streaming + larger corpora with model scale (M16+). The 4 MB default
  cell **reproduces X017's 3.232 bit-for-bit**, re-confirming 1.5.3's transparency.
  Full analysis + the honest own-corpus-metric caveat in `docs/development/experiments.md`.

### Changed
- **`docs/examples/c4-english.md`** — added a "Curation at scale (1.5.4)" section with
  the recipe (`--shards 12 --max-bytes 24000000`) and the X019 grid.

### Noted (follow-on, not in this release)
- A held-out **`--eval-corpus FILE`** flag (eval on a disjoint corpus through the
  loaded tokenizer, no vocab-order check) is the clean way to score data's
  *generalization* benefit — bits/byte-on-own-corpus understates it. A small additive
  1.5.x follow-on; deferred to keep 1.5.4 binary-unchanged.

## [1.5.3] - 2026-06-13

**Token-packing unlock** (data-ingestion & curation 1.5.x arc, step 2; X018). The
corpus token stream `g_data` was one **i64 per token (8 B)**, so a 4 MB corpus cost
~32 MB and the in-RAM ceiling was ~32 MB against the 256 MB single-allocation cap.
1.5.3 stores it **packed** — `u8` for byte-level (vocab ≤ 256), `u16` for BPE
(vocab ≤ 768) — removing the 8×/4× bloat and lifting the cap to **64 MB** (the u16
`g_data` is then 128 MB, half the per-alloc cap). The model/training math is
untouched: the same token ids feed the same forward, so the **default run is
byte-identical** (verified — default/u8, BPE-64/u16, and `--preset` all match
1.5.2 byte-for-byte).

### Added
- **Packed `g_data` token store** — a `g_data_w` width global (1 = u8, 2 = u16) +
  width-generic accessors `_tw_ld`/`_tw_st`(buf, i, w) and `gd_ld`/`gd_st`(token
  index) over a byte buffer (`load8`/`store8`, `load16`/`store16` — zero-extending
  loads, low-byte stores; the same builtins `lib/cffi`/`slice`/`net`/`dynlib` use).
  Only `g_data` (the one buffer that scales with corpus size) is packed; the
  T-sized `A_tokens`/`A_targets`/`A_mask`/`G_win`/`g_enc_buf` stay i64. `main` sets
  the width before the corpus load (byte-level → u8, `--bpe` or `--load` → u16);
  `bpe_learn` self-widens a u8 corpus to u16 if a caller skipped that (BPE mints ids
  up to base+K−1 ≤ 766, which need u16). `tok_encode` gained an explicit output-width
  arg so it serves both the i64 prompt scratch (`g_enc_buf`, width 8) and the packed
  corpus rebuild (`g_data`, `g_data_w`).
- **`test_token_packing`** — pins the u8/u16 accessor round-trip (incl. boundary ids
  255 / 256 / 767), **width-invariance** (the same byte-level corpus yields IDENTICAL
  token ids at u8 and u16), and the `bpe_learn` self-widen. RNG-neutral, registered
  last so the diffusion group's pinned RNG stream is undisturbed. **966 → 977** checks.
- **X018** — the packing measurement: 8 B/token → 1 B (byte) / 2 B (BPE); corpus
  ceiling ~32 MB → ~128 MB (u16) / ~256 MB (u8) against the per-alloc cap; the
  `MAX_CORPUS_BYTES` raise to 64 MB; byte-identical default run confirmed.

### Changed
- **`MAX_CORPUS_BYTES` 4 MB → 64 MB** (`--corpus`/`--stdin` cap). Chosen so even the
  u16 corpus store (128 MB) sits at half the 256 MB single-allocation cap, with room
  for `g_text` (64 MB) + the model budget. An over-cap corpus still rejects cleanly
  (code −2, no crash) — verified at 65 MB.
- Docs/help updated to the 64 MB cap (`src/main.cyr` usage, `docs/STABILITY.md`,
  `docs/guides/getting-started.md`, `docs/examples/c4-english.md`).

### Verified
- **Byte-identical** default/u8, BPE-64/u16, and `--preset` runs vs 1.5.2.
- **977** grad-checks green on **x86_64 AND aarch64/qemu**; lint clean; fuzz green
  (100 random corpora + BPE round-trip); `make smoke` (hostile-CLI) green.
- A 6 MB corpus (byte + BPE) loads and trains (was over the old 4 MB cap); a 65 MB
  corpus rejects cleanly.

## [1.5.2] - 2026-06-13

**Quality-curating C4 sampler** — first step of the data-ingestion & curation 1.5.x
arc (per `docs/development/roadmap.md`): a tiny model is data-rich and capacity-poor,
so "data quality > volume". Tooling + data + an A/B experiment; no core binary change.

### Added
- **`scripts/c4_sample.py --curate`** — de-duplication (exact full-text + a 120-char
  normalized prefix), **multi-shard sampling** (`--shards N` spreads sampling across
  the crawl for diversity, not one consecutive block), and prose/register quality
  filters (letter & digit ratios, terminal punctuation, average word length,
  repetition, long-token spam). All stdlib + deterministic (stable hashing, no RNG);
  the multi-shard download is resilient (per-shard retries, skip-on-failure, a
  remaining-bytes budget that rebalances across a dropped shard). Defaults (no
  `--curate`, one shard) reproduce the 1.5.1 raw slice **byte-for-byte** (verified),
  so it stays a clean A/B baseline.
- **X017** — the raw-vs-curated A/B at iso-compute (default config + BPE 256). The
  quality filter alone (same shard) cut eval **bits/byte 3.43 → 3.23 (−5.9%)**;
  multi-shard diversity *raised* it (+2.7%) — a tiny model can't exploit diversity it
  can't fit, so **curate for quality now, diversity is a scale lever** (validates
  sequencing streaming + larger corpora with M16+). Recipe in
  `docs/examples/c4-english.md`.

## [1.5.1] - 2026-06-13

**C4 English experiment** — tooling + example for training attn11 on a real
large-corpus slice (the C4 `c4/en` dataset). No core binary change; a data-prep
helper, an example pipeline, and an experiment log. Demonstrates the diffusion-era
trunk (and the AR default) learning English statistics off web text.

### Added
- **`scripts/c4_sample.py`** — stream a small English sample out of C4 into a plain
  UTF-8 corpus file for `--corpus`, with **zero third-party deps** (stdlib `gzip` +
  `json`). C4's TFDS `c4/en` config is 305 GB and needs an Apache-Beam prep; instead
  the script streams ONE of C4's public gzipped JSON-lines shards (`allenai/c4`, the
  raw mirror of the same corpus) and stops at `--max-bytes`, so it downloads only ~a
  few MB, not the 319 MB shard. Reads a URL (urllib) or a piped shard (`--url -`).
- **`docs/examples/c4-english.md`** — the stream → train → sample recipe, why the
  full TFDS pipeline is skipped, honest expectations (a tiny model produces
  English-*flavored* text, not fluent prose), and measured results.
- **X016** — the C4-English run: a 53 K-param default+BPE model over a 4 MB C4 slice
  reaches 3.43 bits/byte and samples recognizable broken English; the `--preset`
  (232 K params, ctx 64) on the same slice reaches 2.70 bits/byte with visibly more
  word-shaped output — same data, better model ⇒ better English.

### Changed
- **`.gitignore`** — ignore `/data/` (sampled corpora + shards are large and
  regenerable; never committed).

## [1.5.0] - 2026-06-13

**Char-diffusion objective** (M15, E5; ADR 0013) — the first *training-objective*
departure from the autoregressive trunk. `--objective diffusion` trains a masked
absorbing-state diffusion model (D3PM/MDLM lineage): drop the causal mask, corrupt
a window by replacing positions with a learned `[MASK]` embedding, and predict the
originals with a **bidirectional** model; decode is MaskGIT-style confidence-ordered
parallel unmasking, not left-to-right. Opt-in and additive — the no-flag AR run is
**byte-identical**, every v1–v6 checkpoint still loads, and the milestone's two
hand-derived backwards (the masked-CE and the bidirectional attention) each land
behind a finite-difference grad-check.

### Added
- **`--objective ar|diffusion`** (default `ar`) + `--decode-steps N` /
  `--decode-schedule {cosine,linear}`. Scope for v1.5.0: MHA (GQA allowed) +
  learned-abs + dense + uniform (lin/ssm are causal recurrences; mla/MoE/RoPE-
  diffusion are additive fast-follows).
- **Masked cross-entropy** (`softmax_xent_masked_fwd`/`_bwd`, `src/ops.cyr`): mean
  CE over the masked positions only, gradient zeroed at given positions. Grad-check
  `test_masked_ce` (all-ones ≡ plain CE; all-zeros ⇒ 0).
- **Bidirectional attention** (`g_bidir`, `src/attn.cyr`): the causal `j<=i` loop
  bound becomes the full square under diffusion; the softmax-backward sum uses the
  same range. Grad-check `test_attn_bidir` (T≥3, with a future-attending pin that
  catches a fwd+bwd-both-causal regression the FD alone would miss).
- **Learned `[MASK]` embedding** (`src/model.cyr`): a `C`-vector appended after
  `lnf_b`, present only under diffusion (`g_NP += C` gated), so AR layout / RNG draw
  order / Adam state / checkpoints are byte-identical; the weight-tied head is
  untouched. Full-model grad-check `test_model_diffusion` (FDs both `mask_emb` and
  `tokemb` with mixed masked/given positions).
- **Diffusion sampler + decode** (`src/train.cyr`): `sample_window_diffusion` /
  `diffuse_mask` (per-example mask ratio t~U(0,1), ≥1-mask floor); `gen_diffusion`
  (uncached bidirectional, cosine/linear schedule, greedy + frozen tie-break,
  deterministic). Decode-determinism test.
- **`eval_diffusion` / `eval_diffusion_grid`**: denoising bits/byte at a mask-ratio
  grid {10,30,50,70,90}% + the ELBO bound (the mean — the MDLM 1/t weight cancels
  the t-scaling of the masked count). `--eval` reports this for a diffusion model.
- **Checkpoint v7**: the `objective` descriptor at slot [22] + the `+C` mask_emb in
  NP. v7 round-trip + `-47` rejection tests; 500 v7 fuzz rounds. A diffusion image
  writes v7; uniform AR still writes v5 and hybrid AR v6 (byte-identical).
- Diffusion bench case (fwd+bwd step + T-round parallel decode); **X015** (the
  honest matched-compute AR-vs-diffusion comparison).

### Changed
- `model_init_full` gains a trailing `objective` param (the delegators pass 0);
  `persist.cyr` accepts versions 1..7 (v≤6 synthesize `objective = 0`).

### Notes
- Diffusion mode is bidirectional, so attention is O(T²) (vs causal's half). At
  reference scale the greedy decode tends to collapse toward high-frequency tokens —
  a known dLLM-at-small-scale limitation, not a correctness issue (the grad-checks
  are tight); see X015 for the honest comparison and the ELBO-vs-exact-NLL caveat.

## [1.4.6] - 2026-06-13

**Benchmarking pass.** A dedicated perf release: one canonical bench run across the
whole mixer family on the current binary, the time-series and the perf doc brought
current (both had stalled — the CSV at 0.9.0, `docs/benchmarks.md` had no
MoE/linear/SSM/hybrid sections), and the rung-d padded-layout cost pinned. No
behavior change — measurement + docs, plus two param-count prints in the bench.

### Added
- **`docs/benchmarks.md`** — the missing sections: MoE (1.3.0), the sequence-mixer
  family (linear/SSM, 1.4.0/1.4.2), and the per-layer hybrid + padded layout
  (1.4.3/1.4.4), with a unified comparison table (step time, cached-decode latency,
  decode-cache bytes, scaling, params) from one canonical run, and the
  attention-fraction cache curve.
- **`bench-history.csv`** — a current `1.4.6` row (the time series was stale at
  0.9.0). The default-config training step is flat from 0.4.0 → 1.4.6 (~3.6 ms,
  ~4 450 tok/s b=16): the M12–M14 arc added five opt-in axes with zero regression
  to the no-flag path.
- **`X014`** (experiments ledger) — perf consolidation: the latency/cache/param
  table across all mixers + the headline finding that the **rung-d padding is
  memory-only** (the mha/ssm 1/3 hybrid step, 4.90 ms, equals the per-layer mix
  (1·MHA + 2·SSM)/3 = 4.94 ms — the zeroed pad is never read, so it costs params +
  Adam moments, not FLOPs).
- Bench harness: param-count prints for the two hybrid entries (quantifying the
  padding cost — mha/ssm +1 440 params / ~4% vs pure SSM; mha/lin free).

### Notes
- Confirmed: linear ≈ MHA in step/decode (constant-T cache); SSM ~1.58× the step
  (the O(T·C·N) scan) for a constant C·N cache; MoE ~1.95× the step at top-2 with
  5.5× the params (N=8). Numbers are the default config (V=25, C=32, T=16, NL=3),
  x86_64, stable to a few percent.

## [1.4.5] - 2026-06-13

**Hardening pass (P(-1)) — closes the 1.4.x arc.** A security/correctness audit of
the 1.4.x surface (the per-layer hybrid dispatch, the rung-d padded uniform-stride
layout, checkpoint v6, and the `--attn-every` CLI) via an adversarial multi-agent
review: five independent read-only dimensions, each finding then adversarially
verified against the committed code and live repro builds. **One** confirmed
finding (a CLI memory-safety bug), fixed; the other four dimensions came back
clean. No behavior change to training, the checkpoint format, or any valid run.

### Fixed
- **CLI stack-buffer overflow (security).** `--attn-every K` filled the fixed
  128-slot stack buffer `lkinds[1024]` with one entry per layer, but `--layers`
  (`cfg_nl`) was not bounded before that loop — the NL≤128 cap is enforced inside
  `model_init`, which runs *after*. So `--layers N --attn-every K` with N>128 (no
  `--load`) wrote 8·N bytes past the buffer — confirmed **SIGSEGV** at
  `--layers 100000 --attn-every 2`. Same class as the M7 `--layers` heap-OOB. Fixed
  with a `cfg_nl` bound (`1..128`, the buffer/`model_config_ok` cap) before the
  loop; the exploit now rejects cleanly. (`--layers` without `--attn-every` was
  always safe — `model_config_ok` rejects it before any allocation.)

### Added
- **`make smoke`** (in the `release` gate): a CLI regression that asserts hostile
  `--layers`/`--attn-every` combinations reject cleanly (exit < 128, never a
  signal) and a valid hybrid still builds — the grad-check and fuzz harnesses cover
  the math and the checkpoint loader but not the CLI arg path, which this closes.
- **Audit report** `docs/audit/2026-06-13-1.4.x-hardening-audit.md` (5 dimensions,
  dispositions, the finding + fix + regression, accepted residuals). The checkpoint
  format spec comment (persist.cyr) updated to document the **v6** per-layer region
  + v1–v5 back-compat (uniform models still write v5, byte-identical).

### Verified (audit, no change needed)
- Hostile v6 images are rejected cleanly (`-46`/`-10`/`-11`/`-18`); the per-layer
  region read is bounded before access; the padded-`np` math cannot overflow under
  the dim caps; v1–v5 load unchanged; the no-flag run stays byte-identical; the
  padded-region tail is zero by construction (`t_alloc` zeroes) and untrained; the
  mixed hybrid backward + cached decode are grad-/bit-checked (X012/X013 suites).

**Any-mixer hybrids (M14 rung d, E4) — completes M14.** Lifts 1.4.3's layout
restriction so a hybrid can interleave ANY of the four mixers `{mha, mla, lin, ssm}`
— including the survey's strongest pairing, full attention ⊕ the selective SSM
(attn11's best single mixer). The trick: each block's K/V weight region is **padded
to the max `_kvw` over the kinds present** (`_kvw_hyb`), so the per-block stride
stays uniform — only `_kv_weight_size()` plus the per-layer weight-init and cache
gates change, NOT every within-block offset (no per-layer-offset refactor). A
layer of a smaller kind tiles its own weights and leaves a zeroed pad. Opt-in and
additive — a no-flag run is byte-identical; checkpoint v6 is unchanged in shape
(it already carries the per-layer kinds, 1.4.3), the loader just sizes the padded
block the same way. `{mha, gqa, lin}` hybrids stay exact (shared `_kvw`, no pad).

### Added
- **`--attn-every K` now accepts any base** (`--attn-kind {mha, lin, mla, ssm}`):
  a full-attention block every K-th layer, the base mixer elsewhere. For an
  mla/ssm base the shared `--latent-dim` applies to those layers; the MHA blocks
  ignore it. (1.4.3 allowed only {mha, lin} bases.)
- **`_kvw_hyb`** (model.cyr): the padded per-block K/V-region size = max `_kvw`
  over the present per-layer kinds. `_kv_weight_size()` returns it for a hybrid
  (the single kind's `_kvw` for a uniform model — byte-identical). The weight-init
  loop branches per layer on `_lk(L)`; per-kind caches (`LA_c`, the ssm caches,
  `g_lin_state`) are held when ANY layer uses that kind (`_any_kind`).
- **`ckpt_expected_np_kvw`** (persist.cyr): the np computation for a given
  K/V-region size, so the v6 loader sizes a padded hybrid block exactly as
  model_init lays it out (`_kvw_hyb`); `kv_cache_bytes` sums the per-layer caches
  for all four kinds (mha K/V, lin/ssm constant state, mla latent).
- Tests: `test_model_hybrid_ssm` + `test_model_hybrid_mla` (the MIXED
  SSM/MLA ⊕ MHA full-model grad-checks through the padded layout, ~1e-4);
  `test_kv_hybrid` extended with mha/ssm + mha/mla bit-identity decode;
  `test_ckpt_hybrid` extended with a padded mha/ssm v6 round-trip; alloc-accounting
  + config-cap pins for mla/ssm hybrids. **857 → 907** checks. X013 (the
  attention ⊕ SSM ratio sweep) + a mha/ssm bench entry. ADR 0012.

### Changed
- `_hybrid_kinds_ok` drops the `_kvw`-equality (uniform-stride) requirement —
  padding removes it — and keeps the cross-cutting constraints: learned-abs
  positions, full heads (`nkv == nh`), and a valid shared latent iff any mla/ssm
  layer. `model_alloc_bytes_hyb` takes the per-layer `kinds` pointer (replacing the
  1.4.3 `lin_extra`/`pl` flags) and counts each present kind's caches. The summary
  print shows the real hybrid base (mha/mla/lin/ssm). The MHA/MLA/lin/SSM/MoE paths
  and the no-flag run are unchanged; `{mha,gqa,lin}` hybrids are byte-identical to 1.4.3.

### Performance
- Attention-fraction sweep, base SSM (default config, 1200 steps; the padding lifts
  the hybrid param count to MHA's 39 488 vs pure SSM's 38 048):

  | attention | config             | bits/byte | decode cache |
  |-----------|--------------------|-----------|--------------|
  | 0/3 (0%)  | pure ssm           | **0.218** | 12 288 B     |
  | 1/3 (33%) | ssm --attn-every 3 | 0.224     | 16 384 B     |
  | 2/3 (67%) | ssm --attn-every 2 | 0.219     | 20 480 B     |
  | 3/3 (100%)| pure mha           | 0.279     | 24 576 B     |

  The decode cache is a continuous knob from pure-SSM's constant `C·N` (12 288 B) to
  pure-MHA's `∝T` K/V (24 576 B) — each attention layer trades constant state for
  T-growing K/V. bits/byte within noise across ratios (all under pure-MHA, near pure
  SSM) — a "trains + grad-checks", not a scaling claim. Hybrid fwd+bwd step ~5.0 ms.

## [1.4.3] - 2026-06-13

**A per-layer mixer hybrid (M14 rung c, E4) — interleave attention with a cheap
mixer.** `--attn-every K` places a full-attention (MHA) block at every K-th layer
and a gated-linear block elsewhere — the survey's "a few attention layers among
many cheap recurrent ones" structural lever. The global `attn_kind` becomes a
per-layer `g_layer_kind`, read only by the three mixer-dispatch helpers. The
hybrid is restricted to LAYOUT-COMPATIBLE kinds {mha, gqa, lin} (gated-linear
reuses MHA's projections, ADR 0009), so the per-block stride stays uniform — no
per-layer parameter-offset refactor, and the hybrid is **parameter-free**. What it
buys is a knob on the decode cache: the attention fraction sets how much of the
cache is T-growing K/V vs constant state. Opt-in and additive — a no-flag run is
byte-identical. First checkpoint **format bump (v6)**: a hybrid carries its
per-layer pattern; uniform models still write v5, byte-identical.

### Added
- **`--attn-every K`**: a full-attention block every K-th layer (`L % K == 0`),
  the `--attn-kind` base (mha/lin) elsewhere. The attention-fraction knob for the
  hybrid-ratio sweep. Collapses to a uniform model when the pattern is one kind.
- **Per-layer dispatch** (`g_layer_kind` + `_lk(L)`): the three `_attn_block_*`
  helpers read the per-layer kind; uniform models (`g_layer_kind == 0`) get the
  global back, so this is byte-identical until a hybrid is built. `model_init_full`
  carries the per-layer array; `model_init_moe` is the uniform delegator.
- **Hybrid validity** (`_hybrid_kinds_ok`): the uniform-stride invariant — every
  layer's `_kvw` must equal the base's (so np/stride are unchanged), base in
  {mha, lin}, learned-abs positions. Rejects MLA/SSM layers (different `_kvw`).
- **Checkpoint v6** carries the NL per-layer kinds (after the fixed header, before
  the vocab); the loader rebuilds the hybrid and rejects an image whose per-layer
  kind breaks the invariant (`-46`). v≤5 synthesize the uniform default.
- Hybrid tests: `test_model_hybrid` (mixed-mixer full-model grad-check, ~1e-5),
  `test_kv_hybrid` (cached-decode bit-identity, two interleavings), `test_ckpt_hybrid`
  (v6 round-trip + `-46` rejects), config-cap + alloc-accounting pins. **801 → 857**
  checks. Hybrid-ratio sweep (X012) + a hybrid bench entry. ADR 0011.

### Changed
- `kv_cache_bytes` SUMS the per-layer caches for a hybrid (T-growing K/V for the
  attention layers + constant lin state for the rest). `g_lin_state` is allocated
  whenever ANY layer is linear; `model_alloc_bytes_hyb` accounts the per-layer
  array + the lin-state extra. `_gen_bits` factored into a shared `_gen_verify`
  body (uniform + hybrid drivers). The MHA/MLA/lin/SSM/MoE paths and the no-flag
  run are unchanged.

### Performance
- Attention-fraction sweep (default config, 1200 steps, embedded corpus;
  parameter-identical across the sweep — the hybrid only redistributes the cache):

  | attention | config             | bits/byte | decode cache | vs MHA |
  |-----------|--------------------|-----------|--------------|--------|
  | 0/3 (0%)  | pure lin           | 0.239     | 6 144 B      | 0.25×  |
  | 1/3 (33%) | lin --attn-every 3 | 0.244     | 12 288 B     | 0.50×  |
  | 2/3 (67%) | lin --attn-every 2 | **0.234** | 18 432 B     | 0.75×  |
  | 3/3 (100%)| pure mha           | 0.279     | 24 576 B     | 1.00×  |

  The decode cache scales with the attention fraction (the lever); at this
  reference scale the bits/byte spread is within noise (all hybrids beat pure-MHA,
  edge pure-lin) — a "trains + grad-checks", not a scaling claim. Hybrid fwd+bwd
  step ~3.73 ms (≈ the linear step; two of three blocks are linear).

## [1.4.2] - 2026-06-12

**Selective state-space model (M14 rung b, E4) — the third sequence mixer.**
`--attn-kind ssm` adds a minimal Mamba-lite diagonal SSM: a per-channel `N`-state
recurrence whose Δ, B, C are all functions of the input (the *selective* scan),
with the `exp(Δ·A)` discretization and a learned diagonal `A`. The earned
milestone is the **hand-derived BPTT through the data-dependent scan** —
grad-checked bit-tight. Like gated linear attention, the decode cache is the
constant `C·N` state, not a T-growing K/V. Opt-in and additive — a no-flag run is
byte-identical; it lands in its own `attn_ssm.cyr` (the 1.4.1 pattern).

### Added
- **`--attn-kind ssm`** (`attn_ssm.cyr`): the selective SSM. Per channel c, state
  `h_t[c,n] = exp(Δ_t[c]·A[c,n])·h_{t-1}[c,n] + Δ_t[c]·B_t[n]·a_t[c]`,
  `y_t[c] = Σ_n C_t[n]·h_t[c,n] + D[c]·a_t[c]`, with `Δ = softplus(a·W_dt)`,
  `B = a·W_B`, `C = a·W_C` (selective). Reuses Wq (as W_dt) and Wo (output
  proj) — so it rides `attn_kind = 3` and **checkpoint v5 carries it (no format
  bump)**, with the state size `N` reusing the `latent_dim` field. A inits to a
  negative ramp (S4D-style decay spread), D to 1 (identity skip).
- **Hand-derived BPTT** (`ssm_fwd`/`ssm_bwd`): the reverse scan accumulates `dh`
  through the data-dependent `exp(Δ·A)` transition; Δ/B/C/A/D/x all receive
  gradient (the selectivity). Grad-checked (`test_ssm_core`, ~1e-7) on every
  parameter + the input. Constant-state cached decode (`ssm_fwd_row`) bit-identical
  to the batch scan (`test_kv_ssm`).
- Mixer comparison (X011: SSM vs linear vs MLA vs MHA) + an SSM bench entry. ADR
  0010 (the selective-SSM design + the Wq/Wo + latent_dim reuse).

### Changed
- `_kvw` gets the `attn_kind == 3` region (`3·C·N + C` = A/W_B/W_C/D); `_o_ssm*`
  offsets; the 3 dispatch helpers + config/init/alloc/persist gain the SSM case.
  `kv_cache_bytes` reports the constant `NL·C·N` state for the SSM. The MHA/MLA/
  linear/MoE paths and the no-flag run are unchanged.

### Performance
- Mixer comparison (default config, 1200 steps, embedded corpus):

  | mixer | bits/byte | params | decode cache |
  |-------|-----------|--------|--------------|
  | MHA   | 0.279     | 39 488 | 24 576 B (∝ T) |
  | MLA   | 0.273     | 37 952 | 6 144 B (∝ T)  |
  | linear| 0.239     | 39 488 | 6 144 B (const)|
  | **SSM** | **0.218** | 38 048 | 12 288 B (const) |

  At this reference scale the selective SSM edges every other mixer on bits/byte,
  with a cache that is constant in T (8× under MHA at the preset T=64). Train step
  ~5.6 ms (the O(T·C·N) scan, ~1.56× the dense ~3.6 ms); cached gen ~258 µs/token.

### Tests
- **727 → 801** checks (x86_64 AND aarch64/qemu): `test_ssm_core` (per-op BPTT,
  ~1e-7), `test_model_ssm` (full-model 1e-3), `test_kv_ssm` (cached bit-identity),
  `test_ckpt_ssm` (v5 round-trip + `-40`/`-41`/`-42` rejections), SSM alloc-accounting
  + config-cap pins.

### Notes
- M14's remaining rung (c) — per-layer mixer interleaving (the hybrid-ratio sweep)
  — is next: turn the global `g_attn_kind` into a per-layer kind read inside the
  three dispatch helpers (the 1.4.1 refactor localized that). A vidya-scale bake-off
  across all four mixers is the natural follow-on X-entry.

## [1.4.1] - 2026-06-12

**Refactoring sweep — no behavior change.** A maintenance release that reorganizes
the mixer/attention machinery so the upcoming M14 rungs (a selective SSM, then
per-layer mixer interleaving) are cheap to add. The no-flag run is byte-identical
(loss 0.31234/0.22803 at steps 250/500, unchanged), **727 checks** unchanged on
x86_64 AND aarch64/qemu, and every checkpoint round-trips identically. Each step
landed behind the green gate (grad-checks + byte-identical default + both arches).

### Changed
- **One mixer-dispatch point** (`model.cyr`): the `if/elif (attn_kind…)` attention
  sublayer selection — previously inlined in `model_forward`, `model_eval_window`,
  `model_backward`, and `model_fwd_row` — is now three helpers (`_attn_block_fwd`,
  `_attn_block_bwd`, `_attn_block_fwd_row`). A new mixer adds one case in each, not
  in four functions; the M14 per-layer hybrid flips `g_attn_kind` to a per-layer
  lookup in one place.
- **Shared per-block param arithmetic** (`model.cyr` + `persist.cyr`): the K/V and
  MLP weight-region sizes are now pure descriptor-parameterized helpers
  (`_kvw`/`_mlpw`), used by both the offset helpers (`_kv_weight_size`/
  `_mlp_weight_size` wrap them) and the checkpoint validator (`ckpt_expected_np`).
  One source of the block-layout sizing — the M13/M14 model↔persist keep-in-sync
  hazard is gone (a new mixer's param region is defined once).
- **`attn_linear.cyr`**: the gated-linear mixer (`lin_core_*`, `attn_lin_*`) is
  split out of `attn.cyr` into its own file, establishing the one-file-per-mixer
  pattern (the M14 selective SSM lands as its own file next). `attn.cyr`
  1266 → 976 lines; entries gained an `include "src/attn_linear.cyr"`.
- **Test dedup**: the six near-identical 58-line `_gen_bits_*` cached-vs-uncached
  bit-identity helpers collapse to one parameterized `_gen_bits` driver + six thin
  one-line wrappers (call sites unchanged). `attn11.tcyr` −~280 lines.

### Notes
- Pure reorganization: `src/*.cyr` is identical in effect to 1.4.0 (no new flags,
  no checkpoint change — saves stay v5). Next: M14 rung (b), a minimal selective
  SSM (`attn_kind = 3`, `attn_ssm.cyr`), then rung (c), per-layer mixer
  interleaving + the hybrid-ratio sweep.

## [1.4.0] - 2026-06-12

**Gated linear attention (M14 rung a, E4) — the arc's first non-softmax sequence
mixer.** `--attn-kind lin` replaces the softmax/PV core with a causal RetNet-style
**retention recurrence** `S_t = γ_h·S_{t-1} + k_t⊗v_t`,
`out_t = (1/√hd)·S_t^T q_t`, with a fixed per-head decay `γ_h = 1−2^{−(3+h)}`
(parameter-free, like RoPE). It reuses the MHA Q/K/V/O projections, so it rides
the existing `attn_kind` descriptor (value 2) and **checkpoint v5 — no format
bump**. The headline: the decode cache is the **constant** `nh·hd²` retention
state, not a T-growing K/V. Opt-in and additive — a no-flag run is byte-identical.

### Added
- **`--attn-kind lin`**: gated linear attention (full heads, learned-abs
  positions; RoPE is softmax-only). New core `lin_core_fwd`/`lin_core_bwd` +
  wrappers `attn_lin_fwd`/`attn_lin_bwd` (`attn.cyr`). The hand-derived backward
  needs **no state caching** — `dq` via a forward S-recompute, `dk`/`dv` via a
  reverse `dS` accumulator. Pure multiply/add (no softmax/exp), so the grad-check
  is bit-tight (`test_lin_core` ~1e-9) and there's no x86-only trig/exp.
- **Constant-state cached decode** (`lin_core_fwd_row`/`attn_lin_fwd_row`,
  per-layer `g_lin_state`): one recurrence step per token against the persistent
  `nh·hd²` state (reset at window start / context-shift re-prime). Bit-identical
  to the uncached batch scan (`test_kv_lin`). `kv_cache_bytes` reports the state
  size — independent of T.
- A mixer comparison (X010, MHA vs MLA vs linear) + a linear bench entry
  (train-step, cached-gen, constant cache bytes). **ADR 0009** (the sequence-mixer
  axis: `attn_kind` as a mixer family, RetNet retention, fixed decay, MHA-layout reuse).

### Changed
- `model_config_ok` / `model_alloc_bytes` / the persist loader accept
  `attn_kind == 2` (full heads, no latent, learned-abs); `attn_arena_size` carries
  a small `2·hd²` lin scratch (S/dS), `model_alloc_bytes` the per-layer state cache.
  The MHA/MLA/MoE paths and the no-flag run are unchanged.

### Performance
- Mixer comparison (default config, 1200 steps, embedded corpus):

  | mixer | bits/byte | params | decode cache (B) |
  |-------|-----------|--------|------------------|
  | MHA   | 0.279     | 39 488 | 24 576 (∝ T)     |
  | MLA   | 0.273     | 37 952 | 6 144 (∝ T)      |
  | **linear** | **0.239** | 39 488 | **6 144 (constant in T)** |

  Linear matches MHA's parameter count (parameter-free over the projections) and,
  at this reference scale, edges it on bits/byte while holding a **constant** cache
  — at the preset (T=64) that's 16 384 B vs MHA's 262 144 B (16×). Train step
  ~3.8 ms (~6% over the dense ~3.6 ms); cached gen ~160 µs/token (the O(hd²) state
  update beats the O(T·hd) cache scan).

### Tests
- **673 → 727** checks (x86_64 AND aarch64/qemu): `test_lin_core` (per-op, 1e-9),
  `test_model_lin` (full-model 1e-3, incl. the now-real K-bias gradient),
  `test_kv_lin` (cached-vs-uncached bit-identity across shifts), `test_ckpt_lin`
  (attn_kind=2 round-trip + `-40`/`-41`/`-42` rejections), plus linear
  alloc-accounting and config-cap pins.

### Notes
- The retention backward is the only new hand-derived math; everything else
  composes grad-checked pieces. M14's rungs (b) a minimal selective SSM and
  (c) per-layer mixer interleaving (the hybrid-ratio sweep) are the follow-on
  increments; a vidya-scale perplexity bake-off across the mixer/attention axes is
  the natural next X-entry.

## [1.3.0] - 2026-06-12

**Mixture of Experts (M13, E8) — the first FFN-density axis on the 1.x arc.** The
dense GELU MLP in each block becomes **N experts + a top-K router**
(`--experts N --expert-topk K`), decoupling parameter count from per-token FLOPs.
The earned milestone is the **router backward**: a discrete top-K pick (frozen,
lower-index tie-break — bit-reproducible cross-arch) feeds a renormalized softmax
combine (Mixtral-style; the normalizer cancels), and a Switch-style load-balance
auxiliary loss keeps the experts from collapsing — **both hand-derived and
finite-difference grad-checked**. Opt-in and additive: `--experts 1` is the dense
baseline, so a no-flag run is **byte-identical**. Checkpoint **v5** records the
descriptor; v1–v4 still load.

### Added
- **`--experts N` / `--expert-topk K`** (N in 1..256; 1 = dense; K active
  experts/token, default 2). Per block: a bias-free router gate `C → N`, N experts
  each the dense `(C→F, GELU, F→C)` quad, packed array-of-structs (expert 0 aliases
  the dense MLP offsets, so the dense layout is unchanged). Output is the
  gate-weighted sum over the top-K experts.
- **Router combine op** (`moe_fwd`/`moe_bwd`, `ops.cyr`): router logits → top-K
  (frozen tie-break) → softmax over the selected logits → expert MLPs, gate-weighted.
  The backward sends gradient ONLY to the selected logits (straight-through for the
  discrete pick), composes each selected expert's MLP backward scaled by its gate,
  and accumulates tokens that share an expert. Per-op grad-checked (`test_moe_op`,
  1e-4) incl. top-1 (renorm gate ≡ 1 → zero combine gradient) and K=N edges.
- **Load-balance aux loss** (`moe_aux_fwd`/`moe_aux_dr`/`moe_aux_bwd`, Switch,
  arXiv:2101.03961): `L_aux = α·N·Σ fᵢ·Pᵢ` (α = 0.01), with the dispatch fraction
  `fᵢ` held constant (straight-through) and the mean router prob `Pᵢ`
  differentiated. Grad-checked against finite differences (`test_moe_aux`, 1e-5);
  added to the CE training loss, off the eval/bits-per-byte path.
- **Checkpoint v5** (`persist.cyr`): header slots `[20] num_experts`,
  `[21] expert_topk`; `ckpt_expected_np_moe` mirrors the expert+gate layout; new
  hostile-rejection codes `-44` (num_experts out of `1..256`) / `-45`
  (topk out of `1..N`), both bound **before** allocation. v1–v4 load (synthesize
  the dense MLP). Round-trip + rejection tests (`test_ckpt_moe`, `test_ckpt_v4_compat`).
- **Expert-utilization metric**: per-expert dispatch histogram + `moe_entropy`
  (normalized routing entropy, 1 = balanced, 0 = collapse), accumulated over the
  `--eval` pass and printed alongside total / per-token-active params.
- **Density-sweep experiment** (X009, `scripts/moe-sweep.sh`) + a MoE bench entry
  (train step + cached-gen + param count, `attn11.bcyr`).

### Changed
- **Toolchain pin `6.2.1 → 6.2.2`** (`cyrius.cyml`), with `cyrius update`
  resyncing `./lib/` (byte-identical snapshot — a clean patch realign; the pin and
  snapshot move together). Re-verified green on the realigned compiler.
- `model_init_moe` / `model_config_ok_moe` / `model_alloc_bytes_moe` /
  `ckpt_expected_np_moe` extend the `_arch` forms with `(num_experts, topk)`; the
  `_arch` forms delegate with the dense default, so every existing caller is
  unchanged. `eval_corpus` now reports **pure cross-entropy** bits/byte (subtracts
  the aux term; byte-neutral for the dense path).

### Performance
- MoE train step (default config, 8 experts, top-2): **~6.9 ms** vs the dense
  **~3.6 ms** (top-2 = two active expert MLPs + the router); 215 648 params vs the
  dense 39 488. Cached generation ~273 µs/token.
- Density sweep (default config, 1200 steps, embedded corpus, top-2): total params
  scale ~linearly with N (39 K → 1.62 M at N=64) while **per-token-active params stay
  ~65–71 K**; **routing entropy 0.993–0.999** (the aux loss keeps load balanced even
  at N=64); bits/byte best at N=8–16, rising past N=16 (over-parameterization at
  reference scale — the expected honest caveat). See X009.

### Tests
- **572 → 673** checks (x86_64 AND aarch64/qemu): `test_moe_op`, `test_moe_aux`,
  `test_model_moe` (full-model, 1e-3), `test_param_layout_moe`, `test_kv_moe`
  (cached-vs-uncached bit-identity, top-1/top-2/K=N + odd-T + 2-token window),
  `test_ckpt_moe` (v5 round-trip + `-44`/`-45`/`-10` rejections), `test_ckpt_v4_compat`,
  plus MoE alloc-accounting and config-cap pins. Fuzz extended (v5 base image; the
  `num_experts` field in the wild-field + boundary-combination modes).

### Notes
- The router/aux backward is the only new hand-derived math; everything else
  composes grad-checked pieces (`linear`, `gelu`, `softmax`). A vidya-corpus
  perplexity bake-off (MoE density vs dense vs the M12 variants) is the natural
  follow-on X-entry. New decision: **ADR 0008** (router combine + aux + frozen
  tie-break + the `experts==1`-is-dense invariant).

## [1.2.4] - 2026-06-12

**Toolchain realignment + docs.** A maintenance release — no feature change, the
no-flag run and every checkpoint byte-identical. The cyrius pin is realigned to
the installed compiler, and the docs are tidied for handoff now that M12 is
complete.

### Changed
- **Toolchain pin `6.1.37 → 6.2.1`** (`cyrius.cyml [package].cyrius`), with
  `cyrius update` resyncing the `./lib/` snapshot so the pin and snapshot move
  together (the standing rule). Re-verified green on the realigned toolchain:
  **572** checks on x86_64 AND aarch64/qemu, the `--agnos` static-ELF build, fuzz,
  and lint — `make release` exit 0, no shadow/drift warnings.

### Docs
- Roadmap trimmed to **forward-facing only** (M12 complete and removed from the
  milestone list; **M13 — Mixture of Experts** now leads). `state.md` carries a
  **handoff** section (build/test/release how-to, the invariants that matter, where
  things live) and a tightened loose-ends list. Flag/version/pin/count references
  swept current across `STABILITY.md`, `getting-started.md`, the ADR/architecture
  indices, and `sources.md`.

### Notes
- No source-behavior change: `src/*.cyr` is identical in effect to 1.2.3 (only the
  pin, `cyrius.lock`, `VERSION`/`CFG_VERSION`, and docs move). Next on the arc is
  **M13 — Mixture of Experts** (`--experts`, checkpoint v5).

## [1.2.3] - 2026-06-12

**Decoupled RoPE (M12 increment 5) — closes M12.** `--pos-kind rope-decoupled`
adds the faithful DeepSeek-V2 decoupled RoPE for MLA (arXiv:2405.04434): position
rides a **separate `d_rope` channel** that bypasses the latent compression, so the
latent stays absorbable and the cache stays small. The attention score splits
into a CONTENT term (over the compressed per-head K) plus a POSITION term (over
the rope channel), summed and scaled by `1/sqrt(hd + d_rope)`. Opt-in, additive —
a no-flag run is byte-identical; v4 value-fills the reserved `pos_kind = 2` +
`rope_dim` fields (no format bump). With this, M12's `--pos-kind` switch
(`learned` / `rope` / `rope-decoupled`) is complete.

### Added
- **`--pos-kind rope-decoupled` + `--rope-dim N`** (MLA-only; `d_rope` even,
  `2..d_model`, default ~`hd/2`). Two new bias-free projections per block:
  `W_QR` (per-head rope query, `C → nh·d_rope`) and `W_KR` (the **shared** rope
  key, `C → d_rope`, computed from `x` directly). Both rope parts are RoPE-rotated
  by absolute position; the shared `K^R` is one `d_rope` row per token.
- **Decoupled attention core** (`attn_dec_core_fwd`/`attn_dec_core_bwd`,
  `attn_mla_dec_fwd`/`attn_mla_dec_bwd`, `attn.cyr`): the two-term score with the
  shared rope key (`dKr` accumulates across heads). Reuses the `rope_apply_*`
  rotation primitives from 1.2.2; the novel hand-derived piece is the decoupled
  softmax/PV backward, grad-checked **bit-tight** in isolation
  (`test_attention_mla_dec`, dWqr/dWkr ~1e-6/1e-8) + full-model wiring
  (`test_model_mla_dec`).
- **Latent + rope KV-cache decode** (`attn_mla_dec_fwd_row`): the persistent cache
  holds the latent `c` (`d_c`) **and** the shared rope key `K^R` (`d_rope`) per
  token; each is rotated per absolute position on read. Cached-vs-uncached
  **bit-identity** gate across context-shifts (`test_kv_dec`, greedy + temperature,
  incl. a non-even content head dim and a degenerate 2-token window).
- **Layout / alloc / checkpoint** — `W_QR`/`W_KR` tile the block after the
  up-projections (FD-blind layout pin `test_param_layout_mla_dec`); alloc
  accounting covers the new caches (`test_alloc_accounting`); v4 `pos_kind = 2`
  round-trips with `rope_dim` (`test_ckpt_dec`) + hostile rejections (decoupled on
  non-MLA → `-41`, odd / out-of-range `d_rope` → `-43`). **470 → 572** checks green
  on x86_64 AND aarch64/qemu; fuzz + lint green.

### Changed
- The checkpoint loader accepts `pos_kind = 2` + a non-zero even `rope_dim` on an
  MLA image (bounded `2..C` before allocation). `ckpt_expected_np` and
  `model_alloc_bytes` gain the decoupled (`W_QR`/`W_KR` + the rope caches) terms.
- `kv_cache_bytes()` reports `NL·T·(d_c + d_rope)·8` for decoupled MLA — at
  `d_c = 16`, `d_rope = 4` that is **7680 bytes** (latent 6144 + rope 1536), still
  ~3.2× under MHA's 24576, now carrying relative position faithfully.

### Notes
- The decoupled reference materializes K/V from the latent each step (like 1.2.1);
  the absorption compute optimization remains future work.
- M12 is complete (MLA core + latent cache + coupled + decoupled RoPE). Next on
  the arc is **M13 — Mixture of Experts** (`--experts`, checkpoint v5).

## [1.2.2] - 2026-06-12

**Coupled RoPE (M12 increment 4) — the positional-encoding switch opens.**
`--pos-kind {learned, rope}` adds rotary positional embeddings (Su et al. 2021,
RoFormer, arXiv:2104.09864) on dense MHA/GQA: a position-dependent rotation of Q
and K so the score `(R_m q)·(R_n k)` depends only on the relative offset `m-n`.
Parameter-free, opt-in, additive — a no-flag run is byte-identical, no
checkpoint-format change (the reserved v4 `pos_kind` field is value-filled; ADR
0007). The faithful decoupled-RoPE form for MLA is the next rung (1.2.3).

### Added
- **`--pos-kind {learned, rope}`.** `learned` (default) keeps the learned
  absolute embeddings; `rope` rotates Q/K inside attention instead (the two are
  mutually exclusive — under RoPE the learned posemb is off the path and receives
  exactly zero gradient, pinned in `test_model_rope`). Coupled RoPE is MHA/GQA
  only with an EVEN head dim; MLA + RoPE (decoupled) is reserved for 1.2.3.
- **RoPE rotation** (`rope_apply_fwd`/`rope_apply_bwd` in `attn.cyr`): the
  original interleaved convention (pairs `(2k, 2k+1)` rotate by `m·θ_k`,
  `θ_k = 10000^(-2k/hd)`). The backward is the transpose rotation — the only new
  gradient (the rotation is parameter-free), grad-checked bit-exact in isolation
  (`test_rope_op`).
- **Portable trig.** `f64_sin`/`f64_cos` are x86-only builtins (no aarch64
  polyfill), so RoPE computes `cos θ_k`/`sin θ_k` (with `θ_k ∈ (0,1]`) by a
  Maclaurin series — no range reduction — then raises `(cos θ + i sin θ)` to the
  position power by binary exponentiation (pure `f64` + `f64_pow`/`f64_sqrt`,
  both arch-polyfilled). Computed directly from the absolute position, so the
  batch and cached single-row paths stay bit-identical
  (`docs/architecture/005-rope-portable-trig.md`).
- **Grad checks + bit-identity** — **376 → 470** checks green on x86_64 AND
  aarch64/qemu: the isolated rotation backward (bit-exact) + the relative-
  position invariance pin (`test_rope_op`); attention-with-RoPE at `hd ∈ {6,8,10}`
  × MHA/GQA/MQA, including the now-REAL K-bias gradient (a rotated bias is no
  longer shift-invariant — `test_attention_rope`); the full-model wiring check
  (`test_model_rope`); the cached-vs-uncached **bit-identity gate** across
  context-shifts (`test_kv_rope`); and the v4 `pos_kind=1` checkpoint round-trip +
  hostile-descriptor rejections (odd head dim, `mla+rope`, reserved `pos_kind=2`).

### Changed
- The checkpoint loader accepts `pos_kind = 1` (RoPE) on a dense, even-head-dim
  image; `pos_kind = 2` (rope-decoupled) stays reserved (`-41`), `rope_dim ≠ 0`
  stays reserved (`-43`). RoPE is parameter-free, so `np` and the parameter
  layout are unchanged — a v4 RoPE image differs from an mha image by one
  descriptor field only.

### Notes
- RoPE cached decode is ~10% slower per token and the training step ~2% slower
  at the default config (the per-pair rotation: a Maclaurin cos/sin + a
  binary-exponentiation to the position); benched in `docs/benchmarks.md`.
- Decoupled RoPE (`--pos-kind rope-decoupled`) for MLA — the faithful
  cache-efficient DeepSeek form, the last M12 rung — lands in 1.2.3.

## [1.2.1] - 2026-06-12

**MLA latent KV-cache decode (M12.2) — the deferred M12 gate.** 1.2.0 trained
and sampled MLA via the uncached reference forward; this adds the inference
compression win: a cached single-row decode path that stores ONE low-rank
latent `c` (`d_c` per token per layer) instead of full per-head K/V, and
up-projects to K/V on read. Additive and bit-identical — no checkpoint-format
change, the no-flag run untouched (ADR 0007).

### Added
- **Cached MLA decode** (`attn_mla_fwd_row`). The persistent cache holds the
  `d_c`-wide latent (the per-layer `LA_c` buffer); each step appends the new
  latent and re-up-projects the cached block `0..pos` to full K/V into transient
  scratch (the attention arena), then runs the shared single-row core. The K/V
  scratch is decode working set, re-derived from the latents — not persisted —
  so the stored cache stays `d_c`-wide. `--attn-kind mla` now generates through
  the KV cache like MHA/GQA.
- **Shared single-row core.** `attn_core_fwd_row` extracted from `attn_fwd_row`;
  MHA/GQA and MLA run the **identical** cached per-head softmax/PV kernel (one
  source of truth, `docs/architecture/003`), mirroring the batch-path extraction
  in 1.2.0. MHA/GQA cached decode stays bit-identical.
- **Bit-identity gate** (`test_kv_mla`). Cached-vs-uncached MLA verified two
  ways — prefill logits at every prefix `1..T`, and decode ids + final logits
  across context-shifts (greedy AND temperature) — at `hd ∈ {6, 8, 10}`,
  `d_c = C/2` / `d_c` not dividing `C`, odd `T`, and a degenerate 2-token
  window. **351 → 376** checks green on x86_64 AND aarch64/qemu.
- **KV-cache-bytes table** (bench): MLA latent vs the MHA/MQA full-K/V baselines
  at the default config. `d_c = 16` gives **6144 bytes — a 4× reduction** vs
  MHA's 24576, matching MQA's footprint **at full head expressiveness** (no
  head-sharing). Cached decode also benches ~4.6× the uncached MLA reference.

### Changed
- `kv_cache_bytes()` reports the latent footprint (`NL·T·d_c·8`) for MLA, the
  full-K/V footprint otherwise.

### Notes
- The reference re-up-projects the cached latents each step, so per-step compute
  is not yet at MHA-cached parity — the **absorption** optimization (fold `W_UK`
  into `W_Q` to attend latents directly) is the compute win and is future work;
  it changes accumulation order, so it would ride its own bit-identity story.
- Coupled/decoupled RoPE (`--pos-kind`, ADR 0007 increments 4–5) remain reserved
  in the v4 descriptor and land in a later M12 increment.

## [1.2.0] - 2026-06-12

**Multi-Head Latent Attention (M12) — the first new architecture on the 1.x arc.**
`--attn-kind mla` adds DeepSeek-V2-style MLA (arXiv:2405.04434): K and V are
factored through a low-rank latent (down-project `C → d_c`, up-project `d_c → C`)
instead of projected from `x` directly. Opt-in and additive — a no-flag run is a
byte-identical MHA transformer, and the frozen 1.0 surface is intact (ADR 0007).

### Added
- **`--attn-kind {mha, mla}` + `--latent-dim N`.** MLA uses full heads
  (`nkv = nh`; the compression is the latent, not head-sharing); `d_c` defaults to
  `d_model/2` (~4× the cached-KV footprint reduction it will enable). The latent
  down/up projections are plain linear layers, so the backward is matmul-backward
  with **no novel hand-derived math**.
- **Shared attention core.** `attn_core_fwd`/`attn_core_bwd` extracted from
  `attn_fwd`/`attn_bwd`; MHA/GQA and MLA run the **identical** softmax/PV kernel
  (one source of truth, `docs/architecture/003`). MHA/GQA stays bit-identical
  (grad-checks unchanged).
- **Grad checks.** Per-op MLA backward (`test_attention_mla`, tight 1e-4) +
  full-model MLA (`test_model_mla`) + the MLA parameter-layout pin
  (`test_param_layout_mla`, the FD-blind-aliasing guard) + alloc-accounting and
  config-cap pins. The latent down/up/output gradients land ~1e-8.
- **Checkpoint v4 fills the descriptor.** The reserved `attn_kind`/`latent_dim`
  fields (added as groundwork ahead of the math) now carry MLA; round-trips
  bit-for-bit (`test_ckpt_mla_roundtrip`), rebuilds with full heads, and the
  `-40`/`-42` gates enforce descriptor consistency (`d_c ∈ [1, C]`, full heads).
  **v1/v2/v3 still load.** Hostile-input fuzz extended to the v4 descriptor.

### Changed
- Checkpoint header is **v4**: saves record the architecture descriptor
  (`attn_kind`, `pos_kind`, `latent_dim`, `rope_dim`). A default-descriptor v4 is
  a byte-identical resume of a v3. New reject codes `-40..-43`.
- `248 → 351` grad-check/property tests green on x86_64; fuzz + lint green.

### Notes / deferred
- **MLA generation uses the uncached reference forward** (`model_eval_window`);
  the **latent KV-cache decode path** — the inference compression win, its
  bit-identity gate, and the KV-bytes table — is the **M12.2** follow-on. MLA
  *trains*, checkpoints, and samples here; the cache is additive on top.
- `--pos-kind` (coupled/decoupled RoPE) remains reserved in v4 (ADR 0007); the
  flag and math land in a later M12 increment.

### Docs
- **ADR 0007** (MLA + positional-encoding switch) and the **1.x architecture-arc
  roadmap** (M12 → M17, E7–E9 incl. MoE's 8→256 sweep and late-chain RL).
- DeepSeek-V2 (2405.04434) added to `docs/sources.md`.

## [1.1.0] - 2026-06-12

**The extraction — attn11 becomes the reference consumer.** The reusable numeric
core is lifted out of attn11 into two sovereign sibling libraries, which attn11
now consumes and dogfoods. No user-facing change: byte-identical training and
sampling, same CLI, same checkpoint format, all **248** grad-check/property
tests green. The frozen 1.0 surface is intact — this release is internal/
additive, not breaking.

### Changed
- **Tensor storage / BLAS-1 / dense matmul (+ its gradient) → [rosnet](https://github.com/MacCracken/rosnet) 0.1.0.**
  `t_alloc`/`t_zero`/`t_fill`/`t_copy`, `tget`/`tset`/`ff`,
  `t_axpy`/`t_add_into`/`t_scale`/`t_sum`, `f64_is_finite`, `t_randn`, and
  `linear_fwd`/`linear_bwd` now resolve from `[deps.rosnet]`. Matmul and its
  backward are pure linear algebra (`dx = dy·Wᵀ`, `dW = xᵀ·dy`), reusable beyond
  ML — so they belong in the tensor lib, not the model.
- **Deterministic statistical PRNG → [tyche](https://github.com/MacCracken/tyche) 0.1.0.**
  `rng_seed`/`rng_u64`/`rng_uniform`/`rng_normal` and the `_rng_state` stream now
  resolve from `[deps.tyche]`. attn11 still reads/writes `_rng_state` directly for
  crash-atomic checkpoint save/restore and bit-for-bit resume.
- `src/tensor.cyr` is reduced to attn11-local float printing (`f_print`); the
  model-specific differentiable layers (LayerNorm / GELU / dropout / softmax
  cross-entropy) stay in `src/ops.cyr` — only the general matmul moved out.
- Building from source now resolves the two sibling libs via `cyrius deps`
  (fetched + pinned in `cyrius.lock`).

### Unchanged
- **Still no BLAS / libc / autodiff.** rosnet and tyche are pure-Cyrius `f64`
  (IEEE-754 bit patterns in `i64`), sovereign-ecosystem libraries — not foreign
  numeric dependencies. The "assembly-up, everything-is-i64" property holds.
- User-facing surface, v3 checkpoint format, and runtime behavior are
  byte-identical to 1.0.0. attn11's own finite-difference grad-checks now double
  as rosnet's validation (linear / attention / full-model gradients); resume
  determinism + checkpoint roundtrip validate tyche's RNG state.
- Toolchain pinned at cyrius 6.1.37.

## [1.0.0] - 2026-06-11

**The clean cut — first non-prerelease.** attn11 is a complete, from-scratch,
dependency-free GPT-style transformer in Cyrius: forward pass, hand-derived
backprop (every op finite-difference grad-checked), Adam, and the full training
loop on raw `f64` arrays — no BLAS, no libc, no autodiff. The user-facing
surface is frozen ([`docs/STABILITY.md`](docs/STABILITY.md)); past 1.0 it is
additive-only. This tag adds **no features** over 0.9.0 — it is the final audit
plus release-hygiene fixes.

### What attn11 is at 1.0
- Byte-level (default) + opt-in BPE tokenizer; token + learned positional
  embeddings; `n_layers` stacked pre-norm blocks
  (LayerNorm → causal MHA/GQA → residual → LayerNorm → GELU MLP → residual);
  weight-tied LM head; softmax cross-entropy.
- **Hand-written backprop through every op** — 248 grad-check/property tests,
  green on x86_64 **and** aarch64 (qemu). Adam + global-norm clipping +
  warmup→cosine LR; NaN/inf training guard.
- 4-wide SIMD matmul / attention / LM head; **KV-cached generation**
  (bit-identical to the uncached reference) + GQA/MQA; the `--preset` scale
  config.
- Validated **v3 checkpoints** (v1/v2 load forever), crash-atomic save,
  deterministic bit-for-bit resume; `O_NOFOLLOW`/size-capped corpus + checkpoint
  loaders (structurally immune to the model-file-deserialization-RCE genre).
- Runs on Linux x86_64, **aarch64** (cross + qemu), and the **AGNOS kernel**
  (ring-3). Toolchain pinned at cyrius 6.1.37.

### Audit
- Final v1.0 audit — 5 adversarial dimensions (hostile-input, math correctness,
  memory safety, frozen surface, release integrity) — returned **go on all
  five, zero blockers** ([`docs/audit/2026-06-11-v1.0-final-audit.md`](docs/audit/2026-06-11-v1.0-final-audit.md)).
  Six prior audits (M2/M3/M5/M6/M7/M8 + the M10 freeze sweep) precede it.

### Fixed (release hygiene)
- `--save` failure now **exits non-zero** (previously printed an error but
  returned 0 — a script couldn't detect a failed checkpoint write).
- `scripts/version-bump.sh` now rewrites `src/main.cyr` `CFG_VERSION` (the
  `--version` flag) so a bump can't leave it stale — CI hard-gates the match.
- SECURITY.md threat model: present-tense the `--corpus`/`--stdin` wording
  (corpus loading shipped in 0.3.0, not "a future release").

## [0.9.0] - 2026-06-11

**Freeze, docs & cleanup (roadmap M10).** The run-up to the v1.0.0 clean cut:
the user-facing surface is now declared **frozen** (additive-only past v1.0),
the CLI is hardened, the docs audited, and the vidya example pipeline landed.
A no-flag run, the checkpoint format, and training behavior are unchanged.

### Added
- **`docs/STABILITY.md`** — the frozen-surface contract: the 12 CLI flags
  (additive-only), the compile-time `CFG_*` knobs and their frozen default
  values, checkpoint format v3 (v1/v2 load forever), the magnitude caps, and
  an explicit "not part of the contract" list.
- **`--help`/`-h` and `--version`** flags; the parser now **rejects unknown
  arguments** and **errors on a value-flag given without a value** (both exit
  non-zero with usage) instead of silently ignoring them — robustness expected
  of a frozen CLI. (`--version` is gated against `VERSION` in CI.)
- **The vidya example pipeline** (`docs/examples/vidya-pipeline.md`): preset +
  the 488 KB vidya corpus → train (loss 2.12 → **1.089** at 4000 steps,
  bits/byte **1.760**) → checkpoint (~5 MB, reloads bit-for-bit) → sample,
  with a BPE variant. The "curated small corpus" workflow against a tagged
  build (X001/X003).

### Changed
- **Toolchain pin `6.1.34` → `6.1.37`** (`cyrius update` resynced the `lib/`
  snapshot; pin and snapshot move together). 248 checks green on both arches +
  the agnos build; no drift warning.
- Docs audit (5-dimension multi-agent sweep): ADR 0005 generation figure
  corrected to the bench of record (6.2×); architecture note 001 now lists the
  M9-vectorized LM head among the SIMD paths; `sources.md` gains the missing
  dropout citation (Srivastava et al. 2014); `benchmarks.md` records the M9
  perf-lever outcomes (X004) instead of listing rejected levers as open work;
  ADR 0006↔0002 amendment link made bidirectional; getting-started/README gain
  the magnitude caps + a STABILITY pointer.

### Removed
- Dead code: `secure_write_file` (superseded by the crash-atomic writer),
  `f_println_lbl`, and the unused `CFG_NKV` accessor.

### Notes
- Cross-repo loose end (not in this tree): attn11 still needs a row in
  `agnos/scripts/stage-tools.sh` — `stage_one attn11 src/main.cyr attn11` —
  to stage `/bin/attn11` on the AGNOS rootfs. That is the agnos maintainer's
  edit.

## [0.8.1] - 2026-06-11

**Performance — SIMD tied LM head (roadmap M9, lever 1).** The first of the
one-lever-per-release perf cuts. `head_fwd_row` (the weight-tied output
projection) was a scalar dot product; the matmul has been 4-wide SIMD since
0.4.0. Vectorized it with the same `f64v_fmadd` accumulator + scalar tail.

### Changed
- **`head_fwd_row` is now 4-wide SIMD**: `head_fwd` (V=768, C=64, T=64)
  **~9.7 ms → ~3.59 ms (2.7×)**. The head is `O(V·C)` per row and runs in every
  training forward and every generated token, so the win scales with the
  vocabulary — negligible at the V=25 default (default-config training is
  unchanged within noise), ~17% of the forward at a BPE-scale V=768. The kernel
  is shared by the training and cached-generation paths, so the cached-vs-
  uncached bit-identity gate is unaffected. See
  [`docs/benchmarks.md`](docs/benchmarks.md) + the CSV.

### Added
- `head SIMD == scalar dot (C=6 tail)` test (248 checks): every other config
  uses `C ∈ {8,16}`, so the new `C % 4 ≠ 0` scalar tail was otherwise
  unexercised. Compares the vectorized head to an independent scalar dot at
  C=6; **mutation-verified** (a dropped tail fails it). Green on x86_64 and
  aarch64; grad checks + KV bit-identity + resume-determinism unchanged.

## [0.8.0] - 2026-06-11

**Security sweep (roadmap M8).** A research-driven hardening release: six
vulnerability classes web-researched against recent CVEs, then adversarially
mapped onto attn11's surfaces (survey→map workflow, 12 agents); per-class
dispositions — negative results included — in
[`docs/audit/2026-06-11-m8-security-sweep-audit.md`](docs/audit/2026-06-11-m8-security-sweep-audit.md).
The headline result is a **negative** one: the checkpoint is a flat
native-endian i64 array with no opcode interpreter, callable revival, or
embedded path, so it is **structurally immune** to the pickle/Keras/numpy
model-file deserialization-RCE genre. Two real bugs and a batch of hardening
fell out of the map + the new file-path coverage.

### Security
- **Fixed a crash on every AGNOS `--load`**: `ckpt_load_file` called
  `_file_size(fd)` but the function is `_file_size(fd, path)`; on AGNOS the
  path-stat branch ran `strlen()` on the garbage register left by the dropped
  arg → OOB read / SIGSEGV before any content was examined (masked on Linux's
  `fstat` branch; the arity mismatch compiled silently). Now passes `path`.
- **`_atoi` saturates at ~1e9**: a garbage-huge `--steps`/`--layers`/… can no
  longer wrap mod 2⁶⁴ to a plausible small or negative value (defense-in-depth
  atop `model_config_ok`'s caps).
- **Merge-table scratch pinned to its buffer**: the `lens[6144]` validation
  array sat at the exact `BPE_VMAX` boundary; an explicit `(Vb+j) ≥ 768 → -37`
  bound stops a future cap bump from silently overflowing the stack buffer.
- **CI supply-chain hardening**: every GitHub Action **SHA-pinned**
  (`actions/checkout`, `softprops/action-gh-release`) against the floating-tag
  retag-compromise vector; the `GITHUB_REF_NAME` **awk-injection** in
  `release.yml` closed (tag passed as `awk -v` data); `contents: write`
  **scoped** to the release job only (CI gate runs read-only). Deferred items
  (installer `curl|sh` pinning, release-artifact signing/provenance, a `lib/`
  closure lockfile) are documented with rationale in the audit.

### Fixed
- **Checkpoint *save* was broken on the entire aarch64 CI lane.** The new
  file-path round-trip test (below) exposed that `secure_write_atomic`'s
  durability barrier used `fsync`, which **qemu-user aarch64 mis-emulates**
  (returns `EFAULT`; it works on real aarch64). Every `ckpt_save_file`
  returned `-2` and wrote nothing under qemu. Switched the barrier to
  **`fdatasync`** (75 x86_64 / 83 aarch64) — sufficient for the
  temp-write-then-rename crash-atomic guarantee (flushes data + size, skips
  only mtime/atime) and emulated correctly. Real aarch64 binary now saves and
  loads under qemu.

### Added
- **`test_ckpt_file_roundtrip`** (5 checks, 247 total): the file-path loader
  (`ckpt_save_file`/`ckpt_load_file`) was untested — only the in-memory
  `ckpt_load_buf` was. Drives a save→load→bit-compare round-trip; this is what
  surfaced the two `Fixed`/`Security` findings above.
- **`agnos-smoke.sh` now `--load`s on AGNOS**: the run gate saved a checkpoint
  and byte-compared it to Linux but never *loaded* it — exactly the surface the
  AGNOS crash lived on. It now loads and asserts the "resumed from checkpoint"
  marker.
- **Two fuzz modes** (`tests/attn11.fcyr`): a boundary-combination checkpoint
  mutation (every size field at/over its cap at once) and a max-vocab triple
  mode (`V=768, Vb=256, K=512` — the `BPE_VMAX`/`lens` boundary).

### Changed
- `_fsync` → `_fdatasync` (`src/fileio.cyr`); `CKPT_MAX_MODEL_BYTES` already
  lives in `model.cyr` (see `docs/architecture/004`). Training, generation,
  checkpoint format, and CLI surface are unchanged — a 0.7.1 binary and an
  0.8.0 binary produce bit-identical checkpoints and output.

## [0.7.1] - 2026-06-11

**Scale preset + BPE (roadmap M7 — frontier E3 graduated).** A `--preset` for
ctx 64 / d_model 64 (whole statements instead of 16-char fragments — the
quality lever the X001 vidya run exposed), an opt-in simple BPE tokenizer
(`--bpe K`; byte-level stays the default — ADR 0006), checkpoint format v3
(records the tokenizer; v1/v2 still load), and `--eval` (bits-per-byte, the
tokenizer-comparable metric). Byte-vs-BPE at iso-compute measured on the
vidya corpus (X003 in the experiments ledger). A run without the new flags is
behaviorally identical to 0.7.0.

### Added
- **`--preset`**: ctx 64 / d_model 64 / 8 heads / 4 layers (205 760 params at
  the embedded corpus). At T=64 the context-shift re-prime amortizes over 32
  tokens, so KV-cached generation is **23× faster** than uncached (vs 6.1×
  at the default config) — 64 → 1 486 tok/s greedy.
- **`--heads N` / `--kv-heads N` / `--layers N`**: config overrides for fresh
  models (last-wins with `--preset`; ignored under `--load`); invalid
  combinations abort cleanly in `model_init`.
- **Simple BPE tokenizer (`--bpe K`, K ∈ [1, 512])**: learns K most-frequent
  adjacent-pair merges over the byte-level base vocab (Sennrich et al. 2016;
  byte-level layering per GPT-2). Pure i64 — bit-reproducible across arches
  (pinned by an exact-merge-sequence test on both x86_64 and aarch64/qemu).
  Deterministic tie-break frozen: row-major ascending argmax, greedy
  left-to-right non-overlapping replace, overlap-inclusive counting
  (ADR 0006). Decode via a precomputed flat span table — no recursion.
  `bpe_learn` benched: ~110 ms for 256 KB at K=128 (one-shot, pre-training).
- **Checkpoint format v3**: 16-field header adds `tok_kind`/`base_vocab`/
  `n_merges` + the merge table after the base vocab; saves always write v3;
  **v1 and v2 checkpoints still load** (as byte-level; pure header shifts of
  the same body). The loader's vocab cap rises to 768 for v3 (`= 256 base +
  512 merges`); v1/v2 keep the 256 cap verbatim.
- **`--eval`**: one deterministic, RNG-neutral pass over the corpus at stride
  T; prints CE/token and **bits-per-byte** (BPE targets weighted by their
  byte expansion) so byte and BPE runs are directly comparable. Runs after
  `--save`, so checkpoints are identical with or without it.
- **X003** (experiments ledger): byte vs BPE at iso-compute (analytic MACs,
  `12C² + 2TC + CV` per token) on the vidya corpus at the preset config.
- 81 new checks (161 → 242): BPE known-merge/round-trip/determinism pins,
  v3 round-trip + the full rejection matrix (-32…-39 incl. the forgery
  cascade), BPE resume determinism (through the corpus rebuild), BPE
  generation bit-identity, eval determinism/RNG-neutrality, the preset-shape
  KV bit-identity gate, V=300 generation bit-identity + alloc-accounting
  pins, and the **config-magnitude-cap pin** (`model_config_ok` rejects
  out-of-range V/C/T/NL — the `--layers` heap-OOB regression below). Fuzz:
  +500 BPE-image rounds (merge-slot clobber, (V,Vb,K) triple inconsistency,
  expansion-bomb rewrite) + a BPE round-trip property over 100 random
  corpora.

### Security
- **Hostile merge tables cannot loop or bomb the decoder**: the v3 loader
  validates the merge table as a well-founded DAG (every reference strictly
  below its minting id — rejects self/forward/negative refs and all cycles,
  `-37`) with a length recurrence capping every token's expansion at 64
  bytes (rejects exponential chains, `-38`) — on fixed stack scratch,
  BEFORE any allocation. New codes: `-32` tok_kind, `-33` base vocab, `-34`
  merge count, `-35` V ≠ Vb+K, `-36` byte-kind with merges, `-39` BPE
  resume without retained corpus bytes (defensive).
- **Fixed a `--layers` heap-OOB (M7 adversarial review, confirmed 3/3).** The
  new `--heads`/`--kv-heads`/`--layers` flags made the fresh-model config
  CLI-controllable, but `model_config_ok` bounded `NL` only by `≥ 1` and the
  fresh path skipped the checkpoint loader's pre-allocation cap. A crafted
  `--layers` value overflowed `NL · _blk()` in `model_init`, wrapping the
  allocation size to a small positive that `t_alloc` accepted — then
  weight-init wrote past the undersized buffer (SIGSEGV / heap corruption,
  reachable on the default corpus with no `--load`). `model_config_ok` now
  caps V/C/T/NL to the same magnitudes the loader enforces (`-4/-5/-7/-8`),
  and `model_init` runs the `model_alloc_bytes` pre-flight against the 128 MB
  cap before any allocation — the two config gates (file and CLI) now share
  one invariant. Pinned by `test_config_caps`.
- Fixed a latent OOB read the BPE work exposed: `ckpt_serialize`'s vocab
  loop ran to `g_V` over the 256-entry `g_vocab` table — correct while
  V ≤ 256 always held, an OOB read once BPE pushes V past it. The loop now
  runs to the base-vocab count.
- `_atoi(0)` null guard: a value flag given as the last CLI arg (e.g.
  `--steps` with no value) read through `argv()`'s out-of-range null instead
  of crashing.

### Changed
- Toolchain pin `6.1.33` → `6.1.34` (with the matching `lib/` snapshot —
  the pin and snapshot move together).
- Banner now prints the active tokenizer (`tokenizer=byte` /
  `tokenizer=bpe(merges=K)`) and labels the corpus length in **tokens**
  (post-merge ids), not chars.
- `generate()`'s prompt path branches: byte mode keeps the 0.7.0 loop
  verbatim; BPE prompts encode through the learned merges (last ≤ 8 192
  bytes), then take the last ≤ T ids.

## [0.7.0] - 2026-06-11

**Inference efficiency (roadmap M6 — frontier E1 + E2 graduated).** KV-cached
generation makes sampling **6.2× faster** (951 → 5 868 tok/s at the default
config), and grouped-query attention (GQA/MQA) makes the KV cache's size a
config knob (up to 4× smaller at `nkv=1`). Training at the default config is
unchanged (same 39 488 params, same init draws, same loss curve).

### Added
- **KV-cached generation (E1)**: per-layer K/V caches + a single-row cached
  forward (`attn_fwd_row`, `model_fwd_row`) — generation processes one row per
  token instead of recomputing the whole window. **Bit-identity gate**: the
  cached path's logits match the uncached reference (`model_eval_window`)
  bit-for-bit at every prefix length, across context-shifts, greedy and
  temperature, MHA and MQA (`test_kv_generation`). Bench: 1 050 579 →
  170 392 ns/token greedy (x86_64, default config, pin 6.1.33).
- **Grouped-query / multi-query attention (E2)**: `n_kv_heads` config
  (`nkv ≤ nh`, must divide it; default `nkv = nh` = classic MHA). K/V
  projections shrink to `C × Ckv` (`Ckv = nkv·C/nh`); each group of `nh/nkv`
  query heads shares one K/V head. Backward derives grouped `dK`/`dV`
  accumulation; **grad-checked at `nkv ∈ {1, 2, nh}`** (attention level) and
  `nkv < nh` (full model), plus MQA resume-determinism. KV bytes are
  accounted in the bench: 24 576 (`nkv=4`) → 6 144 (`nkv=1`) at the default
  config.
- **Checkpoint format v2**: 13-field header adds `nkv` (field 12); new
  validations — `nkv ≥ 1`, `nkv ≤ nh`, `nh % nkv == 0` (reject `-16`) and
  `step ≥ 0` (reject `-17`). **v1 checkpoints (≤ 0.6.0) still load**, as
  `nkv = nh` (with `nkv = nh` the v2 parameter layout is identical to v1's);
  saves always write v2. Covered by `test_ckpt_v1_compat`,
  `test_ckpt_gqa_roundtrip`, and the extended fuzz header mutations.
- Generation benchmarks (`gen uncached` / `gen kv-cached` / tokens/sec /
  KV bytes per `nkv` / MQA training + generation timings) in
  `tests/attn11.bcyr`.
- 97 new checks (64 → 161): GQA/MQA grad checks incl. `dWk`/`dWv`/`dbv`, the
  KV bit-identity suite (hd ∈ {4,6,8,10} — SIMD tails live — × nkv ∈
  {1,2,nh} × odd-T shifts), checkpoint v1-compat/GQA round-trip/rejection
  tests, the parameter-layout tiling pin, and the alloc-accounting pin.

### Security (M6 adversarial review — see `docs/audit/2026-06-11-kv-gqa-audit.md`)
- **Pre-allocation bound on checkpoint loads**: a shape-valid header whose
  model would blow the allocator (e.g. the `nh·T·T` attention-arena term,
  independent of `np`) is rejected (`-18`) via `model_alloc_bytes()` — an
  exact, test-pinned mirror of `model_init`'s allocations — BEFORE anything
  is allocated. Caps tightened to the allocator's reality: `CKPT_MAX_NP`
  64M → 4M params, `CKPT_MAX_BYTES` 2 GB → 128 MB, new
  `CKPT_MAX_MODEL_BYTES` 128 MB. Previously such a checkpoint SIGSEGV'd in
  `t_alloc`'s zero-fill (alloc() returns 0 past its cap).
- `model_init` now enforces the config invariants itself (`nh | C`,
  `nkv | nh`, `nkv ≤ nh`) — an invalid in-process config aborts cleanly
  instead of silently corrupting arena/KV memory.
- Checkpoint `rng_state = 0` (the xorshift64 fixed point — bricks the PRNG
  stream) is rejected (`-19`).
- `t_alloc` aborts cleanly on allocation failure (was: zero-fill from
  address 0); `ckpt_load_file`/`ckpt_save_file`/corpus loaders null-check
  their buffers (`-31`/`-21`/`-4`).

### Changed
- **Toolchain pin `6.1.31` → `6.1.33`** (`lib/` re-synced). The 0.7.0 AGNOS
  run gate caught the drift: cycc 6.1.32 fixed the argv-capture issue attn11
  filed (init rsp parked in r15 at the entry landing; the
  `_agnos_init_rsp` global and `_agnos_capture_rsp` are GONE), so a 6.1.33
  compiler against the stale 6.1.31 `lib/args_agnos.cyr` gave `argc()==0`
  under the booted kernel — CLI flags silently ignored, Linux unaffected.
  At pin ≥ 6.1.32 the `docs/architecture/002` statement-call epilogue
  workaround is no longer load-bearing (entries keep it; it is harmless).
- **Generation semantics**: the sampler no longer left-pads short prompts with
  id 0 — the prompt's last `min(plen, T)` bytes occupy positions `0..n-1` and
  the context grows incrementally. When the window fills, the oldest `T/2`
  tokens are dropped and the kept context re-primed at its new positions
  (context-shift; required because learned absolute positional embeddings pin
  each cached row to its position — ADR 0005). Sample output for a given
  checkpoint therefore differs from 0.6.0's sliding-window sampler.
- `model_init` gained an `nkv` parameter (after `nh`); `attn_fwd`/`attn_bwd`/
  `attn_arena_size` take `nkv`. Banner prints `kv_heads=`.

### Fixed
- `docs/examples/minimal_train.cyr` still used the pre-M5 `var r = main();`
  entry epilogue (banned by `docs/architecture/002`) and the pre-0.7.0
  `model_init` signature — both updated; the example builds and runs again.

### Discovered
- **The K-projection bias has exactly zero gradient** — a constant bias added
  to every K row shifts each attention score row by `q_i·bk`, constant over
  the softmax dimension, and softmax is shift-invariant; GPT-2's K bias is a
  no-op parameter. Found when the new `dbk` grad check compared two
  rounding-noise vectors. The suite now FD-checks `dbv` instead and pins
  `|dbk| < 1e-10` (the backward must *respect* the invariance).

## [0.6.0] - 2026-06-11

**AGNOS kernel port (roadmap M5).** attn11 now runs as a ring-3 application
under the AGNOS kernel: it **trains, checkpoints, and samples under the booted
kernel**, and the saved checkpoint is **bit-for-bit identical** to the Linux
run (948,008 bytes, fixed seed, CPU implementation held constant). One source
tree compiles for Linux x86_64, Linux aarch64, and AGNOS. No model behavior
change on Linux (52 checks, fuzz, and benchmarks unchanged).

### Added
- **AGNOS cross-build** (`cyrius build --agnos src/main.cyr build/attn11_agnos`)
  compiles clean — a static x86_64 ELF64, the shape agnos exec-from-disk
  (`elf_load_from_file`) requires. New build-only `agnos` CI lane (binary +
  grad-check suite + static-ELF verify).
- `scripts/agnos-smoke.sh` — the M5 run gate as a one-command harness, **PASS**
  on agnos 1.44.15 + agnsh 1.6.x: boots the real kernel in QEMU (gnoboot +
  ext2 rootfs with `/bin/agnsh` + `/bin/attn11`), drives
  `run /bin/attn11 --steps N --save /ck.ckpt` over the emulated keyboard,
  extracts the checkpoint from the ext2 image with `debugfs` (post-boot
  `e2fsck` clean) and `cmp`s it against the Linux reference. The reference
  runs under `qemu-x86_64` when the guest is TCG — x87 transcendentals are
  implementation-defined, so silicon-vs-TCG differs by ULPs; holding the CPU
  constant isolates the software stack, mirroring the aarch64 method. A
  1000-step run under AGNOS also matches native serial output (loss/lr/
  grad-norm) to every displayed digit.
- `docs/guides/agnos.md` — how the AGNOS build works, what the target lacks
  (no `fstat`/`fsync`, explicit-length paths, `AO_*` flags), how attn11
  bridges each gap, and how to run the gate.
- `docs/audit/2026-06-10-agnos-audit.md` — the M5 delta audit (adversarial
  review + run-gate findings, both fixed/worked-around; the two documented
  AGNOS security deltas).
- `docs/architecture/002-agnos-entry-epilogue.md` + the upstream issue filing
  (see Fixed below).

### Fixed
- **agnos argv: entry epilogues converted to the statement-call shape**
  (`var r = 0; r = main();` — all five entry files). With the scaffold's
  `var r = main();` initializer shape, cycc emits the `main()` call inside the
  gvar-init block, *before* the v6.1.14 `_agnos_capture_rsp` emission — so on
  agnos `argc()` returned 0 inside `main` and every CLI flag was silently
  ignored (Linux unaffected). Diagnosed by disassembly + a minimal argv probe
  under the booted kernel; upstream cycc gap filed in
  `docs/development/issues/2026-06-10-cyrius-agnos-capture-after-gvar-init-call.md`,
  rule recorded in `docs/architecture/002-agnos-entry-epilogue.md`.

### Changed
- **Toolchain pin `6.1.6` → `6.1.31`** — flagged by the M5 adversarial review:
  6.1.6 predates two HIGH-sev agnos codegen fixes (6.1.13: indirect calls
  returned 0 on the agnos target; 6.1.14: `argc()`/`argv()` returned 0/null
  because the init-stack capture ran after top-level code moved rsp — exactly
  attn11's `var r = main()` shape), so a 6.1.6-built agnos binary silently
  ignores every CLI flag. `lib/` re-synced to the 6.1.31 snapshot. Stdlib deps
  follow the 6.1.31 reshuffle: `ganita` added (`f64_tanh`/`f64_pow` moved
  there from `math.cyr`), unused `matrix` dropped (its `mat_*` now duplicate
  ganita's, and attn11 has its own SIMD matmul).
- **De-Linuxed every raw syscall site** so one source tree compiles for Linux
  x86_64, Linux aarch64, and AGNOS:
  - `tensor.cyr` `_putc`: raw `syscall(1, 1, …)` → portable `sys_write`.
  - `main.cyr`/`test.cyr` + the test/bench/fuzz harness epilogues: raw
    `syscall(60, …)` exit / `syscall(1, 2, …)` stderr → `sys_exit`/`sys_write`.
  - `fileio.cyr`: `_file_size` now takes `(fd, path)` — Linux keeps `fstat(fd)`
    (st_size @ 48); AGNOS has no fstat, so it path-stats (ABI §4.1, size @ 16).
    New `_unlink`/`_rename` shims bridge the explicit-path-length AGNOS ABI
    (§3.2) vs the NUL-terminated Linux wrappers. `_fsync` falls back to the
    global `sys_sync()` on AGNOS (no per-fd fsync in the frozen ABI).

### Removed
- The unused `random` stdlib dep (kernel-CSPRNG `random_bytes`; attn11's PRNG
  is deliberately deterministic) — it was also the one undefined-symbol
  (`sys_getrandom`) hold-out in the AGNOS build.
- **`lib/` is no longer committed** (patra model): the old
  `lib/*.cyr`-with-whitelist gitignore shipped a tracked-but-incomplete lib
  that shadowed the pinned snapshot — the new-at-6.1.31 `ganita.cyr` was
  silently ignored and CI's `cyrius deps` failed on the clean checkout. The
  whole dir is generated now: `cyrius deps` materializes the closure from the
  pin (verified: the full CI matrix passes from a lib-less checkout);
  `cyrius lib sync` refreshes a local copy.

## [0.5.1] - 2026-06-08

First-party standards conformance (docs/process; no model behavior change).

### Added
- `CODE_OF_CONDUCT.md` (required root file) and a `Makefile` convenience wrapper.
- `docs/sources.md` — academic citation map for every algorithm (Transformer,
  LayerNorm, GELU, Adam, weight tying, GPT-2 init scaling, cosine LR, grad
  clipping, xorshift64, splitmix64, Marsaglia polar, finite-difference checks),
  plus inline citation comments on the declaring functions.
- `docs/audit/2026-06-08-audit.md` — consolidated security/correctness audit
  (the M2/M3/M4 adversarial-review findings, by severity, all fixed).
- ADRs `0001`–`0004` (hand-derived backprop, byte-level tokenizer, SIMD memory
  accumulators, native-endian checkpoint) + index.
- `scripts/bench-history.sh` — commit-stamped CSV + Markdown bench trail.
- `docs/examples/minimal_train.cyr` — runnable minimal-API example.

### Changed
- Toolchain pin `6.1.5` → `6.1.6`.
- `CLAUDE.md` restructured to the first-party template (genesis + shared-crates
  links, fixed the stale `applications/` standards path → `first-party/`,
  standard Rules block, Cyrius Conventions, CI/Release, P(-1)/work-loop process).
- Architecture note renumbered to `docs/architecture/001-tensors-and-floats.md`
  and indexed; `.gitignore` aligned to the standard (release artifacts).
- `bench-history.csv` schema is now a commit-stamped trail (date/commit/branch).

## [0.5.0] - 2026-06-08

Portability & robustness (roadmap M4).

### Added
- **aarch64 validation**: the model cross-builds (`cyrius build --aarch64`) and
  runs under `qemu-aarch64`; the grad-check suite passes on aarch64 (where
  `f64_exp`/`f64_ln` are polyfills and the FMA is a fused NEON `fmla`), and a
  250-step training run matches x86_64 to display precision. New CI lane
  cross-builds + qemu-runs the suite and a binary smoke.
- **NaN/inf guard**: `f64_is_finite` (bit-pattern check) + a training-loop guard
  that stops cleanly on a non-finite loss or grad-norm rather than poisoning the
  weights. Covered by `test_nan_guard`.
- **Soak test**: `test_soak` asserts `alloc_used()` is identical across many
  steps (no per-step allocation → no leak) and that training reaches its target
  step (loss stayed finite).
- **Crash-atomic checkpoint save**: `secure_write_atomic` writes to a `.tmp`
  sibling (`O_NOFOLLOW`), `fsync`s, then `rename`s over the target; a failed
  write/fsync aborts and cleans up, leaving the prior checkpoint intact.
- Arch-aware test tolerances: attention grad checks stay 1e-5 on x86 and relax
  to 1e-4 on aarch64 (exp-polyfill finite-difference noise); `test_simd_contract`
  asserts bit-exact on x86 / within-rounding on aarch64 (fused FMA). **52 checks.**

### Changed
- Toolchain pin `6.1.5`.

## [0.4.0] - 2026-06-08

Performance — SIMD matmul (roadmap M3). **~2.27× faster training** (1939 →
4396 tokens/sec on the default config), gradients and convergence unchanged.

### Added
- **4-wide SIMD vectorization** of the matmul hot paths (`linear_fwd`,
  `linear_bwd`, and the attention per-head score/AV/`dQ`/`dK`/`dV` loops) via
  the packed `f64v_fmadd` builtin with memory accumulators and a scalar tail for
  non-multiple-of-4 dims. `linear_fwd` alone is **3.88×**; a full fwd+bwd step
  **2.27×**.
- Real benchmark harness `tests/attn11.bcyr` (now_ns timings of linear /
  forward / backward / step / Adam + tokens/sec); results in
  [`docs/benchmarks.md`](docs/benchmarks.md) and tracked in
  [`bench-history.csv`](bench-history.csv).
- Grad checks now cover head dims 6/8/10 (the production `hd=8` two-chunk SIMD
  path) and `test_simd_contract` pins `f64v_fmadd` == scalar `mul+add` so a
  future toolchain emitting a fused single-rounding FMA is caught. **47 checks.**

### Changed
- Toolchain pin `6.1.5`.

### Notes
- The vectorization is numerically faithful: AXPY paths (forward `y`, `dW`,
  attention AV/`dQ`/`dK`/`dV`) are **bit-identical** to scalar on this toolchain
  (verified); the dot paths (`dx`, attention scores/`dP`) use a 4-lane tree
  reduction and so differ only at floating-point rounding (~1e-16, far within
  the grad-check tolerance). All 47 grad checks pass unchanged.

## [0.3.0] - 2026-06-08

Data & persistence (roadmap M2).

### Added
- **Corpus loading** from a file (`--corpus PATH`) or stdin (`--stdin`), with a
  byte-level tokenizer that adapts its vocab to whatever bytes occur. Opens with
  `O_NOFOLLOW` and caps size via `fstat` (4 MB) before reading. Falls back to
  the embedded corpus when no source is given. (`src/fileio.cyr`,
  `corpus_set`/`corpus_load_file`/`corpus_load_stdin` in `src/train.cyr`.)
- **Checkpoints** (`src/persist.cyr`): `--save PATH` writes magic + version +
  config + vocab + params + Adam moments + PRNG state + step; `--load PATH`
  validates and restores. Validation (magic, version, config ranges, recomputed
  param count, exact size) happens **before any allocation** — hostile inputs
  are rejected, not crashed.
- **Deterministic resume**: resumable training via a global step counter and a
  fixed schedule horizon, so `train(N)` == `train(K)` → checkpoint → `train(N)`
  **bit-for-bit**. Verified by `test_resume_determinism`.
- **CLI flags**: `--corpus`, `--stdin`, `--load`, `--save`, `--steps`,
  `--gen-only` (argv parsing via stdlib `args`).
- **Fuzz harness** (`tests/attn11.fcyr`): 500 mutated-checkpoint rounds
  (truncated / bit-flipped / wild-config / random) + 100 random corpora; loaders
  must reject without crashing. Plus a `test_ckpt_reject` smoke in the suite.
- `SECURITY.md` updated for the new file surfaces.

### Changed
- Toolchain pin `6.1.5`.
- `train` is now `train(run_until, total, batch, base_lr, min_lr, warmup, clip,
  log_every)` and advances the global `g_step` (enables resume); the LR
  schedule uses the fixed `total` horizon.
- `stdlib` deps gain `args`.

### Fixed
- `ckpt_load_file` allocates the exact (capped) file size instead of the 2 GB
  max bound, which the bump allocator couldn't satisfy.
- Generation prompts containing bytes absent from the vocab no longer produce a
  negative token id (out-of-bounds embedding lookup) — they fall back to id 0.

### Hardened (adversarial review)
- **Resume corpus/vocab consistency**: loading a checkpoint with a corpus whose
  byte-level vocab differs from the checkpoint's is now a hard error (`-15`)
  instead of silently mis-indexing the encoded corpus against the restored
  embeddings.
- **Dropout validation**: the checkpoint's dropout field is bit-pattern-checked
  to a finite `[0,1)` before use (rejects `NaN`, `±Inf`, `>=1.0`, negatives →
  `-14`). Validated against the bit pattern because this toolchain's f64
  comparisons are not NaN-correct.
- **I/O errors vs EOF**: `secure_read_file` / `ckpt_load_file` / `read_stdin`
  now propagate a negative `read(2)` error instead of treating it as a clean
  short read; oversize stdin (> cap) is rejected (`-2`) like the file path.
- **Sampler index**: `sample_window` masks the sign bit instead of negating
  (negating `INT64_MIN` stayed negative → potential OOB corpus read).
- A note is printed when sampling from an untrained model.
- Documented that checkpoint save is non-atomic (atomic save deferred to M4).

## [0.2.0] - 2026-06-08

Depth & training quality (roadmap M1).

### Added
- **Stacked transformer blocks** — configurable `n_layers`. The model now runs
  a residual stream through `N` pre-norm blocks; parameters are packed per-layer
  at a computed block stride, and forward/backward generalize over the stack.
- GPT-2 **residual-projection init scaling** (`1/sqrt(2·n_layers)`) on the
  attention output and MLP projection weights.
- **Gradient clipping** by global L2 norm (`model_clip_grads`).
- **LR schedule** — linear warmup then cosine decay to a floor (`lr_at`, with a
  Taylor cosine since Cyrius has no `f64_cos`).
- **Config-gated attention biases** (`bq/bk/bv/bo`) threaded through
  `attn_fwd`/`attn_bwd`; appended to the block layout only when enabled
  (default on). The MLP already carried biases.
- **Config-gated residual dropout** (inverted, per-branch masks) on the
  attention and MLP outputs; auto-disabled outside training (`g_training`) so
  generation and grad checks stay deterministic. Default off (tiny corpus).
- Full-model gradient check extended to a 2-layer model with biases (both
  blocks, attention bias, shared embeddings, head, final LayerNorm); added
  standalone dropout and attention-bias grad checks. **20 checks total.**

### Changed
- `model_init` now takes `n_layers`; `train` takes `(steps, batch, base_lr,
  min_lr, warmup, clip, log_every)`. Per-layer weights/grads are addressed via
  `PL`/`GL` + `_o_*` offset helpers (replacing the single-block `P_*`/`G_*`
  globals); shared weights via `P_tokemb()`/`P_posemb()`/`P_lnfg()`/`P_lnfb()`.
- Default config is now 3 layers; training logs `lr` and grad-norm per checkpoint.
- Toolchain pin `6.1.3` → `6.1.4`.

## [0.1.0]

### Added
- A from-scratch, dependency-free **GPT-style transformer that trains** in
  Cyrius — forward pass, hand-derived backprop, and Adam, all on raw `f64`
  arrays (no BLAS, no libc, no autodiff).
- `src/tensor.cyr` — f64-array helpers, deterministic PRNG (xorshift64 +
  splitmix seeding, Marsaglia-polar normal sampling), float printing.
- `src/ops.cyr` — linear, LayerNorm, GELU (tanh approx), softmax cross-entropy
  (forward + backward).
- `src/attn.cyr` — causal multi-head self-attention (forward + backward) over a
  single pre-allocated arena.
- `src/model.cyr` — packed parameter vector, token/positional embeddings,
  weight-tied LM head, full forward/backward wiring, Adam optimizer.
- `src/train.cyr` — char-level tokenizer, corpus, batch sampling, training
  loop, autoregressive generation (greedy + temperature sampling).
- `tests/attn11.tcyr` — 16 finite-difference gradient checks (every op,
  attention, and the full model); all passing.
- Architecture notes in `docs/architecture/001-tensors-and-floats.md`.
- Roadmap to v1.0 with versioned milestones and acceptance gates
  (`docs/development/roadmap.md`).
- CI/release process aligned to the patra/sigil model: lint warn-gate, DCE
  build + ELF verify, gradient-check suite, fuzz, benchmarks, security scan,
  and a docs/version-consistency gate; release builds the binary + source
  tarball + `SHA256SUMS`, extracts the changelog, and marks `0.x` prereleases.
- `CONTRIBUTING.md`, `SECURITY.md`, and `scripts/version-bump.sh`.

### Changed
- Toolchain pin `6.1.2` → `6.1.3`.
- `cyrius.cyml` package version now derives from `VERSION` via `${file:VERSION}`
  (VERSION is the single source of truth).
- Corpus is assembled from short segments at runtime (keeps src lint-clean
  under the 120-column gate).
