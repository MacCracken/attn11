# rupantara has no forward for the modern block yet: attn11 1.18.1's five pieces are the extraction source, and attn11 re-folds onto them once they land

**Status:** 🟢 **RESOLVED** (2026-12-15). rupantara 0.6.2 shipped the leaves, 0.7.0 the descriptor
fields and model entries, and 0.7.1 the remaining 0.7.x decisions. attn11's re-fold and its parity
test are done (bite 2a.8; see *Resolution* below). anukūlana's llama import (its 1.8.x) is the
remaining cross-repo step, and it is not attn11's.
**Placement:** roadmap #2a, bite 2a.7 (the filing) and 2a.8 (the re-fold).
**Filed:** 2026-12-12. The full request, with each piece's form, signatures and layout, is
rupantara's `docs/development/issues/2026-12-12-attn11-modern-block-forward-leaves.md`.
**Severity:** Low for attn11 (nothing is broken; the forward works in attn11). The descriptor part is
Medium for rupantara, because its 1.0 freeze would lock a descriptor without the fields.
**Affects:** attn11 1.18.1's modern-block forward (`rms_fwd` and `swiglu_fwd` in `src/ops.cyr`,
`attn_fwd_m` and `attn_fwd_row_m` in `src/attn.cyr`, the untied head in `src/model.cyr`), and
rupantara 0.6.1, which has only the GPT-2 block.

## Summary

attn11 is the proving ground for the forward rupantara serves to importers: rupantara extracted the
GPT-2 block from attn11, and attn11 re-folded onto it with its whole forward bit-identical. The
modern block (RMSNorm, QK-norm, gated attention, SwiGLU and the untied head; 1.18.0 and 1.18.1) is
the next block on that path. It is on the critical path to llama import: anukūlana imports on
rupantara (its 1.8.x).

The upstream issue asks rupantara for two things:
1. **In 0.7.x, before its freeze:** descriptor fields for the norm kind and eps, the position kind
   and RoPE base, the MLP kind, the untied head, QK-norm and the gate.
2. **When an import needs them:** the leaves, in import order — RMSNorm, RoPE, SwiGLU, the untied
   head, then QK-norm and the gate.

It also records two things an importer needs that attn11 does not show:
- **RoPE's pairing.** attn11 rotates interleaved pairs, and Hugging Face llama checkpoints store Wq
  and Wk permuted for the half-split form.
- **Biases.** llama has none, and attn11 keeps zeroed slots.

## attn11's side, once rupantara ships the leaves

- **Re-fold each piece onto the rupantara leaf,** as the GPT-2 block was (rupantara 0.6.x). attn11
  keeps its backward and its training-only paths; only the forward leaves move.
- **Gate:** with each flag on, the whole forward stays bit-identical to 1.18.1, and so does the
  cached decode (the `test_kv_*` pins). The gradient checks stay green in one binary, and the golden
  dump without flags stays byte-identical.
- **The layout stays attn11's,** whatever rupantara chooses for its own. If rupantara's offsets
  differ, the re-fold maps them, as it does today.

## Measured value (X050–X052)

At 52 K parameters: the gate −1.1 % and the untied head −2.7 % held-out alone; all five −6.8 % under
Adam and −3.4 % under Muon; RMSNorm a tie, QK-norm +0.3 %, SwiGLU only with the untied head. These
numbers do not decide what rupantara extracts, since an importer needs whatever forward the
checkpoint was trained with.

## Resolution (2026-12-15, bite 2a.8)

attn11 declares rupantara **0.7.1** and its modern-block CPU forward runs rupantara's leaves:

| attn11 | runs |
|---|---|
| `rms_fwd` (the three norm sites and QK-norm) | `ru_rms_fwd` at `ru_rms_eps()` |
| `swiglu_fwd` | `ru_swiglu_fwd` |
| the gate in `attn_fwd_m` / `attn_fwd_row_m` | `ru_attn_gate_fwd` |
| `rope_apply_fwd`, below its GPU branch | `ru_rope_fwd` at `ROPE_BASE()` |

- **What stays local:** every backward, the GPU RoPE table, and `sigmoid1` for SwiGLU's
  backward. **The untied head is not delegated,** for the reason the tied head was not:
  attn11's `head_fwd` reads globals (`rupantara-refold.md`).
- **The gate held.**
  - With each flag on, every output is byte-identical to 1.18.1: a 72-artifact golden
    comparison against the 1.18.1 binary, with four mutants each caught only where their
    path runs.
  - The `test_kv_*` decode pins and every grad check are green in one binary.
  - The suite is 1453 on x86_64 and 1446 on aarch64.
- **The parity test rupantara asked for** (its *Resolution, continued*, step 3).
  - `test_rupantara_parity` runs 8 modern configurations: rupantara's `ru_model_fwd` on an
    extended descriptor against attn11's own `model_forward`, bit for bit, in attn11's real
    layout.
  - The weights are a fixed pattern, and under RoPE the copy skips `pos_emb`.
  - An RMSNorm eps mutant fails exactly the four cases that use it.
- **The layout stays attn11's.** rupantara's matches it, except that rupantara drops `pos_emb`
  under RoPE, as the test pins.
