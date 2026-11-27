# Padded attention projections: making mrt2_base real time on one L40S

## Summary

mrt2_base generates one 40 ms frame of audio per model step. On the lh2300 L40S the step took about **40.5 ms**, slightly slower than real time (0.99x). Most of that time is spent in the temporal decoder's attention projections, which XLA compiles with its **dot strength reduction** pass (elementwise multiply + `reduce`) instead of as **GEMM kernels**. Giving each projection a second input row stops that pass from firing. With the input padded to 2 rows, the step takes **29.1 ms (1.37x real time)** on one GPU, with the same model and weights.

| | ms per 40 ms frame | real-time factor |
|---|---|---|
| current server | 40.4 | 0.99x |
| padded projections, 2 rows | 29.1 | 1.37x |

## Background: how a batch-1 projection gets compiled

The temporal decoder of mrt2_base is a 20-layer transformer with model width 3072 (24 heads × 128). Each layer has a self-attention and a cross-attention block, and each has **projections**: query, key, value and output. They are `sequence_layers` `EinsumDense` layers (`...a,abc->...bc` and `...nh,dnh->...d`), each multiplying the activation by a 3072 × 3072 weight matrix.

The model streams one frame at a time, so each projection multiplies a **single row** by the weight matrix: a matrix-vector product, or **GEMV**. In XLA's IR it is a `dot` instruction.

XLA's GPU compiler can lower a `dot` in two ways:

- **GEMM kernel (fast).** The `dot` stays a `dot` and becomes a GEMM fusion: a Triton-generated matrix-multiply kernel (`gemm_fusion_dot_*` in a profile) or a cuBLAS call. These kernels read the weight matrix in coalesced tiles at close to the GPU's memory bandwidth.
- **Dot strength reduction (slow here).** The `DotStrengthReduction` pass (`xla/backends/gpu/hlo/transforms/dot_strength_reduction.cc`) rewrites the `dot` as `broadcast` → elementwise `multiply` → `reduce` over the contracting dimension. The fusion passes then merge that reduction into neighbouring ops. In a profile these show up as `input_reduce_fusion_*` and `input_concatenate_fusion_*` kernels.

### When XLA strength-reduces a dot

`DotStrengthReduction::InstructionMatchesPattern` decides. For a floating-point dot like these it checks two things:

1. **One operand must be a vector**: its batch plus contracting dimensions cover all of its dimensions, so it has no free dimension. Otherwise the pass leaves the dot alone.
2. **The dot must be small**: `IsMatrixMultiplicationTooSmallForRewriting(dot, /*threshold=*/10000000)`, i.e.

   ```
   (lhs non-contracting size + rhs non-contracting size) × contracting size < 10,000,000
   ```

   The 10,000,000 is hard-coded. No flag changes it. The old `--xla_gpu_enable_dot_strength_reduction` flag has been removed.

The projection input in the model has shape `[1, 1, 3072]`, which is not a vector. Earlier simplification passes reshape away its size-1 dimensions, though, so by the time `DotStrengthReduction` runs, the dot is `dot(bf16[3072], bf16[3072,3072])`. The left operand is now a vector, and 3072 × (1 + 3072) ≈ 9.4 M is under the threshold, so the pass rewrites it.

| dot in mrt2_base (per step) | size at the pass | compiled as |
|---|---|---|
| temporal q / k / v / output projections, 3072 → 3072 (20 layers × self + cross attention) | 9.4 M | strength-reduced |
| depth decoder projections and feed-forward, 1024 → 1024 / 4096 | 1–4 M | strength-reduced |
| temporal feed-forward, 3072 ↔ 8192 | 25 M | GEMM |
| depth decoder output logits, 1024 → 12294 | 12.6 M | GEMM |

The strength-reduced temporal projections run far below the L40S's memory bandwidth. The worst one is the key projection: it is fused into the KV-cache `concatenate` and reads a 38 MB fp32 weight matrix in about 0.63 ms, around 14× slower than a bandwidth-bound read. That one kernel ran 20 times per frame and alone cost about **12.5 ms of the 40 ms frame**.

### Verification

On lh2300 (jax/jaxlib 0.11.2), a single `x[M, 3072] @ w[3072, 3072]` in bf16 was compiled for several values of M, and the HLO was dumped before and after `DotStrengthReduction`:

| input rows M | compiled as | median time |
|---|---|---|
| 1 | strength-reduced | 0.073 ms |
| 2 | GEMM | 0.057 ms |
| 8 | GEMM | 0.054 ms |
| 128 | GEMM | 0.080 ms |
| 183 | GEMM | 0.089 ms |
| 256 | GEMM | 0.091 ms |

Rows 2 to 183 are still under 10 M, yet they compile to GEMM, because the input is no longer a vector. All 15 shapes tested (including the model's exact einsums, the fp32-weight case, the feed-forward, logits and depth-decoder shapes) compiled as the two rules predict. Dumping the real mrt2_base step showed the pass rewriting exactly the dots in the table above.

This also explains why reshaping a projection to a 2-D matmul has no effect: XLA reshapes the 1-row input to a vector anyway.

## The change: give the projections more than one row

Before each temporal attention projection, the single input row is padded with zero rows. The `dot` then has an input of shape `[rows, 3072]`, which is not a vector, so `DotStrengthReduction` leaves it alone and XLA compiles it as a GEMM. Only row 0 of the result is kept; the zero rows are discarded.

Measured on the whole step (one L40S, 5 interleaved rounds, server path):

| input rows | ms per frame | real-time factor |
|---|---|---|
| 1 (current server) | 40.4 | 0.99x |
| 2 | 29.1 | 1.37x |
| 8 | 29.3 | 1.37x |
| 256 | 31.0 | 1.29x |

Two rows is enough and the fastest, so the change uses 2.

Two things make the padding nearly free:

- **The weights are still read once.** A GEMM kernel reads the weight matrix once whether there is 1 input row or 2, and this projection is memory-bound.
- **The extra arithmetic is negligible.** One extra row is one extra 3072 × 3072 multiply-add pass on data that is already loaded.

The padded input and the product are wrapped in `jax.lax.optimization_barrier`. Otherwise XLA's simplifier could see that the extra rows are zeros and shrink the `dot` back to one row, which would make it a vector again.

The depth decoder's dots are also strength-reduced, and padding them would work the same way. They are a much smaller part of the step, though, and the change below only pads the 3072-wide temporal projections.

## Implementation

`padded_projections.py` holds the change, and `load_model` in `mrt2_server.py` applies it. `magenta_rt` and `sequence_layers` are not edited.

`sequence_layers`' `EinsumDense` calls `jnp.einsum`, and `MagentaRT2Jax` compiles its streaming step inside its constructor. So the server builds the model inside `padded_projections.enabled()`, which swaps `jnp.einsum` for a version that pads the 3072-wide projection einsums (`...a,abc->...bc` for query / key / value, `...nh,dnh->...d` for output) when they have one input row. Every other einsum passes through unchanged, and the original `jnp.einsum` is restored when the block ends:

```python
def load_model(backend, model):
    if backend == "jax":
        from magenta_rt import MagentaRT2Jax
        import padded_projections
        with padded_projections.enabled():
            mrt = MagentaRT2Jax(size=model)
        if padded_projections.padded:
            print(f"Padded attention projections: {padded_projections.padded}", flush=True)
        return mrt
    ...
```

Each padded projection computes

```python
xp = optimization_barrier(concatenate([x, zeros((1, 3072))]))   # [2, 3072]
y  = optimization_barrier(xp @ w)[:1]                            # row 0
```

The step is compiled once at startup, as before. On startup the server prints `Padded attention projections: {...}` with how many projection einsums were padded while the step was traced. If that line is missing, the padding did not apply.

Only the JAX backend (lh2300) is affected, and only mrt2_base: the width check (3072) matches its temporal decoder. The MLX backend on the laptop is unchanged.

## Effect on the audio

The padded projection computes the same values. The GEMM kernel, though, adds up the 3072 products in a different order from the reduction kernel, so results can differ in the last bits of floating-point precision. Sampling is stochastic and autoregressive, so a tiny difference can eventually change which token gets sampled, after which the music continues differently. The output is not bit-identical to the current server, but it comes from the same model and distribution. Check it by ear against the current server with the same prompt.

## Measurement

lh2300, one NVIDIA L40S, jax/jaxlib 0.11.2, magenta-rt 2.0.3, mrt2_base with fp32 weights. Each figure is the median ms per frame over interleaved rounds, generating in 5-frame blocks with the audio copied to the host after each block, as `mrt2_server.py` does.

- current server: 40.4 ms
- padded projections, 2 rows: 29.1 ms

Profile of the 2-row step:

- The 12.5 ms `input_concatenate_fusion` is gone.
- The projections now run as `gemm_fusion_dot_*` kernels.
- Total kernel time fell from about 39 ms to about 28.5 ms per frame.
