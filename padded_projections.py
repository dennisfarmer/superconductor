"""Pad mrt2_base's temporal attention projections to 2 rows so XLA compiles them as GEMMs.

The model streams one frame per step, so each attention projection is a 1-row
product. XLA reshapes that row to a vector, and its DotStrengthReduction pass
then rewrites any vector dot with (lhs free + rhs free) * contracting < 10,000,000
as multiply + reduce. For the 3072-wide temporal projections (3072 x 3073 = 9.4 M)
those kernels run far below the GPU's memory bandwidth: on the L40S the step
took 40.4 ms per 40 ms frame. With a second (zero) input row the operand is no
longer a vector, the dot stays a GEMM, and the step takes 29.1 ms.
See PADDED_PROJECTIONS.md.

sequence_layers' EinsumDense calls jnp.einsum, so `enabled()` swaps jnp.einsum
for the duration of tracing / compiling only. magenta_rt is not edited.
"""

import contextlib

import jax
import jax.numpy as jnp

PAD_ROWS = 2  # 2+ rows: not a vector, so DotStrengthReduction leaves the dot alone
WIDTH = 3072  # mrt2_base's temporal decoder; the measured case

_einsum = jnp.einsum
padded = {}  # einsum equation -> projections padded during the last enabled() block


def _padded_matmul(x2, w2, kw):
    """x2 (1, K) @ w2 (K, N) computed on PAD_ROWS rows (row 0 real, the rest zeros).
    optimization_barrier keeps XLA from removing the zero rows again."""
    if x2.shape[0] != 1:
        return None
    xp = jax.lax.optimization_barrier(
        jnp.concatenate([x2, jnp.zeros((PAD_ROWS - 1, x2.shape[1]), x2.dtype)]))
    y = jax.lax.optimization_barrier(jnp.matmul(
        xp, w2, precision=kw.get("precision"), preferred_element_type=kw.get("preferred_element_type")))
    return y[:1]


def _einsum_padded(subscripts, *operands, **kw):
    if isinstance(subscripts, str) and len(operands) == 2:
        x, w = operands
        eq = subscripts.replace(" ", "")
        out = None
        if eq == "...a,abc->...bc" and w.ndim == 3 and w.shape[0] == WIDTH and x.shape[-1] == WIDTH:
            y = _padded_matmul(x.reshape(-1, WIDTH), w.reshape(WIDTH, -1), kw)  # query / key / value
            out = None if y is None else y.reshape(*x.shape[:-1], *w.shape[1:])
        elif eq == "...nh,dnh->...d" and w.ndim == 3 and w.shape[0] == WIDTH \
                and tuple(x.shape[-2:]) == tuple(w.shape[1:]):
            y = _padded_matmul(x.reshape(-1, w.shape[1] * w.shape[2]), w.reshape(WIDTH, -1).T, kw)  # output
            out = None if y is None else y.reshape(*x.shape[:-2], WIDTH)
        if out is not None:
            padded[eq] = padded.get(eq, 0) + 1
            return out
    return _einsum(subscripts, *operands, **kw)


@contextlib.contextmanager
def enabled():
    """Build / compile the JAX model inside this block."""
    padded.clear()
    jnp.einsum = _einsum_padded
    try:
        yield
    finally:
        jnp.einsum = _einsum
