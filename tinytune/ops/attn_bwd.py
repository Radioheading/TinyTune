"""Attention backward with S and dP kept on chip, for MLX on M5.

MLX 0.32.4's SDPA VJP runs plain GEMMs plus ``sdpa_vjp_ds`` / ``reduce``
kernels and writes the N x N S, dP, P and dS to device memory (#3 K4f 13:0x):
at 512^2 (N = 1536, 24 heads, d = 128) that is 3.5 ms per block against
2.2 ms for its five GEMMs at ``mx.matmul`` speed. Here one kernel computes
the two GEMMs with the short inner dimension (S = Q K^T and dP = dO V^T) on
the same output tile and writes only

    P  = exp2(S * scale * log2 e - L)
    dS = scale * P * (dP - delta)

in the input dtype, where ``L`` is the base-2 row log-sum-exp (from the
forward) and ``delta = rowsum(dO * O)``. The three GEMMs with the long inner
dimension (dV = P^T dO, dK = dS^T Q, dQ = dS K) are ``mx.matmul``.

Layout ``(B, H, N, D)`` as in ``mx.fast.scaled_dot_product_attention``, no
mask, fp32 accumulation; N must be a multiple of the tile.
"""
import functools

import mlx.core as mx

from tinytune.ops import flash_attn

LOG2E = 1.4426950408889634
# Fastest of six tiles at N = 1536 (07_K4_attn_1_ops, #3 K4f).
TILE = {"BM": 32, "BN": 64, "BK": 128, "NSG": 2, "SWZ": 4}

_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

# Tensor extents are (inner, outer): Q, K, V, dO are [N, D] row-major per
# (batch, head), so (D, N); both GEMMs are A [N, D] x B[N, D]^T.
_SOURCE = r"""
  const int N = int(q_shape[2]);
  const int D = int(q_shape[3]);
  const uint bh = threadgroup_position_in_grid.y;
  const ulong in_off = ulong(bh) * N * D;
  const ulong out_off = ulong(bh) * N * N;

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, BK, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  using T = tensor<device IN_T, dextents<int32_t, 2>, tensor_inline>;
  T tq((device IN_T *)(q + in_off), dextents<int32_t, 2>(D, N));
  T tk((device IN_T *)(k + in_off), dextents<int32_t, 2>(D, N));
  T tv((device IN_T *)(v + in_off), dextents<int32_t, 2>(D, N));
  T tdo((device IN_T *)(dout + in_off), dextents<int32_t, 2>(D, N));

  // Swizzle: SWZ consecutive row tiles share each column tile (K / V rows).
  const uint tiles_n = N / BN;
  const uint tiles_m = N / BM;
  const uint tg = threadgroup_position_in_grid.x;
  const uint grp = tg / (SWZ * tiles_n);
  const uint within = tg % (SWZ * tiles_n);
  const uint height = min(uint(SWZ), tiles_m - grp * SWZ);
  const int m0 = int(grp * SWZ + within % height) * BM;
  const int n0 = int(within / height) * BN;

  auto b0 = tk.template slice<BK, BN>(0, n0);
  auto s = op.template get_destination_cooperative_tensor<
      decltype(tq.template slice<BK, BM>(0, m0)), decltype(b0), float>();
  auto dp = op.template get_destination_cooperative_tensor<
      decltype(tq.template slice<BK, BM>(0, m0)), decltype(b0), float>();
  #pragma unroll
  for (uint16_t i = 0; i < s.get_capacity(); ++i)
    if (s.is_valid_element(i)) { s[i] = 0; dp[i] = 0; }

  for (int kk = 0; kk < D; kk += BK) {
    auto aq = tq.template slice<BK, BM>(kk, m0);
    auto bk = tk.template slice<BK, BN>(kk, n0);
    op.run(aq, bk, s);
    auto ado = tdo.template slice<BK, BM>(kk, m0);
    auto bv = tv.template slice<BK, BN>(kk, n0);
    op.run(ado, bv, dp);
  }

  const float sc = scl[0];   // scale * log2(e)
  const float scale = scl[1];
  #pragma unroll
  for (uint16_t i = 0; i < s.get_capacity(); ++i) {
    if (!s.is_valid_element(i)) continue;
    auto idx = s.get_multidimensional_index(i);
    const int n = n0 + idx[0], m = m0 + idx[1];
    const ulong row = ulong(bh) * N + m;
    const float pv = fast::exp2(s[i] * sc - l2[row]);
    const ulong o = out_off + ulong(m) * N + n;
    p[o] = IN_T(pv);
    ds[o] = IN_T(scale * pv * (dp[i] - delta[row]));
  }
"""


@functools.lru_cache(maxsize=None)
def _kernel(dtype, tile):
    src = _SOURCE.replace("IN_T", {
        mx.bfloat16: "bfloat",
        mx.float16: "half"
    }[dtype])
    for key, value in tile:
        src = src.replace(key, str(value))
    return mx.fast.metal_kernel(
        name="tt_attn_sdp_" + "_".join(f"{k}{v}" for k, v in tile),
        input_names=["q", "k", "v", "dout", "l2", "delta", "scl"],
        output_names=["p", "ds"],
        source=src,
        header=_HEADER)


def probs_and_dscores(q, k, v, do, l2, delta, *, scale, tile=None):
    """``(P, dS)``, ``[B, H, N, N]`` in the input dtype (dS has ``scale``)."""
    tile = dict(TILE, **(tile or {}))
    b, h, n, d = q.shape
    assert q.shape == k.shape == v.shape == do.shape, "no GQA / cross attn"
    assert (n % tile["BM"] == 0 and n % tile["BN"] == 0 and
            d % tile["BK"] == 0), f"N = {n}, D = {d} must fit the tile {tile}"
    threads = 32 * tile["NSG"]
    tiles = (n // tile["BM"]) * (n // tile["BN"])
    scl = mx.array([scale * LOG2E, scale], mx.float32)
    return _kernel(q.dtype, tuple(sorted(tile.items())))(
        inputs=[q, k, v, do, l2, delta, scl],
        output_shapes=[(b, h, n, n)] * 2,
        output_dtypes=[q.dtype] * 2,
        grid=(tiles * threads, b * h, 1),
        threadgroup=(threads, 1, 1))


def attention_bwd(q, k, v, o, do, l2, *, scale, tile=None):
    """``(dq, dk, dv)`` of ``o = sdpa(q, k, v, scale)`` from ``do``, ``l2``."""
    delta = (do.astype(mx.float32) * o.astype(mx.float32)).sum(-1)
    p, ds = probs_and_dscores(q, k, v, do, l2, delta, scale=scale, tile=tile)
    dv = p.swapaxes(-1, -2) @ do
    dk = ds.swapaxes(-1, -2) @ q
    dq = ds @ k
    return dq, dk, dv


@functools.lru_cache(maxsize=None)
def _sdpa(scale, tile):

    @mx.custom_function
    def sdpa(q, k, v):
        return flash_attn.flash_attention_fwd(q, k, v, scale)

    @sdpa.vjp
    def sdpa_vjp(primals, cotangents, outputs):
        q, k, v = primals
        o, l2 = outputs
        return attention_bwd(q,
                             k,
                             v,
                             o,
                             cotangents[0],
                             l2,
                             scale=scale,
                             tile=dict(tile) if tile else None)

    return sdpa


def scaled_dot_product_attention(q, k, v, scale, tile=None):
    """Attention output; the forward keeps ``L`` for this module's backward."""
    key = tuple(sorted(tile.items())) if tile else None
    return _sdpa(scale, key)(q, k, v)[0]
