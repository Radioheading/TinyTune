"""Per-token int8 quantization and the int8 GEMM on MPP ``matmul2d``.

Numerics follow ``tinytune.quant`` (W8A8G8): ``quantize_rows`` produces
symmetric int8 codes and fp32 per-row scales, ``gemm`` multiplies
``a[M, K]`` by ``b`` (``[N, K]`` when ``transpose_b`` else ``[K, N]``)
with int32 accumulation and the epilogue ``acc * (s_a[m] * s_b[n])``
written as bf16. The same GEMM kernel also runs bf16 x bf16 (fp32
accumulation, no scales) so the two arms share one code path.
"""
import mlx.core as mx

_QUANT_HEADER = r"""
#define COLS(c) float4(col_scale[c], col_scale[c + 1], col_scale[c + 2], col_scale[c + 3])
"""

_QUANT_SRC = r"""
  // One threadgroup of TPG threads per (row, group of G columns); G == K is
  // per-row. Reads 4 bf16 at a time.
  const uint tg = threadgroup_position_in_grid.x;
  const uint col0 = (tg % (K / G)) * G;
  const uint tid = thread_position_in_threadgroup.x;
  const ulong base = ulong(tg / (K / G)) * K + col0;
  threadgroup float red[32];
  float amax = 0.0f;
  for (uint k = tid * 4; k < G; k += TPG * 4) {
    float4 v = float4(*((device const vec<bfloat, 4> *)(x + base + k)));
    if (COL_SCALE) v *= COLS(col0 + k);
    amax = max(amax, max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
  }
  amax = simd_max(amax);
  if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simdgroup_index_in_threadgroup == 0) {
    float v = thread_index_in_simdgroup < TPG / 32 ? red[thread_index_in_simdgroup] : 0.0f;
    v = simd_max(v);
    if (thread_index_in_simdgroup == 0) red[0] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amax = red[0];
  const bool coded = amax > 1e-30f;
  const float inv = coded ? 127.0f / amax : 0.0f;
  if (tid == 0) scale[tg] = coded ? amax / 127.0f : 0.0f;
  const uint row = tg / (K / G);
  for (uint k = tid * 4; k < G; k += TPG * 4) {
    float4 v = float4(*((device const vec<bfloat, 4> *)(x + base + k)));
    if (COL_SCALE) v *= COLS(col0 + k);
    float4 r = rint(v * inv);
    if (SR) {
      // Stochastic rounding, hash of (row, absolute column, seed): tinytune.quant.sr_uniform.
      uint4 h = (uint4(col0 + k) + uint4(0, 1, 2, 3)) * 0x9E3779B1u + (row * 0x85EBCA77u + seed[0]);
      h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
      r = floor(v * inv + float4(h >> 8) * (1.0f / 16777216.0f));
    }
    *((device char4 *)(codes + base + k)) = char4(int4(clamp(r, -127.0f, 127.0f)));
  }
"""

_GEMM_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_GEMM_SRC = r"""
  constexpr auto desc = matmul2d_descriptor(
      BM, BN, BK, false, TRANS_B, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  using T = tensor<device IN_T, dextents<int32_t, 2>, tensor_inline>;
  T ta((device IN_T *)a, dextents<int32_t, 2>(K, M));
#if TRANS_B
  T tb((device IN_T *)b, dextents<int32_t, 2>(K, N));
#else
  T tb((device IN_T *)b, dextents<int32_t, 2>(N, K));
#endif

  // Swizzle: SWZ consecutive M tiles share each N tile to reuse b in cache.
  const uint tiles_n = N / BN;
  const uint tiles_m = (M + BM - 1) / BM;
  const uint tg = threadgroup_position_in_grid.x;
  const uint grp = tg / (SWZ * tiles_n);
  const uint within = tg % (SWZ * tiles_n);
  const uint height = min(uint(SWZ), tiles_m - grp * SWZ);
  const int m0 = int(grp * SWZ + within % height) * BM;
  const int n0 = int(within / height) * BN;

#if TRANS_B
  auto b0 = tb.template slice<BK, BN>(0, n0);
#else
  auto b0 = tb.template slice<BN, BK>(n0, 0);
#endif
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(ta.template slice<BK, BM>(0, m0)), decltype(b0), ACC_T>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) acc[i] = 0;

#if GROUPED
  // Per-(row, group) scales on a: accumulate int32 over the G / BK chunks of
  // a group without stopping, then flush once per group into fp32.
  float accf[CAP];
  #pragma unroll
  for (uint16_t i = 0; i < CAP; ++i) accf[i] = 0.0f;
  for (int g0 = 0; g0 < int(K); g0 += G) {
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
      if (acc.is_valid_element(i)) acc[i] = 0;
    for (int k = g0; k < g0 + G; k += BK) {
#if TRANS_B
    auto bk = tb.template slice<BK, BN>(k, n0);
#else
    auto bk = tb.template slice<BN, BK>(n0, k);
#endif
    if (m0 + BM <= int(M)) {
      auto ak = ta.template slice<BK, BM>(k, m0);
      op.run(ak, bk, acc);
    } else {
      auto ak = ta.slice(k, m0);  // ragged last M tile
      op.run(ak, bk, acc);
    }
    }
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const int m = m0 + acc.get_multidimensional_index(i)[1];
      if (m < int(M)) accf[i] += float(acc[i]) * sa[ulong(m) * (K / G) + g0 / G];
    }
  }
#else
  for (int k = 0; k < int(K); k += BK) {
#if TRANS_B
    auto bk = tb.template slice<BK, BN>(k, n0);
#else
    auto bk = tb.template slice<BN, BK>(n0, k);
#endif
    if (m0 + BM <= int(M)) {
      auto ak = ta.template slice<BK, BM>(k, m0);
      op.run(ak, bk, acc);
    } else {
      auto ak = ta.slice(k, m0);  // ragged last M tile
      op.run(ak, bk, acc);
    }
  }
#endif

  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const int n = n0 + idx[0], m = m0 + idx[1];
    if (m >= int(M)) continue;
#if GROUPED
    const float v = accf[i] * sb[n];
#elif IS_INT8
    const float v = float(acc[i]) * (sa[m] * sb[n]);
#else
    const float v = float(acc[i]);
#endif
    y[ulong(m) * N + n] = bfloat(v);
  }
"""

TILE = {"BM": 128, "BN": 128, "BK": 128, "NSG": 8, "SWZ": 8}


def _make_quant():
    return mx.fast.metal_kernel(name="tt_quantize_rows",
                                input_names=["x", "col_scale", "seed"],
                                output_names=["codes", "scale"],
                                source=_QUANT_SRC,
                                header=_QUANT_HEADER)


def _make_gemm(is_int8, transpose_b, grouped=False):
    # Layout and dtype change the tensor types, so they are preprocessor
    # switches rather than template arguments.
    subs = {
        "IN_T": "int8_t" if is_int8 else "bfloat",
        "ACC_T": "int32_t" if is_int8 else "float",
        "IS_INT8": str(int(is_int8)),
        "GROUPED": str(int(grouped)),
        "TRANS_B": str(int(transpose_b)),
    }
    src = _GEMM_SRC
    for key, value in subs.items():
        src = src.replace(key, value)
    names = ["a", "b", "sa", "sb"] if is_int8 else ["a", "b"]
    layout = "nt" if transpose_b else "nn"
    name = f"tt_gemm_{'i8' if is_int8 else 'bf16'}_{layout}"
    name += "_grouped" if grouped else ""
    return mx.fast.metal_kernel(name=name,
                                input_names=names,
                                output_names=["y"],
                                source=src,
                                header=_GEMM_HEADER)


_QUANT = _make_quant()
# (is_int8, transpose_b, grouped); grouped scales exist only for int8.
_GEMM = {
    (i, t, g): _make_gemm(i, t, g)
    for i, g in ((False, False), (True, False), (True, True))
    for t in (True, False)
}


def quantize_rows(x, col_scale=None, group=None, seed=None):
    """Int8 codes and fp32 scales of bf16 ``x * col_scale``.

    Scales are per row (``[rows]``) or, with ``group``, per row and group of
    ``group`` columns (``[rows, K / group]``). With a uint32 ``seed`` codes are
    stochastically rounded (``tinytune.quant.sr_uniform``), else nearest; pass
    the seed as a uint32 ``mx.array`` of shape ``[1]`` when it changes per
    step, so it is a graph input rather than a constant.
    """
    assert x.ndim == 2 and x.dtype == mx.bfloat16, (x.shape, x.dtype)
    rows, k = x.shape
    g = group or k
    assert g % 4 == 0 and k % g == 0, f"bad group {g} for row length {k}"
    threads = min(256, max(32, g // 4))
    has_col = col_scale is not None
    if not has_col:
        col_scale = mx.zeros((4,), dtype=mx.float32)
    assert col_scale.dtype == mx.float32
    sr = seed is not None
    if not isinstance(seed, mx.array):
        seed = mx.array([int(seed) if sr else 0], dtype=mx.uint32)
    assert seed.dtype == mx.uint32 and seed.shape == (1,), seed
    codes, scale = _QUANT(inputs=[x, col_scale, seed],
                          template=[("K", k), ("G", g), ("TPG", threads),
                                    ("COL_SCALE", int(has_col)),
                                    ("SR", int(sr))],
                          grid=(rows * (k // g) * threads, 1, 1),
                          threadgroup=(threads, 1, 1),
                          output_shapes=[(rows, k),
                                         (rows,) if group is None else
                                         (rows, k // g)],
                          output_dtypes=[mx.int8, mx.float32])
    return codes, scale


def gemm(a, b, sa=None, sb=None, *, transpose_b=True, group=None, tile=None):
    """``a @ b.T`` (or ``a @ b``) in bf16; int8 inputs need scales.

    ``sa`` is ``[M]``, or ``[M, K / group]`` for per-group scales on ``a``.
    """
    t = dict(TILE, **(tile or {}))
    is_int8 = a.dtype == mx.int8
    assert b.dtype == a.dtype, (a.dtype, b.dtype)
    assert (sa is not None) == is_int8 and (sb is not None) == is_int8
    m, k = a.shape
    n = b.shape[0] if transpose_b else b.shape[1]
    assert b.shape == ((n, k) if transpose_b else (k, n)), (a.shape, b.shape)
    assert k % t["BK"] == 0 and n % t["BN"] == 0, (k, n, t)
    grouped = group is not None and group < k
    if grouped:
        assert is_int8 and group % t["BK"] == 0 and k % group == 0, (group, t)
        assert sa.shape == (m, k // group), sa.shape
    tiles = -(-m // t["BM"]) * (n // t["BN"])
    inputs = [a, b, sa, sb] if is_int8 else [a, b]
    if group is not None and not grouped:
        inputs[2] = sa.reshape(m)
    cap = t["BM"] * t["BN"] // (32 * t["NSG"])
    return _GEMM[is_int8, transpose_b,
                 grouped](inputs=inputs,
                          template=[("M", m), ("N", n), ("K", k),
                                    ("G", group or k),
                                    ("CAP", cap)] + list(t.items()),
                          grid=(tiles * 32 * t["NSG"], 1, 1),
                          threadgroup=(32 * t["NSG"], 1, 1),
                          output_shapes=[(m, n)],
                          output_dtypes=[mx.bfloat16])[0]
