"""Per-token int8 quantization and the int8 GEMM on MPP ``matmul2d``.

Numerics follow ``tinytune.quant`` (W8A8G8): ``quantize_rows`` produces
symmetric int8 codes and fp32 per-row scales, ``gemm`` multiplies
``a[M, K]`` by ``b`` (``[N, K]`` when ``transpose_b`` else ``[K, N]``)
with int32 accumulation and the epilogue ``acc * (s_a[m] * s_b[n])``
written as bf16. The same GEMM kernel also runs bf16 x bf16 (fp32
accumulation, no scales) so the two arms share one code path.
"""
import mlx.core as mx

_QUANT_SRC = r"""
  // One threadgroup of TPG threads per row; reads 4 bf16 at a time.
  const uint row = threadgroup_position_in_grid.x;
  const uint tid = thread_position_in_threadgroup.x;
  const ulong base = ulong(row) * K;
  threadgroup float red[32];
  float amax = 0.0f;
  for (uint k = tid * 4; k < K; k += TPG * 4) {
    float4 v = float4(*((device const vec<bfloat, 4> *)(x + base + k)));
    if (COL_SCALE) v *= float4(col_scale[k], col_scale[k + 1], col_scale[k + 2], col_scale[k + 3]);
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
  if (tid == 0) scale[row] = coded ? amax / 127.0f : 0.0f;
  for (uint k = tid * 4; k < K; k += TPG * 4) {
    float4 v = float4(*((device const vec<bfloat, 4> *)(x + base + k)));
    if (COL_SCALE) v *= float4(col_scale[k], col_scale[k + 1], col_scale[k + 2], col_scale[k + 3]);
    *((device char4 *)(codes + base + k)) = char4(int4(clamp(rint(v * inv), -127.0f, 127.0f)));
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

  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const int n = n0 + idx[0], m = m0 + idx[1];
    if (m >= int(M)) continue;
    float v = float(acc[i]);
#if IS_INT8
    v *= sa[m] * sb[n];
#endif
    y[ulong(m) * N + n] = bfloat(v);
  }
"""

TILE = {"BM": 128, "BN": 128, "BK": 128, "NSG": 8, "SWZ": 8}


def _make_quant():
    return mx.fast.metal_kernel(name="tt_quantize_rows",
                                input_names=["x", "col_scale"],
                                output_names=["codes", "scale"],
                                source=_QUANT_SRC)


def _make_gemm(is_int8, transpose_b):
    # Layout and dtype change the tensor types, so they are preprocessor
    # switches rather than template arguments.
    src = (_GEMM_SRC.replace("IN_T", "int8_t" if is_int8 else "bfloat").replace(
        "ACC_T",
        "int32_t" if is_int8 else "float").replace("IS_INT8", str(
            int(is_int8))).replace("TRANS_B",
                                   "true" if transpose_b else "false").replace(
                                       "#if true",
                                       "#if 1").replace("#if false", "#if 0"))
    names = ["a", "b", "sa", "sb"] if is_int8 else ["a", "b"]
    layout = "nt" if transpose_b else "nn"
    name = f"tt_gemm_{'i8' if is_int8 else 'bf16'}_{layout}"
    return mx.fast.metal_kernel(name=name,
                                input_names=names,
                                output_names=["y"],
                                source=src,
                                header=_GEMM_HEADER)


_QUANT = _make_quant()
_GEMM = {(i, t): _make_gemm(i, t) for i in (True, False) for t in (True, False)}


def quantize_rows(x, col_scale=None, threads=256):
    """Per-row int8 codes and fp32 scales of bf16 ``x * col_scale``."""
    assert x.ndim == 2 and x.dtype == mx.bfloat16, (x.shape, x.dtype)
    rows, k = x.shape
    assert k % 4 == 0, f"row length {k} must be a multiple of 4"
    has_col = col_scale is not None
    if not has_col:
        col_scale = mx.zeros((4,), dtype=mx.float32)
    assert col_scale.dtype == mx.float32
    codes, scale = _QUANT(inputs=[x, col_scale],
                          template=[("K", k), ("TPG", threads),
                                    ("COL_SCALE", int(has_col))],
                          grid=(rows * threads, 1, 1),
                          threadgroup=(threads, 1, 1),
                          output_shapes=[(rows, k), (rows,)],
                          output_dtypes=[mx.int8, mx.float32])
    return codes, scale


def gemm(a, b, sa=None, sb=None, *, transpose_b=True, tile=None):
    """``a @ b.T`` (or ``a @ b``) in bf16; int8 inputs need scales."""
    t = dict(TILE, **(tile or {}))
    is_int8 = a.dtype == mx.int8
    assert b.dtype == a.dtype, (a.dtype, b.dtype)
    assert (sa is not None) == is_int8 and (sb is not None) == is_int8
    m, k = a.shape
    n = b.shape[0] if transpose_b else b.shape[1]
    assert b.shape == ((n, k) if transpose_b else (k, n)), (a.shape, b.shape)
    assert k % t["BK"] == 0 and n % t["BN"] == 0, (k, n, t)
    groups = -(-m // t["BM"]) * (n // t["BN"])
    inputs = [a, b, sa, sb] if is_int8 else [a, b]
    return _GEMM[is_int8, transpose_b](inputs=inputs,
                                       template=[("M", m), ("N", n),
                                                 ("K", k)] + list(t.items()),
                                       grid=(groups * 32 * t["NSG"], 1, 1),
                                       threadgroup=(32 * t["NSG"], 1, 1),
                                       output_shapes=[(m, n)],
                                       output_dtypes=[mx.bfloat16])[0]
