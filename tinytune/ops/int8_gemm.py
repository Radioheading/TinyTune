"""Per-token int8 quantization and the int8 GEMM on MPP ``matmul2d``.

Numerics follow ``tinytune.quant`` (W8A8G8): ``quantize_rows`` produces
symmetric int8 codes and fp32 per-row scales, ``gemm`` multiplies
``a[M, K]`` by ``b`` (``[N, K]`` when ``transpose_b`` else ``[K, N]``)
with int32 accumulation and the epilogue ``acc * (s_a[m] * s_b[n])``
rounded to bf16. The same GEMM kernel also runs bf16 x bf16 (fp32
accumulation, no scales) so the two arms share one code path.

Both kernels can absorb the elementwise work around a LoRA'd base linear
without changing numerics: ``quantize_rows`` reads fp32 input and rounds it
to bf16 itself, and ``gemm`` can add an ``addend`` to the bf16-rounded
result and write fp32.
"""
import functools

import mlx.core as mx

_QUANT_HEADER = r"""
#define COLS(c) float4(col_scale[c], col_scale[c + 1], col_scale[c + 2], col_scale[c + 3])
// 4 inputs rounded to bf16 (a no-op for bf16 input), as float.
#define LOAD4(p) float4(vec<bfloat, 4>(*((device const vec<X_T, 4> *)(p))))
"""

_QUANT_SRC = r"""
  // One threadgroup of TPG threads per (row, group of G columns); G == K is
  // per-row. Each thread keeps its V float4 of the group in registers, so
  // the input is read once (amax, then codes from the same values).
  const uint tg = threadgroup_position_in_grid.x;
  const uint col0 = (tg % (K / G)) * G;
  const uint tid = thread_position_in_threadgroup.x;
  const ulong base = ulong(tg / (K / G)) * K + col0;
  threadgroup float red[32];
  float4 vals[V];
  float amax = 0.0f;
  #pragma unroll
  for (uint j = 0; j < V; ++j) {
    const uint k = (tid + j * TPG) * 4;
    float4 v = 0.0f;
    if (k < G) {
      v = LOAD4(x + base + k);
      if (COL_SCALE) v *= COLS(col0 + k);
    }
    vals[j] = v;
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
  #pragma unroll
  for (uint j = 0; j < V; ++j) {
    const uint k = (tid + j * TPG) * 4;
    if (k >= G) break;
    const float4 v = vals[j];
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

_QUANT_LORA_SRC = r"""
  // One threadgroup of NSG simdgroups per 8 rows, walking the 8 x K tile in
  // 8 x 8 blocks (block j by simdgroup j % NSG). Each lane loads the two
  // elements of its simdgroup_matrix fragment, so one read of x feeds both
  // the row amax / codes and the MMA with the 8 x R rows of a; with ONE_PASS
  // the bf16 values stay in registers for the codes, else x is read again.
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32 + lane;
  // Fragment layout of an 8 x 8 simdgroup matrix (as MLX steel/gemm/mma.h).
  const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
  const uint fn = ((lane >> 2) & 2) * 2 + (lane & 1) * 2;
  const uint row0 = threadgroup_position_in_grid.x * 8;
  const ulong rbase = ulong(row0 + fm) * K;

  simdgroup_float8x8 xm, am;
  simdgroup_float8x8 acc[R / 8];
  #pragma unroll
  for (uint r = 0; r < R / 8; ++r) acc[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  vec<bfloat, 2> vals[ONE_PASS ? NB : 1];
  float amax = 0.0f;
  #pragma unroll
  for (uint i = 0; i < NB; ++i) {
    const uint j = sg + i * NSG;
    if (j < K / 8) {
      const uint k = j * 8 + fn;
      const float2 v = float2(*((device const vec<X_T, 2> *)(x + rbase + k)));
      const vec<bfloat, 2> vb = vec<bfloat, 2>(v);
      float2 q = float2(vb);
      if (COL_SCALE) q *= float2(col_scale[k], col_scale[k + 1]);
      amax = max(amax, max(fabs(q.x), fabs(q.y)));
      if (ONE_PASS) vals[i] = vb;
      xm.thread_elements()[0] = v.x;
      xm.thread_elements()[1] = v.y;
      #pragma unroll
      for (uint r = 0; r < R / 8; ++r) {
        const float2 w = float2(*((device const vec<A_T, 2> *)(a + ulong(j * 8 + fm) * R + r * 8 + fn)));
        am.thread_elements()[0] = w.x;
        am.thread_elements()[1] = w.y;
        simdgroup_multiply_accumulate(acc[r], xm, am, acc[r]);
      }
    }
  }

  // Lanes that share a fragment row differ in lane bits 0 and 3.
  amax = max(amax, simd_shuffle_xor(amax, 1));
  amax = max(amax, simd_shuffle_xor(amax, 8));
  threadgroup float red[NSG * 8];
  threadgroup float hred[NSG * 8 * R];
  threadgroup float row_amax[8];
  if ((lane & 9) == 0) red[sg * 8 + fm] = amax;
  #pragma unroll
  for (uint r = 0; r < R / 8; ++r) simdgroup_store(acc[r], hred + sg * 8 * R + r * 8, R);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 8 * R) {
    float s = 0.0f;
    for (uint g = 0; g < NSG; ++g) s += hred[g * 8 * R + tid];
    h[ulong(row0) * R + tid] = H_T(s);
  }
  if (tid < 8) {
    float m = 0.0f;
    for (uint g = 0; g < NSG; ++g) m = max(m, red[g * 8 + tid]);
    row_amax[tid] = m;
    scale[row0 + tid] = m > 1e-30f ? m / 127.0f : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amax = row_amax[fm];
  const float inv = amax > 1e-30f ? 127.0f / amax : 0.0f;

  #pragma unroll
  for (uint i = 0; i < NB; ++i) {
    const uint j = sg + i * NSG;
    if (j < K / 8) {
      const uint k = j * 8 + fn;
      float2 q;
      if (ONE_PASS) {
        q = float2(vals[i]);
      } else {
        q = float2(vec<bfloat, 2>(float2(*((device const vec<X_T, 2> *)(x + rbase + k)))));
      }
      if (COL_SCALE) q *= float2(col_scale[k], col_scale[k + 1]);
      float2 c = rint(q * inv);
      if (SR) {
        // Stochastic rounding, hash of (row, column, seed): tinytune.quant.sr_uniform.
        uint2 hs = (uint2(k) + uint2(0, 1)) * 0x9E3779B1u + ((row0 + fm) * 0x85EBCA77u + seed[0]);
        hs ^= hs >> 15; hs *= 0x2C1B3C6Du; hs ^= hs >> 12; hs *= 0x297A2D39u; hs ^= hs >> 15;
        c = floor(q * inv + float2(hs >> 8) * (1.0f / 16777216.0f));
      }
      *((device char2 *)(codes + rbase + k)) = char2(int2(clamp(c, -127.0f, 127.0f)));
    }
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

#if HAS_LORA
  // Stage this tile's rows of lh [M, R] and columns of lb [R, N] for the
  // rank-R product of the epilogue.
  threadgroup float lora_h[BM * R];
  threadgroup float lora_b[R * BN];
  for (uint i = thread_position_in_threadgroup.x; i < BM * R; i += 32 * NSG) {
    const int m = m0 + int(i / R);
    lora_h[i] = m < int(M) ? float(lh[ulong(m) * R + i % R]) : 0.0f;
  }
  for (uint i = thread_position_in_threadgroup.x; i < R * BN; i += 32 * NSG) {
    lora_b[i] = float(lb[ulong(i / BN) * N + n0 + i % BN]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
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
#if HAS_ADDEND
    y[ulong(m) * N + n] =
        OUT_T(float(bfloat(v)) + float(addend[ulong(m) * N + n]));
#elif HAS_LORA
    // As MLX: the rank-R product is rounded to OUT_T before the add.
    float l = 0.0f;
    for (uint r = 0; r < R; ++r) {
      l = fma(lora_h[idx[1] * R + r], lora_b[r * BN + idx[0]], l);
    }
    y[ulong(m) * N + n] = OUT_T(float(bfloat(v)) + float(OUT_T(l)));
#else
    y[ulong(m) * N + n] = OUT_T(bfloat(v));
#endif
  }
"""

TILE = {"BM": 128, "BN": 128, "BK": 128, "NSG": 8, "SWZ": 8}


def _make_quant():
    return mx.fast.metal_kernel(name="tt_quantize_rows",
                                input_names=["x", "col_scale", "seed"],
                                output_names=["codes", "scale"],
                                source=_QUANT_SRC,
                                header=_QUANT_HEADER)


@functools.lru_cache(maxsize=None)
def _make_gemm(is_int8, transpose_b, grouped, epilogue):
    """GEMM kernel variant; ``epilogue`` is None, "addend" or "lora"."""
    # Layout and dtype change the tensor types, so they are preprocessor
    # switches rather than template arguments.
    subs = {
        "IN_T": "int8_t" if is_int8 else "bfloat",
        "ACC_T": "int32_t" if is_int8 else "float",
        "IS_INT8": str(int(is_int8)),
        "GROUPED": str(int(grouped)),
        "TRANS_B": str(int(transpose_b)),
        "HAS_ADDEND": str(int(epilogue == "addend")),
        "HAS_LORA": str(int(epilogue == "lora")),
    }
    src = _GEMM_SRC
    for key, value in subs.items():
        src = src.replace(key, value)
    names = ["a", "b", "sa", "sb"] if is_int8 else ["a", "b"]
    names += {None: [], "addend": ["addend"], "lora": ["lh", "lb"]}[epilogue]
    layout = "nt" if transpose_b else "nn"
    name = f"tt_gemm_{'i8' if is_int8 else 'bf16'}_{layout}"
    name += "_grouped" if grouped else ""
    name += f"_{epilogue}" if epilogue else ""
    return mx.fast.metal_kernel(name=name,
                                input_names=names,
                                output_names=["y"],
                                source=src,
                                header=_GEMM_HEADER)


_QUANT = _make_quant()
_QUANT_LORA = mx.fast.metal_kernel(name="tt_quantize_rows_lora",
                                   input_names=["x", "a", "col_scale", "seed"],
                                   output_names=["codes", "scale", "h"],
                                   source=_QUANT_LORA_SRC)


def quantize_rows(x, col_scale=None, group=None, seed=None):
    """Int8 codes and fp32 scales of bf16 ``x * col_scale``.

    fp32 ``x`` is rounded to bf16 in the kernel, the same as quantizing
    ``x.astype(mx.bfloat16)`` without the separate cast.

    Scales are per row (``[rows]``) or, with ``group``, per row and group of
    ``group`` columns (``[rows, K / group]``). With a uint32 ``seed`` codes are
    stochastically rounded (``tinytune.quant.sr_uniform``), else nearest; pass
    the seed as a uint32 ``mx.array`` of shape ``[1]`` when it changes per
    step, so it is a graph input rather than a constant.
    """
    assert x.ndim == 2 and x.dtype in (mx.bfloat16, mx.float32), (x.shape,
                                                                  x.dtype)
    rows, k = x.shape
    g = group or k
    assert g % 4 == 0 and k % g == 0, f"bad group {g} for row length {k}"
    # Up to 8 float4 per thread in registers; long rows (klein: 9216 to
    # 27648) take 1024 threads. Whole simdgroups: the amax reduction reads
    # one partial per simdgroup.
    threads = min(256, -(-g // 128) * 32) if g <= 8192 else 1024
    per_thread = -(-g // (4 * threads))
    assert per_thread <= 8, f"row group {g} too long for one pass"
    has_col = col_scale is not None
    if not has_col:
        col_scale = mx.zeros((4,), dtype=mx.float32)
    assert col_scale.dtype == mx.float32
    sr = seed is not None
    if not isinstance(seed, mx.array):
        seed = mx.array([int(seed) if sr else 0], dtype=mx.uint32)
    assert seed.dtype == mx.uint32 and seed.shape == (1,), seed
    codes, scale = _QUANT(inputs=[x, col_scale, seed],
                          template=[("X_T", x.dtype), ("K", k), ("G", g),
                                    ("TPG", threads), ("V", per_thread),
                                    ("COL_SCALE", int(has_col)),
                                    ("SR", int(sr))],
                          grid=(rows * (k // g) * threads, 1, 1),
                          threadgroup=(threads, 1, 1),
                          output_shapes=[(rows, k),
                                         (rows,) if group is None else
                                         (rows, k // g)],
                          output_dtypes=[mx.int8, mx.float32])
    return codes, scale


def quantize_rows_lora(x, a, col_scale=None, seed=None, max_regs=48):
    """``quantize_rows(x, col_scale, seed=seed)`` and ``h = x @ a`` from one
    read of ``x``.

    ``h`` (``[rows, R]``, dtype of ``x``) is the product of the unrounded
    ``x`` and ``a`` (``[K, R]``) summed in fp32, as ``mx.matmul(x, a)`` with
    ``a`` in the dtype of ``x``; only the summation order differs. Rows whose
    8-row tile holds at most ``max_regs`` bf16 pairs per thread are read once,
    longer ones twice (the second read for the codes).
    """
    assert x.ndim == 2 and x.dtype in (mx.bfloat16, mx.float32), (x.shape,
                                                                  x.dtype)
    rows, k = x.shape
    rank = a.shape[1]
    assert a.shape == (k, rank) and rank % 8 == 0, (a.shape, k)
    assert rows % 8 == 0 and k % 8 == 0, f"rows {rows}, K {k}: need 8 | both"
    nsg = 32
    per_thread = -(-k // (8 * nsg))
    has_col = col_scale is not None
    if not has_col:
        col_scale = mx.zeros((2,), dtype=mx.float32)
    assert col_scale.dtype == mx.float32
    sr = seed is not None
    if not isinstance(seed, mx.array):
        seed = mx.array([int(seed) if sr else 0], dtype=mx.uint32)
    assert seed.dtype == mx.uint32 and seed.shape == (1,), seed
    codes, scale, h = _QUANT_LORA(inputs=[x, a, col_scale, seed],
                                  template=[("X_T", x.dtype), ("A_T", a.dtype),
                                            ("H_T", x.dtype), ("K", k),
                                            ("R", rank), ("NSG", nsg),
                                            ("NB", per_thread),
                                            ("ONE_PASS",
                                             int(per_thread <= max_regs)),
                                            ("COL_SCALE", int(has_col)),
                                            ("SR", int(sr))],
                                  grid=(rows // 8 * nsg * 32, 1, 1),
                                  threadgroup=(nsg * 32, 1, 1),
                                  output_shapes=[(rows, k), (rows,),
                                                 (rows, rank)],
                                  output_dtypes=[mx.int8, mx.float32, x.dtype])
    return codes, scale, h


def gemm(a,
         b,
         sa=None,
         sb=None,
         *,
         transpose_b=True,
         group=None,
         tile=None,
         addend=None,
         lora=None,
         out_dtype=mx.bfloat16):
    """``a @ b.T`` (or ``a @ b``) rounded to bf16; int8 inputs need scales.

    ``sa`` is ``[M]``, or ``[M, K / group]`` for per-group scales on ``a``.
    With ``addend`` (``[M, N]``, int8 per-row only) the result is
    ``float(bf16 product) + addend`` rounded once to ``out_dtype``. With
    ``lora = (h, w)`` (``[M, R]`` and ``[R, N]``) the addend is computed in
    the epilogue as ``h @ w`` in fp32, rounded to ``out_dtype`` first as an
    MLX matmul in that dtype would be.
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
    assert addend is None or lora is None, "one epilogue at a time"
    epilogue = "addend" if addend is not None else "lora" if lora else None
    extra = [addend] if addend is not None else list(lora or [])
    rank = lora[0].shape[1] if lora else 1
    if epilogue:
        assert is_int8 and not grouped, "epilogues are int8 per-row only"
    if addend is not None:
        assert addend.shape == (m, n), (addend.shape, (m, n))
    if lora:
        assert lora[0].shape == (m, rank) and lora[1].shape == (rank, n), (
            lora[0].shape, lora[1].shape, (m, n))
    tiles = -(-m // t["BM"]) * (n // t["BN"])
    inputs = [a, b, sa, sb] if is_int8 else [a, b]
    inputs += extra
    if group is not None and not grouped:
        inputs[2] = sa.reshape(m)
    cap = t["BM"] * t["BN"] // (32 * t["NSG"])
    return _make_gemm(is_int8, transpose_b, grouped,
                      epilogue)(inputs=inputs,
                                template=[("OUT_T", out_dtype), ("M", m),
                                          ("N", n), ("K", k), ("G", group or k),
                                          ("R", rank),
                                          ("CAP", cap)] + list(t.items()),
                                grid=(tiles * 32 * t["NSG"], 1, 1),
                                threadgroup=(32 * t["NSG"], 1, 1),
                                output_shapes=[(m, n)],
                                output_dtypes=[out_dtype])[0]
