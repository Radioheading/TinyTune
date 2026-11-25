"""Flash attention backward for MLX on M5 (Metal ``matmul2d``), no mask.

Status: measured on par with the MLX 0.32.4 SDPA VJP (1.00x at N=8704,
1.01x at N=1536, B=1 H=24 D=128 bf16; issue #2), so it is not wired into
training. The backward runs 7 N x N x D GEMMs (S and dP recomputed for dQ
and for dK/dV) plus a separate log-sum-exp pass, against MLX's 5, at
26-39 TFLOP/s vs ~47 for the MLX forward; that eats what keeping S / P / dS
out of device memory saves.

Layout ``(B, H, N, D)`` as in ``mx.fast.scaled_dot_product_attention``; bf16 or
fp16 inputs, fp32 accumulation. The split follows FlashAttention-2 / MFA
(philipturner/metal-flash-attention, MIT): no atomics, S / P / dP / dS never
leave registers, three kernels from one source:

* ``KIND 0``: ``L_i = log2 sum_j exp2(S_ij * scale * log2 e)`` per query row.
* ``KIND 1``: ``dQ_i = scale * sum_j dS_ij K_j`` per block of query rows.
* ``KIND 2``: ``dK_j = scale * sum_i dS_ij Q_i`` and ``dV_j = sum_i P_ij dO_i``
  per block of key rows.

with ``P = exp2(S * scale * log2 e - L)``, ``dP = dO V^T``,
``dS = P * (dP - delta)`` and ``delta_i = rowsum(dO_i * O_i)``.

Each simdgroup owns 16 rows and walks the other side in blocks of 32. With
``split=2`` the simdgroups of a threadgroup work in pairs on the same 16 rows:
one computes the S tile, the other the dP tile, they swap tiles through
threadgroup memory and each accumulates half of the head dim. This halves the
accumulator registers (dK and dV of 16 rows x 128 columns are 128 floats per
lane, which spill) without recomputing anything.

A 16x32 ``matmul2d`` destination gives each lane rows ``(fm, fm + 8)`` x
columns ``(16 j + fn + c)``; that is the left-input layout of the 16x16
slices of the following P x matrix product, so P and dS feed the next GEMM
straight from registers.
"""
import mlx.core as mx

LOG2E = 1.4426950408889634
ROW_GROUPS = 2  # 16-row groups per threadgroup; 2 beat 4 and 8 by 3-8% on M5

_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_SOURCE = r"""
  constexpr int NF = D / 16;       // 16-column fragments of the head dim
  constexpr int NFW = NF / WN;     // fragments accumulated by one simdgroup
  const ushort lane = thread_index_in_simdgroup;
  const ushort sg = simdgroup_index_in_threadgroup;
  const ushort role = sg % WN;
  const int H = int(q_shape[1]);
  const int N = int(q_shape[2]);
  const int b = int(threadgroup_position_in_grid.z), h = int(threadgroup_position_in_grid.y);
  const ulong bh = ulong(b) * H + h;
  const int base = int(threadgroup_position_in_grid.x) * (RG * 16) + int(sg / WN) * 16;
  // Paired simdgroups meet at barriers, so only unpaired ones may leave early.
  if (WN == 1 && base >= N) return;
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  const int r0 = min(base + fm, N - 1), r1 = min(base + fm + 8, N - 1);
  const ulong off = bh * ulong(N) * D;
  const int c0 = role * (D / WN);  // first head-dim column accumulated here
  const float sc = scl[0];         // scale * log2(e)
  auto Lp = l2 + bh * ulong(N);
  typedef vec<T, 4> TV;

  constexpr auto nt_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<nt_desc, execution_simdgroup> nt_op;
  auto ca = nt_op.template get_left_input_cooperative_tensor<T, T, float>();
  auto cb = nt_op.template get_right_input_cooperative_tensor<T, T, float>();
  auto cs = nt_op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
  constexpr auto nn_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<nn_desc, execution_simdgroup> nn_op;
  auto cp = nn_op.template get_left_input_cooperative_tensor<T, T, float>();
  auto cv = nn_op.template get_right_input_cooperative_tensor<T, T, float>();
  auto co = nn_op.template get_destination_cooperative_tensor<decltype(cp), decltype(cv), float>();

// s[j][r*4+c] = sum_d A[own row r][d] * B[cbk + 16j + fn + c][d]
#define NT(A, B, cbk, s) { \
    _Pragma("unroll") for (int e = 0; e < 16; ++e) cs[e] = 0; \
    _Pragma("unroll") for (int f = 0; f < NF; ++f) { \
      const TV a0 = *((device const TV*)((A) + ulong(r0) * D + f * 16 + fn)); \
      const TV a1 = *((device const TV*)((A) + ulong(r1) * D + f * 16 + fn)); \
      _Pragma("unroll") for (int c = 0; c < 4; ++c) { ca[c] = a0[c]; ca[4 + c] = a1[c]; } \
      _Pragma("unroll") for (int j = 0; j < 2; ++j) _Pragma("unroll") for (int r = 0; r < 2; ++r) { \
        const int rr = min((cbk) + 16 * j + fm + 8 * r, N - 1); \
        const TV bv = *((device const TV*)((B) + ulong(rr) * D + f * 16 + fn)); \
        _Pragma("unroll") for (int c = 0; c < 4; ++c) cb[j * 8 + r * 4 + c] = bv[c]; \
      } \
      nt_op.run(ca, cb, cs); \
    } \
    _Pragma("unroll") for (int j = 0; j < 2; ++j) _Pragma("unroll") for (int e = 0; e < 8; ++e) s[j][e] = cs[j * 8 + e]; }

// acc[f][r*4+c] (own row r, col c0 + 16f + fn + c) += sum_k P[own row r][k] * C[cbk + k][c0 + 16f + fn + c]
#define NN(P, C, cbk, acc) { \
    _Pragma("unroll") for (int f = 0; f < NFW; f += 2) { \
      _Pragma("unroll") for (int e = 0; e < 8; ++e) { co[e] = acc[f][e]; co[8 + e] = acc[f + 1][e]; } \
      _Pragma("unroll") for (int j = 0; j < 2; ++j) { \
        _Pragma("unroll") for (int e = 0; e < 8; ++e) cp[e] = T(P[j][e]); \
        _Pragma("unroll") for (int g = 0; g < 2; ++g) _Pragma("unroll") for (int r = 0; r < 2; ++r) { \
          const int rr = min((cbk) + 16 * j + fm + 8 * r, N - 1); \
          const TV cvv = *((device const TV*)((C) + ulong(rr) * D + c0 + (f + g) * 16 + fn)); \
          _Pragma("unroll") for (int c = 0; c < 4; ++c) cv[g * 8 + r * 4 + c] = cvv[c]; \
        } \
        nn_op.run(cp, cv, co); \
      } \
      _Pragma("unroll") for (int e = 0; e < 8; ++e) { acc[f][e] = co[e]; acc[f + 1][e] = co[8 + e]; } \
    } }

// Two GEMM tiles x (= A x B^T) and y (= A2 x B2^T) of the same rows: computed
// by one simdgroup (WN == 1) or one each by a pair that then swaps them.
#if WN == 2
  threadgroup float xch[RG * 2 * 16 * 32];
  threadgroup float* mine = xch + (sg * 16) * 32 + lane;
  threadgroup float* other = xch + ((sg ^ 1) * 16) * 32 + lane;
#define TWO_TILES(A, B, A2, B2, cbk, x, y) { \
    float t_[2][8]; \
    NT(role ? (A2) : (A), role ? (B2) : (B), cbk, t_); \
    _Pragma("unroll") for (int j = 0; j < 2; ++j) _Pragma("unroll") for (int e = 0; e < 8; ++e) mine[(j * 8 + e) * 32] = t_[j][e]; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    _Pragma("unroll") for (int j = 0; j < 2; ++j) _Pragma("unroll") for (int e = 0; e < 8; ++e) { \
      const float u_ = other[(j * 8 + e) * 32]; \
      x[j][e] = role ? u_ : t_[j][e]; y[j][e] = role ? t_[j][e] : u_; } \
    threadgroup_barrier(mem_flags::mem_threadgroup); }
#else
#define TWO_TILES(A, B, A2, B2, cbk, x, y) { NT(A, B, cbk, x); NT(A2, B2, cbk, y); }
#endif

#if KIND == 0
  device const T* Qp = q + off; device const T* Kp = k + off;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
  for (int cbk = 0; cbk < N; cbk += 32) {
    float s[2][8];
    NT(Qp, Kp, cbk, s);
    _Pragma("unroll") for (int r = 0; r < 2; ++r) {
      float bm = -INFINITY;
      _Pragma("unroll") for (int j = 0; j < 2; ++j) _Pragma("unroll") for (int c = 0; c < 4; ++c) {
        const bool ok = cbk + 16 * j + fn + c < N;
        s[j][r * 4 + c] = ok ? s[j][r * 4 + c] * sc : -INFINITY;
        bm = max(bm, s[j][r * 4 + c]);
      }
      const float mn = max(m[r], bm);
      float acc = (m[r] == -INFINITY) ? 0.0f : l[r] * fast::exp2(m[r] - mn);
      _Pragma("unroll") for (int j = 0; j < 2; ++j) _Pragma("unroll") for (int c = 0; c < 4; ++c)
        acc += (s[j][r * 4 + c] == -INFINITY) ? 0.0f : fast::exp2(s[j][r * 4 + c] - mn);
      m[r] = mn; l[r] = acc;
    }
  }
  _Pragma("unroll") for (int r = 0; r < 2; ++r) {
    float mm = max(m[r], simd_shuffle_xor(m[r], ushort(1)));
    mm = max(mm, simd_shuffle_xor(mm, ushort(8)));
    float ll = (m[r] == -INFINITY) ? 0.0f : l[r] * fast::exp2(m[r] - mm);
    ll += simd_shuffle_xor(ll, ushort(1));
    ll += simd_shuffle_xor(ll, ushort(8));
    const int row = base + fm + 8 * r;
    if (row < N && (lane & 9) == 0) out0[bh * ulong(N) + row] = mm + log2(ll);
  }
#elif KIND == 1
  device const T* Qp = q + off; device const T* Kp = k + off; device const T* Vp = v + off; device const T* dOp = dout + off;
  auto Dl = delta + bh * ulong(N);
  const float Lr[2] = {Lp[r0], Lp[r1]}, Dr[2] = {Dl[r0], Dl[r1]};
  float acc[NFW][8];
  _Pragma("unroll") for (int f = 0; f < NFW; ++f) _Pragma("unroll") for (int e = 0; e < 8; ++e) acc[f][e] = 0.0f;
  for (int cbk = 0; cbk < N; cbk += 32) {
    float s[2][8], dp[2][8];
    TWO_TILES(Qp, Kp, dOp, Vp, cbk, s, dp);
    _Pragma("unroll") for (int j = 0; j < 2; ++j) _Pragma("unroll") for (int r = 0; r < 2; ++r) _Pragma("unroll") for (int c = 0; c < 4; ++c) {
      const int e = r * 4 + c;
      const bool ok = cbk + 16 * j + fn + c < N;
      const float p = ok ? fast::exp2(s[j][e] * sc - Lr[r]) : 0.0f;
      s[j][e] = p * (dp[j][e] - Dr[r]);           // dS; scale applied at the end
    }
    NN(s, Kp, cbk, acc);
  }
  const float scale = scl[1];
  _Pragma("unroll") for (int r = 0; r < 2; ++r) {
    const int row = base + fm + 8 * r;
    if (row < N) {
      device T* op = out0 + off + ulong(row) * D + c0;
      _Pragma("unroll") for (int f = 0; f < NFW; ++f) {
        TV o; _Pragma("unroll") for (int c = 0; c < 4; ++c) o[c] = T(acc[f][r * 4 + c] * scale);
        *((device TV*)(op + f * 16 + fn)) = o;
      }
    }
  }
#elif KIND == 2
  device const T* Qp = q + off; device const T* Kp = k + off; device const T* Vp = v + off; device const T* dOp = dout + off;
  auto Dl = delta + bh * ulong(N);
  float aK[NFW][8], aV[NFW][8];
  _Pragma("unroll") for (int f = 0; f < NFW; ++f) _Pragma("unroll") for (int e = 0; e < 8; ++e) { aK[f][e] = 0.0f; aV[f][e] = 0.0f; }
  for (int cbk = 0; cbk < N; cbk += 32) {
    float st[2][8], dpt[2][8];
    TWO_TILES(Kp, Qp, Vp, dOp, cbk, st, dpt);   // S^T and dP^T: own key rows x query columns
    _Pragma("unroll") for (int j = 0; j < 2; ++j) {
      const int qc = cbk + 16 * j + fn;
      float4 Lc, Dc;
      _Pragma("unroll") for (int c = 0; c < 4; ++c) { const int qi = min(qc + c, N - 1); Lc[c] = Lp[qi]; Dc[c] = Dl[qi]; }
      _Pragma("unroll") for (int r = 0; r < 2; ++r) _Pragma("unroll") for (int c = 0; c < 4; ++c) {
        const int e = r * 4 + c;
        const float p = (qc + c < N) ? fast::exp2(st[j][e] * sc - Lc[c]) : 0.0f;
        st[j][e] = p;
        dpt[j][e] = p * (dpt[j][e] - Dc[c]);     // dS^T
      }
    }
    NN(st, dOp, cbk, aV);
    NN(dpt, Qp, cbk, aK);
  }
  const float scale = scl[1];
  _Pragma("unroll") for (int r = 0; r < 2; ++r) {
    const int row = base + fm + 8 * r;
    if (row < N) {
      device T* kp = out0 + off + ulong(row) * D + c0;
      device T* vp = out1 + off + ulong(row) * D + c0;
      _Pragma("unroll") for (int f = 0; f < NFW; ++f) {
        TV ok_, ov;
        _Pragma("unroll") for (int c = 0; c < 4; ++c) { ok_[c] = T(aK[f][r * 4 + c] * scale); ov[c] = T(aV[f][r * 4 + c]); }
        *((device TV*)(kp + f * 16 + fn)) = ok_;
        *((device TV*)(vp + f * 16 + fn)) = ov;
      }
    }
  }
#elif KIND == 3
  // Forward: O = softmax(S) V for own rows, plus L2 = log2-sum-exp2 (base 2, scaled) for the backward.
  device const T* Qp = q + off; device const T* Kp = k + off; device const T* Vp = v + off;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
  float acc[NFW][8];
  _Pragma("unroll") for (int f = 0; f < NFW; ++f) _Pragma("unroll") for (int e = 0; e < 8; ++e) acc[f][e] = 0.0f;
  for (int cbk = 0; cbk < N; cbk += 32) {
    float s[2][8];
    NT(Qp, Kp, cbk, s);
    _Pragma("unroll") for (int r = 0; r < 2; ++r) {
      float bm = -INFINITY;
      _Pragma("unroll") for (int j = 0; j < 2; ++j) _Pragma("unroll") for (int c = 0; c < 4; ++c) {
        const bool ok = cbk + 16 * j + fn + c < N;
        s[j][r * 4 + c] = ok ? s[j][r * 4 + c] * sc : -INFINITY;
        bm = max(bm, s[j][r * 4 + c]);
      }
      // The four lanes holding a row (lane bits 0 and 3) share one running max.
      bm = max(bm, simd_shuffle_xor(bm, ushort(1)));
      bm = max(bm, simd_shuffle_xor(bm, ushort(8)));
      const float mn = max(m[r], bm);
      const float factor = fast::exp2(m[r] - mn);   // 0 on the first block (m = -inf)
      float ls = 0.0f;
      _Pragma("unroll") for (int j = 0; j < 2; ++j) _Pragma("unroll") for (int c = 0; c < 4; ++c) {
        const float p = fast::exp2(s[j][r * 4 + c] - mn);
        s[j][r * 4 + c] = p;
        ls += p;
      }
      l[r] = l[r] * factor + ls;
      m[r] = mn;
      _Pragma("unroll") for (int f = 0; f < NFW; ++f) _Pragma("unroll") for (int c = 0; c < 4; ++c) acc[f][r * 4 + c] *= factor;
    }
    NN(s, Vp, cbk, acc);
  }
  _Pragma("unroll") for (int r = 0; r < 2; ++r) {
    float ll = l[r];
    ll += simd_shuffle_xor(ll, ushort(1));
    ll += simd_shuffle_xor(ll, ushort(8));
    const int row = base + fm + 8 * r;
    if (row < N) {
      if ((lane & 9) == 0) out1[bh * ulong(N) + row] = m[r] + log2(ll);
      const float inv = 1.0f / ll;
      device T* op = out0 + off + ulong(row) * D;
      _Pragma("unroll") for (int f = 0; f < NFW; ++f) {
        TV o; _Pragma("unroll") for (int c = 0; c < 4; ++c) o[c] = T(acc[f][r * 4 + c] * inv);
        *((device TV*)(op + f * 16 + fn)) = o;
      }
    }
  }
#endif
"""

_TYPE_NAMES = {mx.bfloat16: "bfloat16_t", mx.float16: "half"}
_INPUTS = {
    0: ["q", "k", "scl", "l2"],
    1: ["q", "k", "v", "dout", "scl", "l2", "delta"],
    2: ["q", "k", "v", "dout", "scl", "l2", "delta"],
    3: ["q", "k", "v", "scl", "l2"],
}
_kernels = {}


def _kernel(kind, dtype, head_dim, split, row_groups):
    """Compiles (once) the kernel for one KIND, dtype, head dim and layout."""
    key = (kind, dtype, head_dim, split, row_groups)
    if key not in _kernels:
        type_name = _TYPE_NAMES[dtype]
        source = (f"  using T = {type_name};\n  constexpr int D = {head_dim};\n"
                  f"#define KIND {kind}\n#define WN {split}\n"
                  f"#define RG {row_groups}\n" + _SOURCE)
        _kernels[key] = mx.fast.metal_kernel(
            name=f"tt_flash_bwd_k{kind}_{type_name}_d{head_dim}_s{split}"
            f"_g{row_groups}",
            input_names=_INPUTS[kind],
            output_names=["out0"] if kind < 2 else ["out0", "out1"],
            source=source,
            header=_HEADER,
            ensure_row_contiguous=True)
    return _kernels[key]


def _launch(kind,
            inputs,
            shape,
            split,
            output_shapes,
            output_dtypes,
            row_groups=ROW_GROUPS):
    """Runs one KIND over a (B, H, N, D) problem."""
    batch, heads, n, head_dim = shape
    rows_per_group = 16 * row_groups
    threads = 32 * row_groups * split
    return _kernel(kind, inputs[0].dtype, head_dim, split,
                   row_groups)(inputs=inputs,
                               grid=((n + rows_per_group - 1) //
                                     rows_per_group * threads, heads, batch),
                               threadgroup=(threads, 1, 1),
                               output_shapes=output_shapes,
                               output_dtypes=output_dtypes)


def row_logsumexp2(q, k, scale):
    """Base-2 log-sum-exp of the rows of ``S * scale * log2 e``, fp32."""
    scl = mx.array([scale * LOG2E, scale], mx.float32)
    dummy = mx.zeros((1,), mx.float32)
    return _launch(0, [q, k, scl, dummy], q.shape, 1, [q.shape[:3]],
                   [mx.float32])[0]


def flash_attention_fwd(q, k, v, scale, row_groups=ROW_GROUPS):
    """Returns ``(o, l2)``: attention output and base-2 row log-sum-exp."""
    scl = mx.array([scale * LOG2E, scale], mx.float32)
    dummy = mx.zeros((1,), mx.float32)
    return _launch(3, [q, k, v, scl, dummy], q.shape, 1, [q.shape, q.shape[:3]],
                   [q.dtype, mx.float32], row_groups)


def attention_dq(q, k, v, do, l2, delta, scale, split=2):
    """``dQ`` from the row log-sum-exp ``l2`` and ``delta = rowsum(dO * O)``."""
    scl = mx.array([scale * LOG2E, scale], mx.float32)
    return _launch(1, [q, k, v, do, scl, l2, delta], q.shape, split, [q.shape],
                   [q.dtype])[0]


def attention_dkdv(q, k, v, do, l2, delta, scale, split=2):
    """``(dK, dV)`` from the row log-sum-exp ``l2`` and ``delta``."""
    scl = mx.array([scale * LOG2E, scale], mx.float32)
    return _launch(2, [q, k, v, do, scl, l2, delta], q.shape, split,
                   [k.shape, v.shape], [k.dtype, v.dtype])


def flash_attention_bwd(q, k, v, o, do, scale, l2=None, split=2):
    """Returns ``(dq, dk, dv)`` of ``o = sdpa(q, k, v, scale)`` given ``do``.

    ``l2`` is the base-2 row log-sum-exp from ``row_logsumexp2`` or
    ``flash_attention_fwd``; it is recomputed when not given.
    """
    assert q.shape == k.shape == v.shape == do.shape, "no GQA / cross attention"
    assert q.shape[-1] % (32 *
                          split) == 0, "head dim must split into 16-col pairs"
    if l2 is None:
        l2 = row_logsumexp2(q, k, scale)
    delta = (do.astype(mx.float32) * o.astype(mx.float32)).sum(-1)
    dq = attention_dq(q, k, v, do, l2, delta, scale, split)
    dk, dv = attention_dkdv(q, k, v, do, l2, delta, scale, split)
    return dq, dk, dv


_sdpa_cache = {}


def scaled_dot_product_attention(q, k, v, scale):
    """``mx.fast.scaled_dot_product_attention`` with the flash backward."""
    if scale not in _sdpa_cache:

        @mx.custom_function
        def sdpa(q, k, v):
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)

        @sdpa.vjp
        def sdpa_vjp(primals, cotangents, output):
            return flash_attention_bwd(*primals, output, cotangents, scale)

        _sdpa_cache[scale] = sdpa
    return _sdpa_cache[scale](q, k, v)
