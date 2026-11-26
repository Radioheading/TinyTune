// TinyTune poster, 48 x 36 in landscape. Every number is traced in SOURCES.md.

#let ink = rgb("#1d2733")
#let muted = rgb("#5b6673")
#let accent = rgb("#1f5fa8")
#let accent2 = rgb("#c2552d")
#let panel-fill = rgb("#f3f5f8")
#let rule = rgb("#c9d0d8")

#set page(width: 48in, height: 36in, margin: (x: 0.9in, y: 0.8in), fill: white)
#set text(font: "DejaVu Sans", size: 20pt, fill: ink)
#set par(leading: 0.55em, justify: false)
#set list(indent: 0.4em, body-indent: 0.45em, spacing: 0.6em)
#set table(stroke: (x, y) => (bottom: 0.8pt + rule), inset: (x: 0.35em, y: 0.32em))

#let src(body) = text(size: 15pt, fill: muted, body)
#let est = text(fill: accent2, weight: "bold", [est.])
#let hl(body) = text(fill: accent, weight: "bold", body)

#let panel(title, body) = block(
  width: 100%, fill: panel-fill, radius: 10pt, inset: 0.33in, breakable: false,
  [
    #text(size: 31pt, weight: "bold", fill: accent, title)
    #v(-0.2em)
    #line(length: 100%, stroke: 2pt + accent)
    #v(0.1em)
    #body
  ],
)

#let sub(title) = text(size: 25pt, weight: "bold", title)

#let stat(big, small) = block(
  width: 100%, height: 100%, fill: accent, radius: 12pt, inset: (x: 0.35in, y: 0.2in),
  align(center + horizon, [
    #text(size: 54pt, weight: "bold", fill: white, big)
    #v(-0.2em)
    #text(size: 22pt, fill: white, small)
  ]),
)

// ---------------------------------------------------------------- header
#grid(
  columns: (1fr, auto),
  align: (left + horizon, right + horizon),
  [
    #text(size: 68pt, weight: "bold")[TinyTune: Low-Bit LoRA Fine-Tuning of a Diffusion Model]
    #v(-0.75em)
    #text(size: 68pt, weight: "bold")[on an Apple M5 Max, Sharing the GPU with a Local LLM]
    #v(-0.55em)
    #text(size: 30pt, weight: "bold")[24 GB mode: LLM + training fit (separate config)]
    #v(-0.35em)
    #text(size: 26pt, fill: muted)[[Authors] · MIT 6.5940 TinyML final project · poster draft]
  ],
  text(size: 24pt, fill: muted, align(right)[
    Measured unless marked #est \
    $n$ = runs / repetitions per cell \
    Criteria fixed before data
  ]),
)
#v(0.1in)

// ---------------------------------------------------------------- result strip
#grid(
  columns: (1fr, 1.25fr, 1.35fr),
  rows: 2.2in,
  column-gutter: 0.35in,
  stat([1.70×], [faster 500-step LoRA training than a strong mflux bf16
    baseline (2 runs per arm); quality on par (pre-registered test)]),
  stat([14×], [faster LLM first token while training, vs whole-step yield:
    warm request at 10% of a step, 48 GB (3 runs per cell, same session)]),
  stat([1.52×], [faster whole agent workflow than the strong mflux baseline
    running in parallel (M5, 48 GB; 1.43× vs serial; 2 runs per arm, interleaved)]),
)
#v(0.18in)

// ---------------------------------------------------------------- body
#grid(
  columns: (1fr, 1fr, 1.08fr, 1.08fr, 1fr),
  column-gutter: 0.3in,

  // ============ column 1: problem & setup
  [
    #panel([Problem], [
      Fine-tune a 4B-parameter text-to-image model on a laptop-class GPU
      while the same machine serves a local LLM.
      - *Motivation (fill the gaps):* your LLM idles while you read and
        reply (median pause 136 s across 2,653 real turns). Training starts
        with the agent and yields per block into those gaps. The LLM always
        has priority; training never takes its time. Busy share in the v6
        serial arm (Q): *34%* including scripted 30 s pauses, *65%* without
        (2 runs; the pauses are shorter than real user pauses).
      - *Speed:* LoRA training that *trains natively in int8 (W8A8G8)*,
        plus fused non-GEMM kernels, against a strong mflux baseline (bf16
        linears and bf16 attention, same encoder offloading).
      - *Quality:* DreamBooth 512² quality within noise of bf16
        (int8 train + int8 inference vs bf16 train + bf16 inference).
      - *Sharing:* when a user asks the LLM something mid-training, how fast
        it answers, first at 48 GB, then under a 24 GB memory budget.
    ])
    #v(0.18in)
    #panel([Setup], [
      - *Hardware:* Apple M5 Max, 48 GB unified memory (all speed and
        preemption numbers).
      - *Model:* FLUX.2-klein-base-4B via MLX / mflux; DreamBooth LoRA,
        512², 500 steps; LoRA rank 16 on 60 layers, sigma grid 290. mflux
        and ours both offload the text encoder (and VAE) after prompt
        encoding.
      - *LLM:* Splash 1.7.2 serving Qwen3.8-27B-4bit; prompt ≈ 3.55k
        tokens, 96 output tokens.
      - *Quality at scale:* NVIDIA H200 running a PyTorch fake-quant replica
        of the M5 int8 numerics (single format definition shared by both).
        5 DreamBooth subjects (dog, cat, dog6, can, clock); each run =
        25 prompts × 4 inference seeds = 100 images.
    ])
    #v(0.18in)
    #panel([Metrics], [
      - *DINO* (dinov2-base CLS), *CLIP-I* (ViT-B/16): cosine to the
        subject's real training images.
      - *CLIP-T*: image–prompt cosine (identifier removed).
      - *Lost image:* per-image DINO < 0.3 (subject not rendered).
      - *TTFT:* request sent → first content token. Cold = new prefix,
        warm = follow-up in the same session.
    ])
    #v(0.18in)
    #panel([Negative results], [
      - *Stochastic rounding of dY:* failed the original Gate 1 like naive;
        the loss gap is from the forward pass (forward-only int8 +0.0020 =
        W8A8G8 +0.0020, 3 seeds).
      - *SmoothQuant (α = 0.5):* loss gap +0.0020 → +0.0016; target ≤ +0.0007
        not met, stopped.
      - *Group-wise K scales:* g ≤ 256 slower than bf16 on M5 (0.41–0.80×,
        forward GEMM incl. quantization).
      - *7-GEMM flash-attention backward (K1):* parity with MLX
        (1.00–1.01×), not used; the fused S·dP backward above is a
        different kernel.
      - *Both resident at once does not fit* (LLM ≥ 17.67 GiB, 15.1 left)
        → switch per request.
      - *Training during decode:* normalized rates sum ≈ 1.05.
        *ANE prefill offload:* cold TTFT 9% slower.
      - *SIGSTOP* beats our yield at 48 GB (ours 0.70–0.95×) but frees no
        memory: 94 / 325 samples over 24 GB.
    ])
  ],

  // ============ column 2: method
  [
    #panel([Method 1 · Trains natively in int8 (W8A8G8)], [
      Only the frozen base linears inside the transformer blocks (100 GEMMs)
      run in int8; embedders, modulation, final norm / projection and the
      LoRA branch stay bf16.
      #v(0.1em)
      #table(
        columns: (auto, 1fr),
        [*Weight*], [int8, one scale per output channel (offline)],
        [*Activation*], [int8, one scale per token (on the fly)],
        [*Forward*], [$y = (x_q W_q^top)_"int32" dot s_x s_w + b$],
        [*Backward*], [$g = d Y dot s_w$, int8 per token; \ $d X = (g_q W_q)_"int32" dot s_g$],
        [*LoRA*], [sees unquantized bf16 $x$ and $d Y$],
      )
      Symmetric, round-to-nearest-even. Base weights are frozen: no weight
      gradient. *Memory:* peak 19.9 GB (S) → 17.3 GB (+ kernel fusion) →
      13.7 GB (+ int8); swap never grows.
    ])
    #v(0.18in)
    #panel([Method 2 · Fused non-GEMM kernels], [
      - *Fused element-wise ops*, fwd + bwd: SwiGLU and q/k norm + RoPE
        (each within 1 bf16 ulp of an fp32 reference), LayerNorm +
        modulation, gated residual.
      - *Linear glue* folded into the int8 kernels; single-stream projection
        unpacked in place; LoRA backward reuses its hidden state —
        bit-identical to the unfused path.
      - *Fused attention backward:* one kernel computes S = QKᵀ and
        dP = dO Vᵀ on a shared tile; dV / dK / dQ by matmul. An increment
        on F: *1.056×* whole run (steady 1.067×; F O O F, 2 runs per arm),
        not accumulated into 1.70×.
      - Otherwise attention stays MLX SDPA in bf16, as in the baseline S.
    ])
    #v(0.18in)
    #panel([Method 3 · Block-granular preemption for the LLM], [
      - *Block-granular yield (P2):* the trainer checks for a pending request
        after every transformer block, drops the base weights while
        yielded and reloads them on resume.
      - *Partial release (P3):* on release Splash keeps its first 8.5 GiB
        resident and pre-reads the next chunk while restoring.
      - *int8 helps twice:* lower trainer peak memory is what frees the
        8.5 GiB for the LLM to keep.
      - *Budget:* both processes' footprint ≤ 22.355 GiB, sampled every
        0.25 s; one sample over rejects the configuration.
      #v(0.2em)
      #sub[Request mid-step (schematic; segments not to scale)]
      #v(0.1em)
      #let seg(w, c, t) = box(width: w, height: 0.65in, fill: c, inset: 6pt,
        align(center + horizon, text(size: 18pt, fill: white, t)))
      #let lane(label, segs) = grid(columns: (1.5in, 1fr), align: horizon,
        text(size: 20pt, weight: "bold", label), stack(dir: ltr, ..segs))
      #lane([naive B], (
        seg(30%, muted, [finish step]),
        seg(42%, accent2, [restore all LLM weights]),
        seg(28%, accent, [prefill]),
      ))
      #v(0.1in)
      #lane([ours g3], (
        seg(9%, muted, [block]),
        seg(20%, accent2, [restore]),
        seg(28%, accent, [prefill]),
      ))
      #src[Bar length = cold TTFT p50, request at 10% of a step:
        B 6.38 s (n0, 3 runs), g3 3.63 s (6 runs). The split inside a bar is not measured.]
    ])
  ],

  // ============ column 3: results (training)
  [
    #panel([Result 1 · Training speed (M5, 500-step wall-clock)], [
      #let bar(label, secs, c, note) = grid(
        columns: (3.0in, 1fr), align: (left + horizon, left + horizon),
        text(size: 20pt, weight: "bold", label),
        stack(dir: ltr, spacing: 0.15in,
          box(width: secs / 438.7 * 68%, height: 0.55in, fill: c, radius: 4pt,
            align(right + horizon, pad(right: 8pt,
              text(size: 18pt, fill: white, weight: "bold")[#secs s]))),
          align(horizon, text(size: 20pt, note))))
      #bar([S · mflux bf16], 438.7, muted, [baseline])
      #v(0.08in)
      #bar([J · + kernel fusion], 357.4, accent2, [*1.228×* vs S])
      #v(0.08in)
      #bar([F · + int8 (ours)], 258.2, accent, [*1.384×* vs J])
      #v(0.1in)
      #table(
        columns: (1fr, auto, auto, auto),
        align: (left, center, center, center),
        [], [*measured*], [*equal clock* #est], [*quality*],
        [S / F: fusion → int8], [*1.699×*], [1.740×], [—],
        [S / J: kernel fusion], [1.228×], [1.252×], [—],
        [J / F: int8 + glue], [1.384×], [1.390×], [—],
        [F / O: attn bwd, extra], [*1.056×*], [1.076×], [*same quality*],
      )
      #src[Bars: mean 500-step wall-clock, 2 runs per arm (seeds 0 / 1), one
        S J F F J S session; paired S / F 1.709× / 1.689×; S 1220.5 / F 1192.0
        MHz (2.4% apart); equal-clock 1.740× is an estimate. All arms: 60 LoRA
        layers, sigma grid 290, no gradient checkpointing, text encoder and
        VAE offloaded after prompt encoding, bf16 attention. S = mflux with
        bf16 linears; J = S + element-wise fusion; F = J + int8, our final
        configuration. Goal was ≥ 1.2×.]
      - *Attention backward is an increment on F*, not accumulated into
        1.699×: F / O 1.056× whole run, 1.067× steady (F O O F, 2 runs per
        arm). Quality: reduced set, 3+3 paired seeds × 25 images (CLIP
        ViT-B/16), O − F lost-rate −8.0 pp, 95% CI upper bound 0 pp < 5 pp
        (no degradation). One F outlier run (can s7, 11/25 lost) drives the
        difference; without it −1.6 pp.
      - An earlier S I F C C F I S session (1.676×) is a retest in the
        report's appendix, not the headline.
      - Against mflux's default numerics (fp32 GEMM, fp32 attention),
        F's configuration (C′, separate session) is 2.056× faster.
    ])
    #v(0.18in)
    #panel([Result 2 · Training quality (H200 emulation)], [
      *Verdict — Gate 1′ (pre-registered): pass.* Per-run lost-image rate,
      int8 − bf16 paired by seed, can seeds 5–24 + clock seeds 3–22
      (40 runs per arm, none dropped or rerun):
      #align(center, text(size: 34pt, weight: "bold")[−1.0 pp [−2.25, +0.15]])
      Pass = upper bound < 5 pp. This bound only rules out large gaps
      (one severe failure ≈ 13–20 pp).
      #image("fig/gate1p_paired.png", width: 100%)
      #src[Lost images per run, paired by seed. Severe runs bf16 vs int8:
        can 5/20 vs 4/20, clock 3/20 vs 3/20 — bf16 fails this way too.]
    ])
  ],

  // ============ column 4: results (inference + preemption)
  [
    #panel([Result 3 · int8 inference (M5, 1024²)], [
      #table(
        columns: (1fr, auto, auto),
        align: (left, center, center),
        [], [*vs mflux bf16*], [*vs mflux 8-bit*],
        [1024² speed], [*1.50×*], [*1.67×*],
        [512² speed], [1.48×], [1.82×],
        [1024² image edit], [*1.43×*], [—],
      )
      #src[End-to-end per image, 28 steps, A Q O O Q A, 2 images (1024²) / 3
        images (512²) per segment; edit (reference image, 2304 tokens):
        A O O A + O A A O, 4 images per arm. Our arm O = int8 + fused +
        bf16 attention; A = mflux bf16 as shipped.]
      #v(0.1em)
      #grid(columns: (1fr, 0.62fr), column-gutter: 0.2in, [
        *Quality (pre-registered): on par with bf16.* 32 prompts, seed 0,
        paired bootstrap 95% CI:
        - CLIP-T, O − bf16: +0.0009 [−0.0004, +0.0024]; not worse (lower
          bound > −0.005).
        - Fidelity to bf16 not worse than mflux 8-bit (Q − O gap): CLIP-I
          −0.0018 [−0.0050, +0.0015], DINO −0.0143 [−0.0348, +0.0010];
          margins 0.0066 / 0.0212.
        #src[Right: A / Q / O, prompts chosen after the verdict as the
          lowest-fidelity cases plus a text sign — worst cases, not typical.]
      ], image("fig/infer_montage.png", width: 100%))
    ])
    #v(0.18in)
    #panel([Result 4 · 24 GB mode: LLM + training fit (M5)], [
      Separate elastic-memory configuration, not the 48 GB workflow runs.
      Memory is switched per request, not both resident at once.
      TTFT speed-up of ours (g3) over naive B (whole-step yield + full
      LLM release), p50; request arrives at x% of a training step.
      #table(
        columns: (auto, 1fr, 1fr, 1fr, 1fr),
        align: (left, center, center, center, center),
        [], [*10%*], [*40%*], [*70%*], [*95%*],
        [Cold], [*1.71×*], [1.58×], [1.47×], [*1.38×*],
        [Warm], [*3.34×*], [2.96×], [2.60×], [*2.30×*],
        [TTFT g3 (s)], [3.63 / 1.15], [3.68 / 1.16], [3.66 / 1.17], [3.65 / 1.17],
        [TTFT B, n0 (s)], [6.38 / 3.83], [5.90 / 3.37], [5.42 / 2.98], [5.07 / 2.60],
      )
      #src[TTFT rows: cold / warm. Ratios: 6 runs per cell for g3 and for B
        (two sessions, 3 + 3); B row shows its first session (3 per cell).
        B's TTFT falls with later arrival; ours does not.]
      - *Memory:* 0 / 1174 samples over budget; peak 21.72 GiB of 22.355.
      - *Ablation* (cold / warm, vs B, 3 runs per cell): keep 3.5 GiB only
        1.17–1.21× / 1.22–1.34×; + block yield 1.18–1.47× / 1.40–2.02×;
        int8 + keep 8.5, no block yield 1.25–1.35× / 1.94–2.04×.
      - *Elastic memory* (on top of g3, separate session): while the user
        is idle the trainer takes a larger memory tier, 1.30× faster per
        step with the same kernels (2 pairs, 50 steps each). A typing signal
        2 s before the request: cold TTFT 2.46 s vs 3.50 s for g3 (3 runs
        each; without it 4.47 s, slower); 0 / 2746 samples over budget.
      - *48 GB, no budget* (3 runs per cell): block yield vs whole-step yield
        0.97–1.46× cold, 1.01–14.1× warm; vs no yielding 1.71–1.79× / 1.49–2.30×.
      #src[GPU clock is not locked: g3 runs ≈ 26% higher than B; ratios are
        not frequency-corrected (real deployment). 48 GB, at 10% cold / hot:
        ours 986 / 1023 vs whole-step 1051 / 1114 MHz; not corrected.]
    ])

  ],

  // ============ column 5: images, takeaways, negatives
  [
    #panel([Result 2 (cont.) · Samples and mean metrics], [
      #align(center, image("fig/montage.png", width: 100%))
      #src[5 subjects × {base, bf16, int8}; train seed 0, prompts 0 / 5 / 10,
        inference seed 0 — rule fixed before viewing.]
      #v(0.1em)
      *Mean metrics, int8 − bf16 (descriptive):* all 15 Δ within ±0.03;
      13 / 15 paired-t CIs contain 0, the other two favour int8.
      #align(center, image("fig/quality_delta.png", width: 100%))
      #src[Runs per arm: dog / cat / dog6 3, can 25, clock 23 (h200);
        M5-trained dog LoRAs 2 seeds (orange).]
    ])
    #v(0.18in)
    #panel([Takeaways], [
      + On an M5 Max, fused kernels and int8 base GEMMs train a DreamBooth
        LoRA *1.70×* faster end to end than a strong mflux bf16 baseline
        (kernel fusion 1.23×, then int8 1.38× on top); peak memory
        19.9 → 17.3 → 13.7 GB.
      + The whole agent workflow is *1.52×* faster than the strong mflux
        baseline running in parallel (*1.43×* vs serial), on 48 GB.
      + Quality is *non-inferior* to bf16 under the pre-registered per-run
        test; int8 inference is *on par* with bf16 on 32 prompts.
      + In a separate *24 GB elastic-memory mode*, switching memory per
        request with block-granular yield fits LLM + training (0 / 1174
        samples over), and the LLM's first token arrives *1.38–3.34×*
        sooner (cold to warm).
    ])
    #v(0.18in)
    #panel([Limitations], [
      - One machine; speed from 2 runs per arm, no CI. A first
        S I F F I S session (1.605×) was discarded: CPU rendering overlapped it.
      - Workflow: 2 runs per arm on 48 GB, no memory cap, one replayed
        38-call conversation. The baseline's summed process peak was
        54.8 GiB > 48 GB (memory pressure), so part of the gap is not compute.
      - The original criterion (Gate 1, 15 clusters) *failed* on DINO /
        CLIP-I, driven by one run; Gate 1′ was fixed before the new seeds.
      - M5-trained LoRAs: dog × 2 seeds only.
      - Inference quality: 1 seed; CLIP / DINO miss text spelling and fine
        texture.
    ])
  ],
)
