"""Independent check of the temb comparison (#18 (a)).

``temb_compare_m5.py`` saves summaries only, so this script does three
independent things:

1. re-derives the h200 side from ``temb.safetensors`` (RMS, max abs, first
   four values, dtype, shape) and checks it against the relayed ``temb.json``
   and the ``h200_*`` fields of ``temb_m5.json``;
2. checks that the ``flow_match`` and ``h200`` runs of ``temb_m5.json`` agree
   field for field and that every chunked summary satisfies the
   equal-sized-chunk identity ``mean(diff**2) = mean_chunks(rms_rel**2 *
   rms_h200**2)``;
3. recomputes the M5 vectors on the CPU from the checkpoint's bf16 weights
   (timestep embedding, the three modulation linears and ``norm_out.linear``)
   with the transformer's own timestep rule -- bf16 cast,  x1000 when
   max(timestep) <= 1 -- and compares them with the summaries. The CPU
   re-derivation is deliberately separate from mflux; it disagrees with
   mflux's GPU arithmetic only at fp32 rounding level, reported as such.

usage: verify_temb_cmp.py --h200 TEMB.safetensors --h200-json TEMB.json
    --m5-json temb_m5.json --weights diffusion_pytorch_model.safetensors
"""
import argparse
import json
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np

mx.set_default_device(mx.cpu)

TIMESTEP_DIM = 256
MOD_DIM = 3072
CHUNKS = {
    "temb": (),
    "double_stream_modulation_img": ("msa.shift", "msa.scale", "msa.gate",
                                     "mlp.shift", "mlp.scale", "mlp.gate"),
    "double_stream_modulation_txt": ("msa.shift", "msa.scale", "msa.gate",
                                     "mlp.shift", "mlp.scale", "mlp.gate"),
    "single_stream_modulation": ("shift", "scale", "gate"),
    "norm_out.linear": ("scale", "shift"),
}
H200_NAME = {"temb": "time_guidance_embed"}
WEIGHTS = {
    "temb": ("time_guidance_embed.timestep_embedder.linear_1.weight",
             "time_guidance_embed.timestep_embedder.linear_2.weight"),
    "double_stream_modulation_img": ("double_stream_modulation_img.linear"
                                     ".weight",),
    "double_stream_modulation_txt": ("double_stream_modulation_txt.linear"
                                     ".weight",),
    "single_stream_modulation": ("single_stream_modulation.linear.weight",),
    "norm_out.linear": ("norm_out.linear.weight",),
}


def to_np(array):
    """float64 numpy copy, flattened (the comparison's own conversion)."""
    return np.asarray(array.astype(mx.float32), dtype=np.float64).reshape(-1)


def bf16(values):
    """float32 array rounded to bfloat16, as MLX stores and multiplies it."""
    bits = np.asarray(values, np.float32).view(np.uint32).astype(np.uint32)
    bits = ((bits + 0x8000 + ((bits >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return bits.view(np.float32)


def load_bf16(path, names):
    """float32 numpy tensors ``names`` of a safetensors file, read in place."""
    with open(path, "rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size))
        out = {}
        for name in names:
            meta = header[name]
            assert meta["dtype"] == "BF16", meta["dtype"]
            begin, end = meta["data_offsets"]
            handle.seek(8 + header_size + begin)
            word = np.frombuffer(handle.read(end - begin), dtype="<u2")
            out[name] = (word.astype(np.uint32) << 16).view(np.float32).reshape(
                meta["shape"])
    return out


def stats(vector):
    """RMS and max abs of a vector."""
    return float(np.sqrt(np.mean(vector**2))), float(np.max(np.abs(vector)))


def summary(m5, h200, split):
    """``compare`` + ``compare_split`` of temb_compare_m5.py, in float64."""

    def one(m, h):
        diff = m - h
        return {
            "rms_rel": float(np.sqrt(np.mean(diff**2) / np.mean(h**2))),
            "max_abs": float(np.max(np.abs(diff))),
            "rms_h200": float(np.sqrt(np.mean(h**2))),
            "rms_m5": float(np.sqrt(np.mean(m**2)))
        }

    out = {"all": one(m5, h200)}
    if not split:
        return out
    width = m5.size // len(split)
    for i, part in enumerate(split):
        out[part] = one(m5[i * width:(i + 1) * width],
                        h200[i * width:(i + 1) * width])
    return out


def timestep_embedding(timestep, dim=TIMESTEP_DIM):
    """mflux's sine/cosine embedding (sin then cos, flipped)."""
    half = dim // 2
    freqs = np.exp(-np.log(10000.0) * np.arange(half, dtype=np.float32) / half)
    args = np.asarray(timestep, np.float32)[:, None] * freqs[None, :]
    emb = np.concatenate([np.sin(args), np.cos(args)], axis=1)
    return np.concatenate([emb[:, half:], emb[:, :half]], axis=1)


def silu(values):
    """SiLU in float32."""
    return values / (1 + np.exp(-values))


def linear(values, weight):
    """``values @ weight.T`` in float32."""
    return values @ weight.T


def recompute_m5(passed, weights):
    """M5 vectors per module for one recorded ``timestep_passed`` value.

    Follows the transformer: bf16 timestep, x1000 when max <= 1, then
    ``temb.astype(ModelConfig.precision)`` before the modulation linears and
    ``norm_out``, so those four outputs are bf16-quantised.
    """
    timestep = bf16(np.float32(passed))
    timestep = bf16(timestep * np.float32(1000.0 if timestep <= 1.0 else 1.0))
    first, second = (weights[name] for name in WEIGHTS["temb"])
    temb = linear(silu(linear(timestep_embedding(np.array([timestep])), first)),
                  second)[0]
    mod_input = bf16(temb)
    out = {"temb": temb, "in_timestep": float(timestep)}
    for name in CHUNKS:
        if name == "temb":
            continue
        out[name] = bf16(
            linear(bf16(silu(mod_input)), weights[WEIGHTS[name][0]]))
    return out


def check_aggregate(recorded, split):
    """Chunked and whole-vector summaries agree on mean(diff**2)."""
    if not split:
        return
    chunks = [recorded["all"]] + [recorded[part] for part in split]
    diff_mean = [c["rms_rel"]**2 * c["rms_h200"]**2 for c in chunks]
    assert abs(np.mean(diff_mean[1:]) - diff_mean[0]) <= 1e-9 * diff_mean[0]
    chunk_rms = [c["rms_h200"] for c in chunks[1:]]
    whole = recorded["all"]["rms_h200"]
    assert abs(np.sqrt(np.mean(np.square(chunk_rms))) - whole) <= 1e-9 * whole


def compare_to_summary(m5, recorded, split):
    """Disagreement of the CPU vectors with the recorded summary.

    Returns ``(max |rms_rel diff|, max |max_abs diff|, max |rms_m5 diff| /
    rms_m5)``. The four bf16-quantised outputs can differ by one bf16 ulp per
    element where the CPU and GPU fp32 sums fall on opposite sides of a bf16
    rounding tie, so ``max_abs`` is checked in absolute value and ``rms_m5``
    relatively.
    """
    mine = summary(m5, recorded["_h200"], split)
    worst = [0.0, 0.0, 0.0]
    for part, entry in mine.items():
        worst[0] = max(worst[0],
                       abs(entry["rms_rel"] - recorded[part]["rms_rel"]))
        worst[1] = max(worst[1],
                       abs(entry["max_abs"] - recorded[part]["max_abs"]))
        worst[2] = max(
            worst[2],
            abs(entry["rms_m5"] - recorded[part]["rms_m5"]) /
            max(recorded[part]["rms_m5"], 1e-12))
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--h200", type=Path, required=True)
    parser.add_argument("--h200-json", type=Path, required=True)
    parser.add_argument("--m5-json", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    relayed = json.loads(args.h200_json.read_text())
    result = json.loads(args.m5_json.read_text())

    tensors = {
        name: to_np(value) for name, value in mx.load(str(args.h200)).items()
    }
    assert set(tensors) == set(relayed["tensors"]), "tensor names differ"
    for name, vector in tensors.items():
        entry = relayed["tensors"][name]
        rms = stats(vector)[0]
        assert abs(rms - entry["rms"]) <= 1e-6 * max(entry["rms"], 1.0), name
        assert np.array_equal(vector[:4], np.float64(entry["first4"])), name
        assert list(entry["shape"]) == ([1] if vector.size == 1 else
                                        [1, vector.size]), name
    weights = load_bf16(args.weights,
                        [name for names in WEIGHTS.values() for name in names])

    worst_cpu = [0.0, 0.0, 0.0]
    for step, data in result["steps"].items():
        h200 = {
            name.split(".", 1)[1]: tensor
            for name, tensor in tensors.items()
            if name.startswith(step + ".")
        }
        assert data["h200_timestep_arg"] == relayed["scalars"][step][
            "timestep_arg"], step
        assert data["h200_in_timestep"] == h200["time_guidance_embed"
                                                ".in_timestep"][0], step
        scale = h200["norm_out.linear.out"][:MOD_DIM]
        assert abs(data["h200_norm_out_rms_1_plus_scale"] -
                   float(np.sqrt(np.mean((1 + scale)**2)))) <= 1e-9, step
        for name, split in CHUNKS.items():
            reference = stats(h200[H200_NAME.get(name, name) + ".out"])[0]
            recorded = data["runs"]["h200"][name]
            rms_h200 = recorded["all"]["rms_h200"] if split else recorded[
                "rms_h200"]
            assert abs(rms_h200 - reference) <= 1e-9 * max(reference, 1.0)
        flow, exact = data["runs"]["flow_match"], data["runs"]["h200"]
        assert flow["in_timestep"] == exact["in_timestep"], step
        for name, split in CHUNKS.items():
            base = exact[name] if split else {"all": exact[name]}
            other = flow[name] if split else {"all": flow[name]}
            check_aggregate(base, split)
            for part in ("all",) + split:
                assert base[part] == other[part], (step, name, part)
        h200_temb = h200["time_guidance_embed.out"]
        for run in ("linear", "flow_match", "h200"):
            vectors = recompute_m5(data["runs"][run]["timestep_passed"],
                                   weights)
            assert abs(vectors["in_timestep"] -
                       data["runs"][run]["in_timestep"]) <= 1e-6, (step, run)
            for name, split in CHUNKS.items():
                reference = h200[H200_NAME.get(name, name) + ".out"]
                recorded = {"_h200": reference}
                recorded.update(data["runs"][run][name]
                                if split else {"all": data["runs"][run][name]})
                worst_cpu = [
                    max(a, b) for a, b in zip(
                        worst_cpu,
                        compare_to_summary(vectors[name], recorded, split))
                ]
            cpu_rms_rel = summary(vectors["temb"], h200_temb,
                                  ())["all"]["rms_rel"]
            print(f"{step} {run}: CPU temb rms_rel {cpu_rms_rel:.4f} "
                  f"(recorded {data['runs'][run]['temb']['rms_rel']:.4f})")
    rms_rel_diff, max_abs_diff, rms_m5_diff = worst_cpu
    assert rms_rel_diff <= 3e-3, rms_rel_diff
    assert max_abs_diff <= 1.0, max_abs_diff
    assert rms_m5_diff <= 3e-3, rms_m5_diff
    print(f"PASS h200 re-derived; summaries consistent; CPU re-derivation "
          f"agrees with the recorded summaries (max |drms_rel| "
          f"{rms_rel_diff:.1e}, |dmax_abs| {max_abs_diff:.2g} = bf16 ulps, "
          f"|drms_m5| {rms_m5_diff:.1e})")


if __name__ == "__main__":
    main()
