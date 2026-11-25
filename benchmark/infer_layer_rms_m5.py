"""Per-layer int8 error of M5 inference, aligned to the h200 table (#18).

Same setting as ``benchmark/infer_layer_rms.py`` (h200, PI4 09:1x): klein
base 4B, 512^2, ``a dog in the snow``, seed 0, first denoising step, no CFG
(one transformer call). For every one of the 100 block base linears,
RMS(y_q - y_bf16) / RMS(y_bf16):
  isolated_infer   ``Int8BaseLinear`` (inference arm O) on the layer's own
                   input from the bf16 run,
  isolated_train   the training forward (``FusedLoRAInt8Linear`` kernel
                   ``_lora_int8_linear``, LoRA zero) on the same input,
  kernel_vs_ref    RMS(Int8BaseLinear - fp64 ``quant.linear_forward``) /
                   RMS(reference) on ``--ref-rows`` evenly spaced rows of the
                   same input, i.e. kernel bugs rather than rounding,
  cumulative       the layer output inside O (all int8 + fusions + bf16
                   attention) against the bf16 run; for the single-stream
                   linears also over text and image rows separately.
The transformer tail (input and output of ``norm_out``, output of
``proj_out``) gets the same cumulative error and the RMS of the reference.
Also lists every module whose class differs between A and O, and the
transformer output error of O and of int8 linears without fusions.

Example: python benchmark/infer_layer_rms_m5.py --out m5_layer_rms_512.json
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.flux2.latent_creator.flux2_latent_creator import (
    Flux2LatentCreator,)
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
from mlx import nn
from mlx.utils import tree_map_with_path

from tinytune import lora
from tinytune import quant

LORA_RANK = 16


class _Recorder(nn.Module):
    """Wraps a module and keeps its last first input and output."""

    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        self.x = self.y = None

    def __call__(self, x, *args):
        y = self.linear(x, *args)
        self.x, self.y = x, y
        return y


def rms_ratio(out, ref):
    """RMS(out - ref) / RMS(ref) in fp64."""
    out = np.asarray(out, dtype=np.float64).reshape(-1)
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    return float(np.sqrt(((out - ref)**2).mean() / (ref**2).mean()))


def to_np(a):
    """fp32 numpy copy of an MLX array, flattened to 2-D."""
    return np.array(a.astype(mx.float32)).reshape(-1, a.shape[-1])


def module_classes(transformer):
    """{path: class name} of every module of the transformer."""
    return {path: type(m).__name__ for path, m in transformer.named_modules()}


class Probe:
    """bf16 klein, its 100 block base linears and one step's inputs."""

    def __init__(self, args):
        self.flux = Flux2Klein(model_config=ModelConfig.flux2_klein_base_4b())
        self.transformer = self.flux.transformer
        tr = self.transformer
        self.blocks = [(root, i, b)
                       for root in lora.BLOCK_ROOTS
                       for i, b in enumerate(getattr(tr, root))]
        self.stock = [b.leaf_modules() for _, _, b in self.blocks]
        self.table = lora.base_linear_table(len(tr.transformer_blocks),
                                            len(tr.single_transformer_blocks))
        config = Config(model_config=self.flux.model_config,
                        num_inference_steps=args.steps,
                        height=args.size,
                        width=args.size,
                        guidance=1.0,
                        scheduler=args.scheduler)
        pe, ti, _, _ = self.flux._encode_prompt_pair(  # pylint: disable=protected-access
            prompt=args.prompt,
            negative_prompt=None,
            guidance=1.0)
        latents, ids, _, _ = Flux2LatentCreator.prepare_packed_latents(
            seed=args.seed, height=args.size, width=args.size, batch_size=1)
        self.inputs = {
            "hidden_states": latents,
            "encoder_hidden_states": pe,
            "timestep": config.scheduler.timesteps[args.step],
            "img_ids": ids,
            "txt_ids": ti,
            "guidance": None,
        }
        mx.eval(self.flux.parameters())

    def set_arm(self, ours):
        """Stock linears and stock attention, or O's fusions."""
        for (_, _, block), tree in zip(self.blocks, self.stock):
            block.update_modules(tree)
        lora.set_fused_single_attention(self.transformer,
                                        "unpack" if ours else None)
        lora.set_fused_double_blocks(self.transformer, ours)
        lora.set_fused_norm_mod(self.transformer, ours)
        lora.set_bf16_attention(self.transformer, ours)

    def record(self):
        """Wrap every base linear; returns {diffusers name: recorder}."""
        found = {}

        def wrap(root, i, path, module):
            key = (root, i, path)
            if not isinstance(module, nn.Module) or key not in self.table:
                return module
            found[self.table[key][1]] = _Recorder(module)
            return found[self.table[key][1]]

        for root, i, block in self.blocks:
            block.update_modules(
                tree_map_with_path(lambda p, m, r=root, i=i: wrap(r, i, p, m),
                                   block.leaf_modules(),
                                   is_leaf=lambda m: isinstance(m, nn.Module)))
        assert len(found) == len(self.table), len(found)
        return found

    def record_tail(self):
        """Wrap ``norm_out`` and ``proj_out``; returns their recorders."""
        tr = self.transformer
        tr.norm_out, tr.proj_out = _Recorder(tr.norm_out), _Recorder(
            tr.proj_out)
        return tr.norm_out, tr.proj_out

    def unwrap_tail(self):
        """Undo ``record_tail``."""
        tr = self.transformer
        tr.norm_out, tr.proj_out = tr.norm_out.linear, tr.proj_out.linear

    def run(self):
        """Transformer output on the step's inputs, evaluated."""
        out = self.transformer(**self.inputs)
        mx.eval(out)
        return out


def isolated(stock, x, y, ref_rows):
    """Isolated errors of one stock linear on its recorded input."""
    int8 = lora.Int8BaseLinear(stock)
    k = x.shape[-1]
    x2 = x.reshape(-1, k)
    zeros_a = mx.zeros((k, LORA_RANK), dtype=mx.bfloat16)
    zeros_b = mx.zeros((LORA_RANK, int8.out_dims), dtype=mx.bfloat16)
    train = lora._lora_int8_linear(False, False, 1.0, False)(  # pylint: disable=protected-access
        x2, zeros_a, zeros_b, int8.w_q, int8.s_w, int8.inv_s, int8.seed())
    infer = int8(x)
    if int8.bias is not None:
        train = train + int8.bias.astype(train.dtype)
    rows = np.linspace(0, x2.shape[0] - 1, ref_rows).astype(np.int64)
    x_rows = to_np(x2.astype(mx.bfloat16))[rows]
    ref = quant.linear_forward(x_rows.astype(np.float64),
                               np.array(int8.w_q).astype(np.float64),
                               np.array(int8.s_w).astype(np.float64))
    if int8.bias is not None:
        ref = ref + to_np(int8.bias.astype(mx.float32)[None])
    y_np = to_np(y)
    return {
        "isolated_infer": rms_ratio(to_np(infer), y_np),
        "isolated_train": rms_ratio(to_np(train), y_np),
        "kernel_vs_ref": rms_ratio(to_np(infer)[rows], ref),
        "ref_vs_bf16_rows": rms_ratio(ref, y_np[rows]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--scheduler",
                        default="linear",
                        help="mflux scheduler; ``linear`` (Config's default) "
                        "passes step indices as timesteps, "
                        "``flow_match_euler_discrete`` (generate_image's "
                        "default) sigma * 1000 as h200 (#18 (a))")
    parser.add_argument("--prompt", default="a dog in the snow")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ref-rows", type=int, default=128)
    parser.add_argument("--h200",
                        type=Path,
                        default=Path("results/infer/h200_layer_rms_512.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    probe = Probe(args)
    tr = probe.transformer
    probe.set_arm(False)
    classes_a = module_classes(tr)
    recorders = probe.record()
    tail_a = probe.record_tail()
    out_a = probe.run()
    tail_a = [to_np(tail_a[0].x), to_np(tail_a[0].y), to_np(tail_a[1].y)]
    probe.unwrap_tail()
    bf16 = {n: (r.linear, r.x, r.y, to_np(r.y)) for n, r in recorders.items()}
    txt = probe.inputs["encoder_hidden_states"].shape[1]

    layers = {}
    for name, (stock, x, y, _) in bf16.items():
        layers[name] = isolated(stock, x, y, args.ref_rows)
        mx.clear_cache()

    probe.set_arm(False)
    lora.convert_base_linears(tr, "int8")
    out_int8_only = probe.run()
    probe.set_arm(True)
    lora.convert_base_linears(tr, "int8")
    classes_o = module_classes(tr)
    recorders = probe.record()
    tail_o = probe.record_tail()
    out_o = probe.run()
    tail_o = [to_np(tail_o[0].x), to_np(tail_o[0].y), to_np(tail_o[1].y)]
    probe.unwrap_tail()
    for name, r in recorders.items():
        y, ref = to_np(r.y), bf16[name][3]
        layers[name]["cumulative"] = rms_ratio(y, ref)
        if name.startswith(lora.BLOCK_ROOTS[1]):
            layers[name]["cumulative_txt"] = rms_ratio(y[:txt], ref[:txt])
            layers[name]["cumulative_img"] = rms_ratio(y[txt:], ref[txt:])
    tail = {
        point: {
            "cumulative": rms_ratio(o, a),
            "rms_ref": float(np.sqrt((a.astype(np.float64)**2).mean())),
        } for point, o, a in zip(("norm_out_in", "norm_out_out",
                                 "proj_out"), tail_o, tail_a)
    }
    print(f"TAIL {tail}", flush=True)

    h200 = json.loads(args.h200.read_text(encoding="utf-8"))["layers"]
    order = {name: index for index, name in probe.table.values()}
    layers = {name: layers[name] for name in sorted(layers, key=order.get)}
    first_over_2x = None
    for name, row in layers.items():
        row["h200_isolated"] = h200[name]["w8a8_isolated"]
        row["h200_cumulative"] = h200[name]["w8a8_cumulative"]
        row["infer_over_h200"] = row["isolated_infer"] / row["h200_isolated"]
        if first_over_2x is None and not 0.5 <= row["infer_over_h200"] <= 2:
            first_over_2x = name
        print(f"{name:52s} " + " ".join(f"{k} {v:.4f}" for k, v in row.items()),
              flush=True)
    changed = {
        p: [classes_a.get(p), classes_o.get(p)]
        for p in sorted(set(classes_a) | set(classes_o))
        if classes_a.get(p) != classes_o.get(p)
    }
    outside = [p for p in changed if not p.startswith(lora.BLOCK_ROOTS)]
    summary = {
        "out_o": rms_ratio(to_np(out_o), to_np(out_a)),
        "out_int8_only": rms_ratio(to_np(out_int8_only), to_np(out_a)),
        "first_layer_outside_0.5_2x_of_h200": first_over_2x,
        "changed_modules": len(changed),
        "changed_outside_blocks": outside,
    }
    print(f"SUMMARY {summary}", flush=True)
    args.out.write_text(json.dumps(
        {
            "args": {
                k: str(v) for k, v in vars(args).items()
            },
            "summary": summary,
            "tail": tail,
            "changed_modules": changed,
            "layers": layers,
        },
        indent=1),
                        encoding="utf-8")


if __name__ == "__main__":
    main()
