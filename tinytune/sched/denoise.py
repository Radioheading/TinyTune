"""Yield points inside the FLUX.2 klein denoising loop.

An image generator yields the GPU to an LLM request the way the trainer does
(``gate.py``): the request proxy raises ``REQ_FLAG`` in the generator's
directory, the generator stops at its next yield point, acknowledges, and
continues where it stopped once the flag clears.

* ``none``  -- stock mflux: the request shares the GPU with the denoising.
* ``step``  -- yield before every denoising step; mflux's compiled predict is
  kept, so the request waits for the rest of the current step.
* ``block`` -- yield after every transformer block of both CFG passes. A
  compiled function cannot evaluate in the middle of its graph, so predict runs
  uncompiled and every block's output is evaluated before the check.

``DenoiseYield`` patches one ``Flux2Klein`` instance (mflux itself is not
changed) and records when every step started and every pause. ``on_yield`` /
``on_resume`` run around every pause (``YieldGate.checkpoint``), e.g. to drop
the transformer weights while the LLM answers; only ``block`` mode should drop
them, since the compiled predict of ``step`` mode may keep the old arrays.
"""
import time

import mlx.core as mx
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
from mlx import nn

MODES = ("none", "step", "block")


def cfg_predict(transformer):
    """mflux's ``Flux2Klein._predict`` (CFG), without ``mx.compile``."""

    def predict(*, latents, latent_ids, prompt_embeds, text_ids,
                negative_prompt_embeds, negative_text_ids, guidance, timestep):
        noise = transformer(hidden_states=latents,
                            encoder_hidden_states=prompt_embeds,
                            timestep=timestep,
                            img_ids=latent_ids,
                            txt_ids=text_ids,
                            guidance=None)
        if negative_prompt_embeds is None or negative_text_ids is None:
            return noise
        negative_noise = transformer(
            hidden_states=latents,
            encoder_hidden_states=negative_prompt_embeds,
            timestep=timestep,
            img_ids=latent_ids,
            txt_ids=negative_text_ids,
            guidance=None)
        return negative_noise + guidance * (noise - negative_noise)

    return predict


class YieldingBlock(nn.Module):
    """A transformer block that evaluates its output, then may yield."""

    def __init__(self, block, on_boundary):
        super().__init__()
        self.block = block
        self.on_boundary = on_boundary

    def __call__(self, *args, **kwargs):
        out = self.block(*args, **kwargs)
        mx.eval(out)
        self.on_boundary()
        return out


class DenoiseYield:
    """Yield points and step / pause records for one ``Flux2Klein``."""

    def __init__(self,
                 model,
                 gate,
                 mode,
                 *,
                 on_step=None,
                 on_yield=None,
                 on_resume=None):
        assert mode in MODES, f"mode must be one of {MODES}, got {mode}"
        self.gate = gate
        self.mode = mode
        # Called with the wall time at which each denoising step starts, that
        # is, when the previous step's latents have been evaluated.
        self.on_step = on_step
        self.on_yield = on_yield
        self.on_resume = on_resume
        self.pauses = []
        predict = Flux2Klein._predict  # pylint: disable=protected-access
        if mode == "block":
            transformer = model.transformer
            transformer.transformer_blocks = [
                YieldingBlock(block, self.checkpoint)
                for block in transformer.transformer_blocks
            ]
            transformer.single_transformer_blocks = [
                YieldingBlock(block, self.checkpoint)
                for block in transformer.single_transformer_blocks
            ]
            predict = cfg_predict

        def stepped(transformer):
            inner = predict(transformer)

            def step(**kwargs):
                if self.on_step is not None:
                    self.on_step(time.time())
                if self.mode == "step":
                    self.checkpoint()
                return inner(**kwargs)

            return step

        model._predict = stepped  # pylint: disable=protected-access

    def checkpoint(self):
        """Stop here while the proxy's flag is up; keep the pause."""
        record = self.gate.checkpoint(on_yield=self.on_yield,
                                      on_resume=self.on_resume)
        if record is not None:
            self.pauses.append(record)

    def paused_s(self):
        """Seconds spent paused so far."""
        return sum(resumed - seen for seen, resumed in self.pauses)
