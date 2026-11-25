"""Tests for the yield points in the klein denoising loop (tiny fake model)."""
import threading
import time
from types import SimpleNamespace

import mlx.core as mx
from mlx import nn

from tinytune.sched.denoise import DenoiseYield, cfg_predict
from tinytune.sched.gate import YieldGate

DIM = 8


class DoubleBlock(nn.Module):
    """Stands in for a double-stream block: returns (encoder, hidden)."""

    def __init__(self):
        super().__init__()
        self.img = nn.Linear(DIM, DIM)
        self.txt = nn.Linear(DIM, DIM)

    def __call__(self, hidden_states, encoder_hidden_states):
        return (encoder_hidden_states + self.txt(encoder_hidden_states),
                hidden_states + self.img(hidden_states))


class SingleBlock(nn.Module):
    """Stands in for a single-stream block: returns the joint states."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Linear(DIM, DIM)

    def __call__(self, hidden_states):
        return hidden_states + mx.tanh(self.mlp(hidden_states))


class Transformer(nn.Module):
    """The call shape mflux's Flux2Transformer gives to cfg_predict."""

    def __init__(self, doubles=2, singles=3):
        super().__init__()
        self.transformer_blocks = [DoubleBlock() for _ in range(doubles)]
        self.single_transformer_blocks = [SingleBlock() for _ in range(singles)]

    def __call__(self, *, hidden_states, encoder_hidden_states, timestep,
                 img_ids, txt_ids, guidance):
        del img_ids, txt_ids, guidance
        hidden = hidden_states * timestep
        encoder = encoder_hidden_states
        for block in self.transformer_blocks:
            encoder, hidden = block(hidden_states=hidden,
                                    encoder_hidden_states=encoder)
        joint = mx.concatenate([encoder, hidden], axis=1)
        for block in self.single_transformer_blocks:
            joint = block(hidden_states=joint)
        return joint[:, encoder.shape[1]:]


class CountingGate:
    """A gate that never pauses and counts the checks."""

    def __init__(self):
        self.checks = 0

    def checkpoint(self, on_yield=None, on_resume=None):
        del on_yield, on_resume
        self.checks += 1


def inputs():
    mx.random.seed(0)
    return {
        "latents": mx.random.normal((1, 6, DIM)),
        "latent_ids": None,
        "prompt_embeds": mx.random.normal((1, 4, DIM)),
        "text_ids": None,
        "negative_prompt_embeds": mx.random.normal((1, 4, DIM)),
        "negative_text_ids": mx.zeros((1, 4, 3)),
        "guidance": 4.0,
        "timestep": mx.array(0.5),
    }


def model():
    mx.random.seed(1)
    return SimpleNamespace(transformer=Transformer())


def test_block_mode_checks_after_every_block_of_both_passes():
    """2 double + 3 single blocks, two CFG passes: 10 checks, same output."""
    stock = model()
    expected = cfg_predict(stock.transformer)(**inputs())
    patched = model()
    gate = CountingGate()
    steps = []
    DenoiseYield(patched, gate, "block", on_step=steps.append)
    out = patched._predict(patched.transformer)(**inputs())  # pylint: disable=protected-access
    assert gate.checks == 10
    assert len(steps) == 1
    assert mx.array_equal(out, expected).item()


def test_step_mode_checks_once_per_step():
    """The compiled stock predict is kept and checked once before the step."""
    patched = model()
    gate = CountingGate()
    DenoiseYield(patched, gate, "step")
    predict = patched._predict(patched.transformer)  # pylint: disable=protected-access
    for _ in range(3):
        mx.eval(predict(**inputs()))
    assert gate.checks == 3


def test_none_mode_never_checks():
    """Stock behaviour: no checks at all."""
    patched = model()
    gate = CountingGate()
    DenoiseYield(patched, gate, "none")
    mx.eval(patched._predict(patched.transformer)(**inputs()))  # pylint: disable=protected-access
    assert gate.checks == 0


def release_after_ack(gate, hold_s, seen):
    """The proxy's side, in a thread: wait for the ack, hold, clear the flag.

    MLX GPU streams are per thread, so the model runs on the main thread and
    only the flag handling moves to this one.
    """

    def run():
        seen.append(gate.wait_ack(5.0))
        time.sleep(hold_s)
        gate.clear_flag()

    proxy = threading.Thread(target=run)
    proxy.start()
    return proxy


def test_block_pause_waits_for_the_flag_and_keeps_the_output(tmp_path):
    """A raised flag stops the step at a block; the result is bit-identical."""
    reference = model()
    expected = cfg_predict(reference.transformer)(**inputs())
    mx.eval(expected)
    patched = model()
    gate = YieldGate(tmp_path)
    yielder = DenoiseYield(patched, gate, "block")
    gate.raise_flag()
    seen = []
    proxy = release_after_ack(gate, 0.05, seen)
    out = patched._predict(patched.transformer)(**inputs())  # pylint: disable=protected-access
    mx.eval(out)
    proxy.join(5.0)
    assert seen[0] is not None
    assert len(yielder.pauses) == 1
    assert yielder.paused_s() >= 0.05
    assert mx.array_equal(out, expected).item()


def test_yield_and_resume_hooks_run_around_the_pause(tmp_path):
    """on_yield runs before the ack, on_resume after the flag clears."""
    patched = model()
    gate = YieldGate(tmp_path)
    calls = []
    DenoiseYield(patched,
                 gate,
                 "block",
                 on_yield=lambda: calls.append(
                     ("yield", gate.ack_path.exists())),
                 on_resume=lambda: calls.append(
                     ("resume", gate.flag_path.exists())))
    gate.raise_flag()
    seen = []
    proxy = release_after_ack(gate, 0.0, seen)
    mx.eval(patched._predict(patched.transformer)(**inputs()))  # pylint: disable=protected-access
    proxy.join(5.0)
    assert seen[0] is not None
    assert calls == [("yield", False), ("resume", False)]
