"""Preemption between a training loop and a local LLM server.

* ``YieldGate`` -- the cooperative file-flag protocol (``gate.py``).
* ``Suspend`` -- SIGSTOP/SIGCONT of the training process (``suspend.py``).
* ``YieldProxy`` -- OpenAI-compatible front end that raises the gate
  (``proxy.py``).
* ``WeightStash``, ``drop_weights``, ``phys_footprint`` -- memory release
  (``memory.py``; imports MLX, so it is not re-exported here).
"""
from tinytune.sched.gate import YieldGate
from tinytune.sched.proxy import YieldProxy
from tinytune.sched.suspend import Suspend

__all__ = ["Suspend", "YieldGate", "YieldProxy"]
