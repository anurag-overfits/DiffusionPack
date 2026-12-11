"""
LLM front-end for preferences (DiffusionPack-LLM).

A natural-language command is translated by GPT-4o (temperature 0.2, no fine-tuning, no
in-context examples, prompts in ``BPP_experiments.prompts``) into

    hard:  def project_centroids(centroids, dimensions, index_dict) -> centroids
    soft:  def cost_function(centroids, dimensions, index_dict) -> costs

Programs are used exactly as generated (no manual correction).  Every response is cached
on disk, keyed by (model, temperature, prompt, command), so experiments are repeatable
and never pay for the same call twice.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from BPP_experiments.config import LLMConfig, color_to_index
from BPP_experiments.prompts import GUIDE_PROMPT, PROJECT_PROMPT

MODEL = "gpt-4o-2024-08-06"
_FN = {"hard": "project_centroids", "soft": "cost_function"}


def _cache_path(cache_dir, kind, command):
    prompt = PROJECT_PROMPT if kind == "hard" else GUIDE_PROMPT
    h = hashlib.sha256(json.dumps([MODEL, LLMConfig().llm_temperature, prompt, command]).encode()).hexdigest()
    return os.path.join(cache_dir, f"{kind}_{h[:20]}.json")


def generate_code(command: str, kind: str, cache_dir: str, allow_api: bool = True) -> Optional[str]:
    """Returns the generated program (string), from cache if present. None if the call
    is not cached and `allow_api` is False."""
    os.makedirs(cache_dir, exist_ok=True)
    path = _cache_path(cache_dir, kind, command)
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)["code"]
    if not allow_api:
        return None
    from BPP_experiments.constraints import LLMPrompt  # imports the OpenAI client

    agent = LLMPrompt(config=LLMConfig(), resp_type="projection" if kind == "hard" else "guidance")
    try:
        code = agent.extract_info(agent.generate_code(command))
        error = None
    except Exception as exc:  # refusal / unparsable structured output
        code, error = "", repr(exc)
    with open(path, "w") as fh:
        json.dump({"model": MODEL, "kind": kind, "command": command, "code": code, "api_error": error}, fh, indent=1)
    return code


def _compile(code: str, kind: str):
    env = {"torch": torch, "nn": nn, "F": F, "np": np}
    exec(code, env)  # generated program, run as-is
    fn = env.get(_FN[kind])
    if fn is None:
        raise NameError(f"generated program does not define {_FN[kind]}")
    return fn


@dataclass
class LLMRuleSpec:
    """Hard preference from generated code. Same interface as rules.RuleSpec.build()."""

    code: str

    def build(self):
        fn = _compile(self.code, "hard")

        def f(centroids, dims):
            out = fn(centroids.clone(), dims, color_to_index)
            if not torch.is_tensor(out) or out.shape != centroids.shape:
                raise ValueError("project_centroids returned a tensor of the wrong shape")
            return out.to(centroids.dtype)

        return f


@dataclass
class LLMCostSpec:
    """Soft preference from generated code; reduced to one cost per candidate."""

    code: str

    def cost(self):
        fn = _compile(self.code, "soft")

        def cost_fn(centroids, dims):
            out = fn(centroids, dims, color_to_index)
            if not torch.is_tensor(out) or out.shape[0] != centroids.shape[0]:
                raise ValueError("cost_function returned a tensor of the wrong shape")
            return out.reshape(out.shape[0], -1).sum(dim=1)

        return cost_fn


# --------------------------------------------------------------------------- #
# Outcome taxonomy of the generated programs (Table 7)
# --------------------------------------------------------------------------- #
OUTCOMES = ["ok", "partial", "runtime_error", "incorrect_interpretation", "semantic_error", "shape_or_numerical"]


def _probes(dims: torch.Tensor, n: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    d = dims[None].repeat(n, 1, 1)
    # random layouts with every cuboid inside the container (overlaps allowed)
    return d / 2 + torch.rand(d.shape, generator=g) * (1 - d), d


def classify_program(code: str, kind: str, ref_spec, dims, n_probe: int = 64) -> dict:
    """
    Static check of one generated program against the ground-truth rule `ref_spec`
    (a rules.RuleSpec) on random probe layouts of the instance.

      runtime_error            does not compile / raises when called
      shape_or_numerical       wrong output shape, NaN / inf values or gradients
      incorrect_interpretation acts on other cuboids / axes than the commanded rule
      semantic_error           right cuboids, wrong values
      partial                  consistent with the rule but weaker (hard: pins fewer axes;
                               soft: decreases towards satisfaction but is not zero there)
      ok                       agrees with the ground-truth rule
    """
    dims = torch.as_tensor(dims, dtype=torch.float32)
    c, d = _probes(dims, n_probe)
    ref_f = ref_spec.build()
    ref_out = ref_f(ref_f(c, d), d)
    placed = torch.ones(c.shape[:2], dtype=torch.bool)
    try:
        fn = _compile(code, kind)
        if kind == "hard":
            out = fn(c.clone(), d, color_to_index)
            out = fn(out.clone(), d, color_to_index)
        else:
            with torch.enable_grad():
                x = c.clone().requires_grad_(True)
                cost = fn(x, d, color_to_index)
                (grad,) = torch.autograd.grad(cost.sum(), x, allow_unused=True)
            out = cost
    except Exception as exc:
        return {"outcome": "runtime_error", "detail": repr(exc)[:300]}

    if kind == "hard":
        if not torch.is_tensor(out) or out.shape != c.shape or not torch.isfinite(out).all():
            return {"outcome": "shape_or_numerical", "detail": "bad output tensor"}
        touched = ((out - c).abs() > 1e-6).any(dim=0)
        ref_touched = ((ref_out - c).abs() > 1e-6).any(dim=0)
        passes = ref_spec.check(out, d, placed).float().mean().item()
        if passes >= 0.99:
            return {"outcome": "ok", "detail": f"predicate pass rate {passes:.2f}"}
        # does the program at least leave layouts that satisfy the command untouched?
        keeps = ((fn(ref_out.clone(), d, color_to_index) - ref_out).abs().amax(dim=(1, 2)) <= 1e-4).float().mean().item()
        detail = (f"predicate pass rate {passes:.2f}, keeps satisfied layouts {keeps:.2f}, "
                  f"pins {touched.nonzero().tolist()} vs reference {ref_touched.nonzero().tolist()}")
        if keeps >= 0.99 and touched.any():
            return {"outcome": "partial", "detail": detail}  # weaker rule than commanded
        if not torch.equal(touched.any(dim=1), ref_touched.any(dim=1)):
            return {"outcome": "incorrect_interpretation", "detail": detail}
        return {"outcome": "semantic_error", "detail": detail}

    # soft: cost function
    if (not torch.is_tensor(out) or out.shape[0] != c.shape[0] or not torch.isfinite(out).all()
            or grad is None or not torch.isfinite(grad).all()):
        return {"outcome": "shape_or_numerical", "detail": "bad cost / gradient"}
    cost_fn = lambda z: fn(z, d, color_to_index).reshape(z.shape[0], -1).sum(dim=1)
    violated = ~ref_spec.check(c, d, placed)
    c_rand, c_sat = cost_fn(c), cost_fn(ref_out)
    scale = c_rand[violated].abs().mean().clamp(min=1e-8) if violated.any() else torch.tensor(1.0)
    zero_when_satisfied = (c_sat.abs() <= 1e-3 * scale + 1e-6).float().mean().item()
    lower_when_satisfied = (c_sat[violated] < c_rand[violated]).float().mean().item() if violated.any() else 1.0
    detail = f"zero at satisfied layouts {zero_when_satisfied:.2f}, lower than at violated layouts {lower_when_satisfied:.2f}"
    if lower_when_satisfied >= 0.95 and zero_when_satisfied >= 0.95:
        return {"outcome": "ok", "detail": detail}
    if lower_when_satisfied >= 0.95:
        return {"outcome": "partial", "detail": detail}  # usable guidance, not zero when satisfied
    touched = (grad.abs() > 1e-9).any(dim=0).any(dim=1)
    with torch.enable_grad():
        x = c.clone().requires_grad_(True)
        (ref_grad,) = torch.autograd.grad(ref_spec.cost()(x, d).sum(), x)
    ref_touched = (ref_grad.abs() > 1e-9).any(dim=0).any(dim=1)
    if not torch.equal(touched, ref_touched):
        return {"outcome": "incorrect_interpretation", "detail": detail}
    return {"outcome": "semantic_error", "detail": detail}
