"""Strict instruction-following check for IFBench and IFEval, using AllenAI's `ifbench` verifiers.

The `ifbench` package registers both the 58 new IFBench constraints and the 25 classic IFEval ones,
so one function scores both benchmarks. Install with:
    pip install "ifbench @ git+https://github.com/allenai/IFBench"
This mirrors evaluation_lib.test_instruction_following_strict from that repository.
"""
from __future__ import annotations

_REGISTRY = None


def _registry():
    global _REGISTRY
    if _REGISTRY is None:
        try:
            from ifbench import instructions_registry
        except ImportError as e:
            raise ImportError('IFBench/IFEval scoring needs: pip install "ifbench @ git+https://github.com/allenai/IFBench"') from e
        _REGISTRY = instructions_registry.INSTRUCTION_DICT
    return _REGISTRY


def check_instructions(response: str, instruction_ids: list[str], kwargs_list: list[dict], prompt: str = "") -> list[bool]:
    """Return one bool per instruction: was it followed (strict)?"""
    reg = _registry()
    followed = []
    for iid, kwargs in zip(instruction_ids, kwargs_list):
        inst = reg[iid](iid)
        inst.build_description(**{k: v for k, v in (kwargs or {}).items() if v is not None})
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=prompt)
        try:
            ok = bool(response and response.strip() and inst.check_following(response))
        except Exception:  # a verifier crashing on odd output counts as not followed
            ok = False
        followed.append(ok)
    return followed
