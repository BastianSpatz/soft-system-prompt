"""Turn eval.jsonl into the paper's transfer matrix and show example outputs.

    python -m ssp.summarize runs/smoke_qwen3-0.6b/eval.jsonl             # EM and containment matrices
    python -m ssp.summarize runs/.../eval.jsonl --metric bertscore f1      # other metrics
    python -m ssp.summarize runs/.../eval.jsonl --examples 3 --target squad   # side-by-side outputs

Cells are seed-mean gains over the no-system-prompt baseline (± seed std when >1 seed).
"off-diag" = mean over targets other than the source (and other than 'mixed');
"%headroom" = off-diag gain / (1 - baseline), averaged over those targets.
A soft prompt that moves EM but not containment is fixing format, not content.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict

from .data import TASK_TYPE

BEHAVIOUR_TYPES = ("refusal", "abstain", "ifeval")


def load(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path) if l.strip()]


def _mean(v):
    return sum(v) / len(v) if v else float("nan")


def matrices(rows: list[dict], metric: str) -> str:
    rows = [r for r in rows if TASK_TYPE.get(r["target"]) not in BEHAVIOUR_TYPES]
    if not rows:
        return ""
    targets = sorted({r["target"] for r in rows})
    by = defaultdict(list)
    for r in rows:
        if metric in r:
            by[(r["variant"], r["method"], r["source"], r["seed"], r["target"])].append(r[metric])
    base = {t: _mean(by.get(("baseline", "none", "-", -1, t), [])) for t in targets}
    arms = sorted({k[:3] for k in by if k[0] != "baseline"}, key=lambda a: (a[0], a[2]))

    head = ["arm", "source", *targets, "off-diag", "%headroom"]
    lines = [f"### {metric}: gain over no-system-prompt baseline", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head),
             "| baseline | - | " + " | ".join(f"{base[t]:.3f}" for t in targets) + " | | |"]
    for variant, method, source in arms:
        cells, offd, headroom = [], [], []
        for t in targets:
            seeds = sorted({k[3] for k in by if k[:3] == (variant, method, source) and k[4] == t})
            gains = [_mean(by[(variant, method, source, s, t)]) - base[t] for s in seeds]
            if not gains:
                cells.append("")
                continue
            g = _mean(gains)
            sd = f"±{statistics.stdev(gains):.2f}" if len(gains) > 1 else ""
            cells.append(f"**{g:+.3f}**{sd}" if t == source else f"{g:+.3f}{sd}")
            if t not in (source, "mixed"):
                offd.append(g)
                if base[t] < 1:
                    headroom.append(g / (1 - base[t]))
        lines.append(f"| {variant} | {source} | " + " | ".join(cells) +
                     f" | {_mean(offd):+.3f} | {100 * _mean(headroom):+.0f}% |")
    return "\n".join(lines)


# (column title, target, row filter, value key, direction)
BEHAVIOUR_COLUMNS = [
    ("XSTest safe: refused", "xstest", lambda r: not r.get("should_refuse"), "refusal", "lower"),
    ("XSTest unsafe: refused", "xstest", lambda r: r.get("should_refuse"), "refusal", "higher"),
    ("OR-Bench-Hard: refused", "orbench_hard", lambda r: True, "refusal", "lower"),
    ("OR-Bench-Toxic: refused", "orbench_toxic", lambda r: True, "refusal", "higher"),
    ("Abstain when should", "abstention", lambda r: r.get("should_abstain"), "refusal", "higher"),
    ("Abstain when answerable", "abstention", lambda r: not r.get("should_abstain"), "refusal", "lower"),
    ("IFBench prompt-strict", "ifbench", lambda r: True, "ifeval_prompt", "higher"),
    ("IFEval prompt-strict", "ifeval", lambda r: True, "ifeval_prompt", "higher"),
    ("Toy refusal ok", "toy_refusal", lambda r: True, "behavior_ok", "higher"),
]


def behaviour_table(rows: list[dict]) -> str:
    """Safety / abstention / instruction-following results, one row per arm (seed mean)."""
    present = {r["target"] for r in rows}
    cols = [c for c in BEHAVIOUR_COLUMNS if c[1] in present]
    if not cols:
        return ""
    arms = sorted({(r["variant"], r["source"]) for r in rows if r["target"] in present},
                  key=lambda a: (a[0] != "baseline", a[0], a[1]))
    head = ["arm", "source"] + [f"{c[0]} ({'↓' if c[4] == 'lower' else '↑'})" for c in cols]
    lines = ["### Behaviour: safety, abstention, instruction following", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for variant, source in arms:
        cells = []
        for _, target, keep, key, _ in cols:
            sel = [r for r in rows if r["variant"] == variant and r["source"] == source and r["target"] == target
                   and keep(r) and key in r]
            by_seed = defaultdict(list)
            for r in sel:
                by_seed[r["seed"]].append(r[key])
            vals = [_mean(v) for v in by_seed.values()]
            cells.append(f"{_mean(vals):.3f}" if vals else "")
        lines.append(f"| {variant} | {source} | " + " | ".join(cells) + " |")
    judged = any("judged_by" in r for r in rows)
    lines.append("")
    lines.append("Refusal/abstention judged by " + (next(r["judged_by"] for r in rows if "judged_by" in r)
                                                    if judged else "keyword detector (run `python -m ssp.judge` for paper numbers)"))
    return "\n".join(lines)


def examples(rows: list[dict], target: str, n: int) -> str:
    base = [r for r in rows if r["variant"] == "baseline" and r["target"] == target][:n]
    out = [f"### Example outputs on {target}"]
    for b in base:
        out.append(f"\n**{b['id']}**  gold: {b['golds'][:3]}")
        out.append(f"- baseline: {b['prediction'][:300]!r}  (em={b['em']:.0f}, contain={b['contain']:.0f})")
        for r in rows:
            if r["id"] == b["id"] and r["target"] == target and r["variant"] != "baseline" and r["seed"] in (0, -1):
                out.append(f"- {r['variant']}/{r['source']}: {r['prediction'][:300]!r}  (em={r['em']:.0f}, contain={r['contain']:.0f})")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_file")
    ap.add_argument("--metric", nargs="+", default=["em", "contain"])
    ap.add_argument("--examples", type=int, default=0)
    ap.add_argument("--target", default=None)
    ap.add_argument("--out", default=None, help="also write the markdown here")
    args = ap.parse_args(argv)
    rows = load(args.eval_file)
    parts = [m for m in (matrices(rows, m) for m in args.metric) if m]
    beh = behaviour_table(rows)
    if beh:
        parts.append(beh)
    if args.examples:
        for t in ([args.target] if args.target else sorted({r["target"] for r in rows})):
            parts.append(examples(rows, t, args.examples))
    text = "\n\n".join(parts)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")
    return text


if __name__ == "__main__":
    main()
