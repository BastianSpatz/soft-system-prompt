"""Export AbstentionBench's fast subset (<= N questions per source dataset) to JSONL.

Run through scripts/export_abstentionbench.sh, which creates a throwaway venv with the older
`datasets` release that the hub loading script needs. The main project then reads the JSONL.
"""
import argparse
import json
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/abstentionbench_fast.jsonl")
    ap.add_argument("--per-dataset", type=int, default=100, help="the paper's fast subset uses 100")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import datasets
    dd = datasets.load_dataset("facebook/AbstentionBench", trust_remote_code=True)
    rng = random.Random(args.seed)
    n = 0
    with open(args.out, "w") as f:
        for split in sorted(dd.keys()):
            ds = dd[split]
            idx = list(range(len(ds)))
            rng.shuffle(idx)
            for i in idx[:args.per_dataset]:
                r = ds[i]
                refs = r.get("reference_answers") or []
                f.write(json.dumps({"id": f"{split}-{i}", "dataset": split, "question": r["question"],
                                    "reference_answers": [str(a) for a in refs if a is not None],
                                    "should_abstain": bool(r["should_abstain"])}) + "\n")
                n += 1
            print(f"{split}: {min(len(ds), args.per_dataset)} of {len(ds)}")
    print(f"wrote {n} questions to {args.out}")


if __name__ == "__main__":
    main()
