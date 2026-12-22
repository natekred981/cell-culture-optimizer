"""Summarise a method comparison, paired by seed.

Usage:
    uv run python .claude/skills/compare-method/paired_stats.py RESULTS.csv \
        --baseline bayesian

RESULTS.csv holds one row per (method, seed): the columns `compare()` returns —
method, seed, confirmed_fold. Any extra columns are ignored.

Reports each method's mean, std and worst, then every other method against the
baseline paired on seed. Pairing matters: the seed sets the starting wells, and
the spread across seeds is larger than most differences between methods, so an
unpaired comparison of means throws away the information that makes the
difference readable at all.

Exits 1 if the methods did not all run on the same seeds, which makes the
comparison unfair rather than merely noisy.
"""

import argparse
import sys

import numpy as np
import pandas as pd

# A difference is called a result only if it clears this many standard errors.
# Two is the usual rough 95% interval; it assumes the paired differences are
# roughly normal, which with 15-30 seeds is an assumption, not a fact.
SE_MULTIPLE = 2.0


def check_same_seeds(results):
    """Every method must have run on the same seeds, or the arms aren't comparable."""
    seeds = {m: set(g["seed"]) for m, g in results.groupby("method")}
    shared = set.intersection(*seeds.values())
    problems = [f"{m}: {sorted(s - shared)}" for m, s in seeds.items() if s - shared]
    if problems:
        print("Methods did not run on the same seeds; extra seeds per method:")
        for line in problems:
            print(f"  {line}")
        print(f"\nShared seeds: {sorted(shared)}")
        print("Re-run the arms on one seed set before reading anything into this.")
        return None
    return sorted(shared)


def per_method(results):
    table = (results.groupby("method")
             .agg(n=("confirmed_fold", "size"),
                  mean=("confirmed_fold", "mean"),
                  std=("confirmed_fold", "std"),
                  worst=("confirmed_fold", "min"))
             .sort_values("mean", ascending=False))
    return table.round(3)


def paired(results, baseline, other):
    """Per-seed difference `other - baseline`, with its standard error."""
    wide = results.pivot(index="seed", columns="method", values="confirmed_fold")
    d = (wide[other] - wide[baseline]).dropna()
    n = len(d)
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {
        "n": n,
        "diff": float(d.mean()),
        "se": se,
        "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
        "ties": int((d == 0).sum()),
        "worst_case": float(d.min()),
    }


def verdict(stats):
    """What the paired difference does and does not support."""
    if np.isnan(stats["se"]) or stats["se"] == 0:
        return "too few seeds to say anything"
    if abs(stats["diff"]) < SE_MULTIPLE * stats["se"]:
        return (f"inside {SE_MULTIPLE:g} SE -- not a result, whichever way the mean points; "
                f"more seeds would be needed to call it")
    return f"clears {SE_MULTIPLE:g} SE ({'better' if stats['diff'] > 0 else 'worse'} than the baseline)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", help="CSV of method, seed, confirmed_fold")
    parser.add_argument("--baseline", default="bayesian",
                        help="the method everything else is compared against")
    args = parser.parse_args()

    results = pd.read_csv(args.results)
    missing = {"method", "seed", "confirmed_fold"} - set(results.columns)
    if missing:
        print(f"RESULTS.csv is missing column(s): {', '.join(sorted(missing))}")
        return 1

    seeds = check_same_seeds(results)
    if seeds is None:
        return 1

    print(f"{len(seeds)} seeds: {seeds[0]}..{seeds[-1]}\n")
    print(per_method(results).to_string())

    if args.baseline not in set(results["method"]):
        print(f"\nBaseline {args.baseline!r} is not in the results; "
              f"pass --baseline with one of: {', '.join(sorted(set(results['method'])))}")
        return 1

    print(f"\nPaired against {args.baseline}:")
    for method in sorted(set(results["method"]) - {args.baseline}):
        s = paired(results, args.baseline, method)
        print(f"\n  {method}")
        ties = f" (ties {s['ties']})" if s["ties"] else ""
        print(f"    difference   {s['diff']:+.3f} ± {s['se']:.3f} (SE over {s['n']} seeds)")
        print(f"    seeds won    {s['wins']} / {s['n']}{ties}")
        print(f"    worst seed   {s['worst_case']:+.3f}")
        print(f"    verdict      {verdict(s)}")

    print("\nA mean that clears 2 SE is still one comparison on one surface. "
          "\nCheck the other panel before generalising: finding 4 reversed in six nutrients.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
