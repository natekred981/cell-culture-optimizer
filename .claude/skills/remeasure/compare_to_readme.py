"""Compare a fresh `python -m src.evaluation` run against the README's tables.

Usage:
    uv run python .claude/skills/remeasure/compare_to_readme.py EVAL_OUTPUT

Every run is seeded, so a difference here is a real change in the pipeline, not
sampling noise. Exits 1 if anything moved, 2 if a table could not be read.

Only the four tables the evaluation's main block reproduces are checked. The
README's other measurements were one-offs with no committed script; SKILL.md
lists them.

If this stops parsing, the README's table shape or the evaluation's print
format has changed. Fix CHECKS below rather than editing numbers by hand.
"""

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

# Each check ties one printed section to one README table.
#   section: substring of the "=== ... ===" header the evaluation prints
#   anchor:  literal README text; the table checked is the first one after it
#   columns: the printed columns, in order, mapped onto the README cells
#            immediately after each row's label
#   labels:  printed row label -> README row label (bold markers are ignored)
CHECKS = [
    {
        "name": "finding 1 (5 starting wells)",
        "section": "Two nutrients, from 5 starting wells",
        "anchor": "| | mean fold change | std | worst run |",
        "columns": ["mean", "std", "worst"],
        "labels": {
            "bayesian": "ξ = 1.5",
            "random": "random search",
            "no_new_experiments": "no new experiments",
        },
    },
    {
        "name": "finding 3 (plate layouts)",
        "section": "laid out in plates",
        "anchor": "| layout | mean | std | worst | plate spread | lab days |",
        "columns": ["mean", "std", "worst", "spread", "days"],
        "labels": {
            "10 rounds of 1": "10 rounds of 1",
            "5 rounds of 2": "5 rounds of 2",
            "2 rounds of 5": "2 rounds of 5",
            "1 round of 10": "1 round of 10",
            "1 round of 10, naive": "1 round of 10, naive",
        },
    },
    {
        "name": "finding 4 (six nutrients)",
        "section": "Six nutrients, from a 30-well screen",
        "anchor": "Thirty wells of a space-filling screen",
        "columns": ["mean", "std", "worst"],
        "labels": {
            "bayesian": "bayesian",
            "random": "random",
            "no_new_experiments": "no new experiments",
        },
    },
    {
        "name": "results in full (5 starting wells)",
        "section": "Two nutrients, from 5 starting wells",
        "anchor": "**From 5 starting wells**",
        "columns": ["mean", "std", "worst"],
        "labels": {
            "bayesian": "bayesian",
            "random": "random",
            "no_new_experiments": "no new experiments",
        },
    },
    {
        "name": "results in full (all 20 starting wells)",
        "section": "Two nutrients, from all 20 starting wells",
        "anchor": "**From all 20 starting wells:**",
        "columns": ["mean", "std", "worst"],
        "labels": {
            "bayesian": "bayesian",
            "random": "random",
            "no_new_experiments": "no new experiments",
        },
    },
]


def clean(cell):
    """A README cell without its emphasis markers."""
    return cell.replace("**", "").replace("*", "").strip()


def number(text):
    """The cell's value, or None if it holds something else (— , '2 of 15')."""
    try:
        return float(clean(text))
    except ValueError:
        return None


def readme_table(lines, anchor):
    """Rows of the first markdown table after `anchor`, as label -> cells."""
    start = next((i for i, line in enumerate(lines) if anchor in line), None)
    if start is None:
        raise LookupError(f"anchor not found in README: {anchor!r}")

    rows, seen_table = {}, False
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            if seen_table:
                break
            continue
        seen_table = True
        cells = [c for c in stripped.strip("|").split("|")]
        if set(clean("".join(cells))) <= {"-", ":"}:
            continue  # the |---| separator
        rows[clean(cells[0])] = cells[1:]
    if not rows:
        raise LookupError(f"no table after anchor {anchor!r}")
    return rows


def printed_table(text, section, n_columns):
    """Rows of the pandas block under a `=== section ===` header.

    Values are the last `n_columns` whitespace-separated tokens on a line; the
    label is whatever precedes them, so labels containing spaces and digits
    ("10 rounds of 1") survive.
    """
    header = next((i for i, line in enumerate(text)
                   if line.startswith("===") and section in line), None)
    if header is None:
        raise LookupError(f"section not found in the evaluation output: {section!r}")

    rows = {}
    for line in text[header + 1:]:
        if line.startswith("==="):
            break
        tokens = line.split()
        if len(tokens) <= n_columns:
            continue  # column names, the index name, blank lines
        values = [number(t) for t in tokens[-n_columns:]]
        if any(v is None for v in values):
            continue
        label = " ".join(tokens[:-n_columns])
        if label:
            rows[label] = values
    if not rows:
        raise LookupError(f"no rows parsed under section {section!r}")
    return rows


def compare(check, output_lines, readme_lines, tolerance):
    """Report lines for one table, and how many figures moved."""
    fresh = printed_table(output_lines, check["section"], len(check["columns"]))
    stored = readme_table(readme_lines, check["anchor"])

    report, moved = [], 0
    for printed_label, readme_label in check["labels"].items():
        if printed_label not in fresh:
            raise LookupError(f"row {printed_label!r} missing from the run")
        if readme_label not in stored:
            raise LookupError(f"row {readme_label!r} missing from the README")

        cells = stored[readme_label]
        for i, (column, value) in enumerate(zip(check["columns"], fresh[printed_label])):
            if i >= len(cells):
                raise LookupError(f"README row {readme_label!r} has too few cells")
            was = number(cells[i])
            if was is None:
                report.append(f"  ?  {readme_label:<22} {column:<7} "
                              f"README holds {clean(cells[i])!r}, run gives {value}")
                continue
            if abs(was - value) <= tolerance:
                report.append(f"  ok {readme_label:<22} {column:<7} {value}")
            else:
                moved += 1
                report.append(f"  CHANGED {readme_label:<18} {column:<7} "
                              f"{was} -> {value}  ({value - was:+.3f})")
    return report, moved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path,
                        help="file holding the evaluation run's stdout")
    parser.add_argument("--readme", type=Path, default=REPO / "README.md")
    parser.add_argument("--tolerance", type=float, default=0.0005,
                        help="rounding slack only; the runs are seeded")
    args = parser.parse_args()

    output_lines = args.output.read_text().splitlines()
    readme_lines = args.readme.read_text().splitlines()

    total_moved, failures = 0, 0
    for check in CHECKS:
        print(f"\n{check['name']}")
        try:
            report, moved = compare(check, output_lines, readme_lines, args.tolerance)
        except LookupError as exc:
            failures += 1
            print(f"  COULD NOT CHECK: {exc}")
            continue
        total_moved += moved
        print("\n".join(report))

    print("\n" + "-" * 60)
    if failures:
        print(f"{failures} table(s) could not be read -- fix CHECKS in this script.")
    print(f"{total_moved} figure(s) moved."
          if total_moved else "Every checked figure matches the README.")
    print("The README's other tables have no committed script; see SKILL.md step 4.")

    return 2 if failures else (1 if total_moved else 0)


if __name__ == "__main__":
    sys.exit(main())
