"""Assemble docs/model_b/MODEL_B_REPORT.md from scripts/model_b/report_template.md + docs/model_b/data/results_tables.md, so that every table in the report is
generated from the saved harness JSON (numbers are never typed by hand).

    python scripts/model_b/summarize_all.py && python scripts/model_b/build_report.py

Template tokens:  {{T:<heading prefix>}}  -> the matching table block from results_tables.md.   '@@NAME@@' marks a value still to be filled; the build refuses to finish while one remains.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def main() -> int:
    tpl = open(os.path.join(HERE, "report_template.md"), encoding="utf-8").read()
    tables = open(os.path.join(ROOT, "docs", "model_b", "data", "results_tables.md"), encoding="utf-8").read()
    chunks = [c.strip() for c in re.split(r"\n(?=### )", tables) if c.lstrip().startswith("###")]

    def sub(m):
        key = m.group(1).strip()
        for c in chunks:
            if c.startswith("### " + key):
                return c
        raise SystemExit(f"table not found for token: {key!r}")

    out = re.sub(r"\{\{T:([^}]+)\}\}", sub, tpl)
    left = sorted(set(re.findall(r"@@[A-Z0-9_]+@@", out)))
    if left:
        print("unfilled placeholders:", left)
        return 1
    dst = os.path.join(ROOT, "docs", "model_b", "MODEL_B_REPORT.md")
    open(dst, "w", encoding="utf-8", newline="\n").write(out)
    print("wrote", dst, f"({len(out)} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
