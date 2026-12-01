"""A section quoting a finding says when the finding was measured.

A finding is a script `refresh.LIVE` does not rerun, so its figures can sit
beside live ones and differ.  Each section of README.md and SOLVER_EXPLAINED.md
that binds a figure to one must also bind that script's `measured` date, or
waive it with `<!--undated script-->`.  Timing probes measure the machine and
are exempt.  analysis/README.md *Rerunning them* has the rule, and its
table of findings dates every script a row names by that script's own run.
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import refresh  # noqa: E402

DOCS = ("README.md", "SOLVER_EXPLAINED.md")
# scripts whose figures are wall clocks, which no live figure states
TIMING = {"timing", "table_layout", "fused_gain", "ablations"}
LIVE = {script for script, _, _ in refresh.LIVE} | {"site_size"}

BOUND = re.compile(r"<!--(?:n|s|table|u) ([a-z_0-9]+)\.([a-z_0-9.]+)")
WAIVED = re.compile(r"<!--undated ([a-z_0-9 ]+)-->")


def sections(text):
    """``(heading, body)`` for every heading, the body running to the next."""
    out, heading, lines = [], "(top)", []
    for line in text.split("\n"):
        if line.startswith("#"):
            out.append((heading, "\n".join(lines)))
            heading, lines = line.strip("# "), []
        else:
            lines.append(line)
    out.append((heading, "\n".join(lines)))
    return out


def missing(body):
    """Findings this section quotes without their date or a waiver."""
    quoted, dated = set(), set()
    for script, key in BOUND.findall(body):
        if key == "measured":
            dated.add(script)
        elif script not in LIVE and script not in TIMING:
            quoted.add(script)
    for names in WAIVED.findall(body):
        dated.update(names.split())
    return sorted(quoted - dated)


TABLE_ROW = re.compile(r"^\|(.*)\| <!--s ([a-z_0-9]+)\.measured-->", re.M)
SCRIPT = re.compile(r"`([a-z_0-9]+)\.py")


def measured(script):
    """The date in a script's results file, or None without one."""
    path = os.path.join(ROOT, "analysis", "results", f"{script}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as file:
        return json.load(file)["values"].get("measured")


def misdated_rows():
    """Rows of the findings table naming a script measured on another date."""
    with open(os.path.join(ROOT, "analysis", "README.md"), encoding="utf-8") as file:
        text = file.read()
    out = []
    for names, bound in TABLE_ROW.findall(text):
        for script in SCRIPT.findall(names):
            if measured(script) != measured(bound):
                out.append(f"{script} ({measured(script)}) under {bound}'s date "
                           f"({measured(bound)})")
    return out


def main():
    bad = 0
    for row in misdated_rows():
        print(f"  analysis/README.md: {row}")
        bad += 1
    for doc in DOCS:
        with open(os.path.join(ROOT, doc), encoding="utf-8") as file:
            text = file.read()
        for heading, body in sections(text):
            for script in missing(body):
                print(f"  {doc}: *{heading}* quotes {script} with no date")
                bad += 1
    if bad:
        print(f"{bad} undated or misdated")
        return 1
    print("every section quoting a finding dates it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
