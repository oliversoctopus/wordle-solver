"""The regime table and the pool-exhaustion arithmetic.

Backs README *The regime the defaults describe* and SOLVER_EXPLAINED
*Not all words are equally likely*.  The closing block is what each prior
implies about the repeat rate, which is why the two priors turn out to
need each other -- SOLVER_EXPLAINED *Do the two priors need each other?* --
it needs the weights but no solver, so it stays a seconds-long script.
"""


import numpy as np

import common
from priors import (DEFAULT_NONCURATED_PROB, DEFAULT_REPEAT_PROB, PriorConfig,
                    RECENT_PUZZLES, build_weights)
from wordle_data import load_data

sol = common.solutions()
words = [r["solution"] for r in sol]
curated = set(common.load("wordles.json"))
wordlebot = common.load("wordlebot_weights.json")
N = len(words)

seen, is_repeat = set(), []
for w in words:
    is_repeat.append(w in seen)
    seen.add(w)
off_list = [w not in curated for w in words]

common.header("regime table")
print(f"{N} answers, through Wordle #{common.puzzle_no(sol[-1], N-1)} "
      f"({sol[-1]['print_date']})")
print()
print(f"  {'window':38s} {'puzzles':>8s} {'repeat':>9s} {'offlist|not repeat':>20s}")


def row(lo, hi, label):
    n = hi - lo
    rep = sum(is_repeat[lo:hi])
    nonrep = [j for j in range(lo, hi) if not is_repeat[j]]
    off = sum(off_list[j] for j in nonrep)
    print(f"  {label:38s} {n:8d} {100*rep/n:8.2f}% {100*off/len(nonrep):19.2f}%")
    return n, 100 * rep / n, 100 * off / len(nonrep), off, len(nonrep)


start = common.regime_start(sol)
end2025 = sum(1 for r in sol if r["print_date"] < "2026-01-01")
regime_no = common.puzzle_no(sol[start], start)
mid = start + (N - start) // 2
table, rates = [], {}
for key, (lo, hi, label, shown) in {
        "early": (0, end2025, "2021-2025", "2021\u20132025"),
        "since": (start, N, f"since #{regime_no} ({common.REGIME_DATE})",
                  f"since Wordle #{regime_no} ({common.REGIME_DATE})"),
        "first_half": (start, mid, "  its first half", "its first half"),
        "second_half": (mid, N, "  its second half", "its second half"),
        "recent": (N - RECENT_PUZZLES, N, f"last {RECENT_PUZZLES}",
                   f"**last {RECENT_PUZZLES}**"),
        "last50": (N - 50, N, "last 50", "last 50"),
        "last25": (N - 25, N, "last 25", "last 25"),
        "all": (0, N, "all time", "all time")}.items():
    n, rep, off, events, nonrep = row(lo, hi, label)
    rates[key] = (rep, off)
    common.record(f"{key}.puzzles", n)
    common.record(f"{key}.repeat", rep)
    common.record(f"{key}.offlist", off)
    # the binomial error on the off-list rate, in points
    common.record(f"{key}.offlist_events", events)
    common.record(f"{key}.nonrepeats", nonrep)
    common.record(f"{key}.offlist_se",
                  100 * np.sqrt(off / 100 * (1 - off / 100) / nonrep))
    bold = key == "recent"
    cells = [f"{n:,}", f"{rep:.2f}%" if key == "early" else f"{rep:.1f}%",
             f"{off:.2f}%" if key == "early" else f"{off:.1f}%"]
    if bold:
        cells = [f"**{c}**" for c in cells]
    table.append((shown, *cells))
common.record("table", common.md_table(
    ["window", "puzzles", "repeat rate", "off-list \\| not a repeat"], table))
common.record("answers", N)
common.record("last_no", common.puzzle_no(sol[-1], N - 1))
common.record("last_date", sol[-1]["print_date"])
common.record("regime_no", regime_no)

common.header("the curated pool is running out")
used = {w for w in words if w in curated}
first_date = {}
for r in sol:
    first_date.setdefault(r["solution"], r["print_date"])


def fresh_per_year(lo):
    """First uses of curated words per year from puzzle `lo` on, one a day."""
    fresh = sum(1 for r in sol[lo:]
                if r["solution"] in curated
                and first_date[r["solution"]] == r["print_date"])
    return fresh / (N - lo) * 365


# projected at the window the off-list default is set on
regime_rate = fresh_per_year(start)
rate = fresh_per_year(N - RECENT_PUZZLES)
remaining = len(curated) - len(used)
print(f"curated used            {len(used)} of {len(curated)}")
print(f"still unused            {remaining}")
print(f"fresh consumed / year   {regime_rate:.0f}   (since the regime began)")
print(f"                        {rate:.0f}   (over the last {RECENT_PUZZLES})")
print(f"years of pool left      {remaining/rate:.1f}   (at the last {RECENT_PUZZLES}'s rate)")
print(f"distinct words used     {len(seen)}   <- the repeat group's size")
common.record("curated_used", len(used))
common.record("curated_unused", remaining)
common.record("regime_fresh_per_year", regime_rate)
common.record("fresh_per_year", rate)
common.record("years_left", remaining / rate)
common.record("distinct_used", len(seen))

common.header("arm sizes and the regime mixture")
reps = common.repeat_events(words)
offs = common.offlist_events(words, curated)
rep_rate = sum(1 for i, _, _ in reps if i >= start) / (N - start)
off_rate = sum(1 for i, _ in offs if i >= start) / (N - start)
print(f"repeat events           {len(reps)}")
print(f"off-list events         {len(offs)}")
common.record("repeat_events", len(reps))
common.record("offlist_events", len(offs))
common.record("mixture", f"{100*rep_rate:.1f}% / {100*off_rate:.1f}% / "
                         f"{100*(1-rep_rate-off_rate):.1f}%")
common.record("mixture.repeat", 100 * rep_rate)
common.record("mixture.offlist", 100 * off_rate)
common.record("mixture.fresh", 100 * (1 - rep_rate - off_rate))
print(f"still-unused curated    {remaining}")
print(f"regime mixture          {100*rep_rate:.1f}% / {100*off_rate:.1f}% / "
      f"{100*(1-rep_rate-off_rate):.1f}%")

common.header("what each prior implies about the two rates")
print("  the mass it puts on the already-used words, and on the non-curated\n"
      "  ones given not a repeat -- the same conditioning the two rates are\n"
      "  defined with.  No solver in this, just the weights.\n")

data = load_data(mask_last=0, with_feedback_table=False)
is_used = np.array([w in seen for w in data.all_words])
is_curated = np.array([w in curated for w in data.all_words])
print(f"  {'prior':14s} {'repeat':>9s} {'offlist|not repeat':>21s}")
implied = []
for label, config in [
        ("none", PriorConfig(repeat=False, curation=False)),
        ("curation only", PriorConfig(repeat=False)),
        ("repeat only", PriorConfig(curation=False)),
        ("both", PriorConfig())]:
    w = build_weights(data, config)
    unused = w[~is_used].sum()
    print(f"  {label:14s} {100*w[is_used].sum():8.1f}% "
          f"{100*w[~is_used & ~is_curated].sum()/unused:20.1f}%")
    key = label.replace(" ", "_")
    common.record(f"implied.{key}.repeat", 100 * w[is_used].sum())
    common.record(f"implied.{key}.offlist",
                  100 * w[~is_used & ~is_curated].sum() / unused)
    implied.append((label, f"{100*w[is_used].sum():.1f}%",
                    f"{100*w[~is_used & ~is_curated].sum()/unused:.1f}%"))

# the observed pairs: the regime and recent rows of the table above, restated
nonrep = [j for j in range(start, N) if not is_repeat[j]]
obs_off = sum(off_list[j] for j in nonrep) / len(nonrep)
print(f"\n  {'observed':14s} {100*rep_rate:8.1f}% {100*obs_off:20.1f}%   over the "
      f"regime's {N - start} puzzles")
implied.append(("*observed, the regime*", f"*{100*rep_rate:.1f}%*",
                f"*{100*obs_off:.1f}%*"))
recent_rep, recent_off = rates["recent"]
print(f"  {'observed':14s} {recent_rep:8.1f}% {recent_off:20.1f}%   over the "
      f"last {RECENT_PUZZLES}")
implied.append((f"*observed, the last {RECENT_PUZZLES}*", f"*{recent_rep:.1f}%*",
                f"*{recent_off:.1f}%*"))
common.record("implied_table", common.md_table(
    ["prior", "implied repeat rate", "implied off-list rate, given not a repeat"],
    implied))
common.record("used_share", 100 * is_used.sum() / len(is_used))
common.record("used_words", int(is_used.sum()))

# the per-word weights the calibration paragraphs quote, under the shipped
# prior and under curation alone
listed = np.array([w in wordlebot for w in data.all_words])
for label, config in (("", PriorConfig()), ("curation_only.", PriorConfig(repeat=False))):
    w = build_weights(data, config)
    common.record(f"weight.{label}used", float(w[is_used].mean()))
    common.record(f"weight.{label}fresh", float(w[is_curated & ~is_used].mean()))
    common.record(f"weight.{label}offlist_listed",
                  float(w[~is_curated & listed].mean()))

# the three groups' shares of the shipped prior, the defaults against the
# full record, and the letter the empty board's frequency list opens with
w = build_weights(data, PriorConfig())
common.record("share.used", 100 * float(w[is_used].sum()))
common.record("share.fresh", 100 * float(w[is_curated & ~is_used].sum()))
common.record("share.offlist", 100 * float(w[~is_curated].sum()))
all_rep, all_off = rates["all"]
common.record("default_over_all.repeat", 100 * DEFAULT_REPEAT_PROB / all_rep)
common.record("default_over_all.offlist",
              100 * DEFAULT_NONCURATED_PROB / all_off)
common.record("letter_e", 100 * float(sum(
    w[i] for i, word in enumerate(data.all_words) if "e" in word)))
print("\n  Each prior is wildly wrong about the rate the *other* one governs,")
print("  which is why neither is worth much alone.")
