"""The two tables in README *Results*, replayed over every possible answer.

Part one scores every archived form under the shipped prior; part two plays
each prior combination in both modes.  Both weight by the prior in question,
so the means are computed and the gaps carry no sampling error.  Neither
refits: run `wordle_solver.py train` first if the fits are stale.
"""

import argparse
import json
import os

import numpy as np

import common
import estimator
from priors import PriorConfig
from solver import DERIVED_WIN_BONUS, ENTROPY, EXPECTED, WordleSolver
from wordle_data import (MAX_GUESSES, N_PATTERNS, WIN_PATTERN, load_data,
                         num_to_feedback)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--part", choices=("forms", "priors", "both"), default="both")
common.add_prior_filter(parser)
args = parser.parse_args()
data = load_data()


def archived(config, form):
    path = estimator.form_cache_path(config, form)
    if not os.path.exists(path):
        return None
    with open(path, "r") as file:
        return json.load(file)


def signed(x, places):
    """A table cell with its sign, and a true minus sign."""
    return f"{x:+.{places}f}".replace("-", "−")


def opening_of(solver):
    guess, _ = solver.best_guess(solver.all_candidates(), MAX_GUESSES)
    return solver.data.all_words[guess]


if args.part in ("forms", "both"):
    config = PriorConfig()
    common.header(f"forms under {config.describe()}")
    print("  every word as the answer, weighted by this prior; exact\n")

    runs, meta, weights = {}, {}, None
    rmse, expression = {}, {}
    alone = {}  # form -> (f's own opening, its objective) where that is not the pin
    for form in sorted(estimator.FORMS):
        record = archived(config, form)
        if record is None:
            continue
        solver = WordleSolver(config=config, params=record["params"], form=form,
                              openings=estimator.openings_of(record, False, data))
        weights = solver.weights
        runs[form] = common.every_answer(solver)
        # the opening it plays under this record, not the one it was fitted with
        meta[form] = (f"{record.get('terms_used')}/{len(record.get('terms', []))}",
                      opening_of(solver))
        rmse[form] = record.get("fit_rmse", float("nan"))
        expression[form] = common.pretty(estimator.FORMS[form].description)
        # the same fit left to choose its own opening
        unpinned = WordleSolver(config=config, params=record["params"],
                                form=form, openings=[])
        if opening_of(unpinned) != meta[form][1]:
            lengths = common.every_answer(unpinned)
            alone[form] = (opening_of(unpinned), common.objective(
                *common.exact_stats(lengths, unpinned.weights)))

    greedy = WordleSolver(config=config, mode=ENTROPY)
    runs["greedy entropy"] = common.every_answer(greedy)
    meta["greedy entropy"] = ("--", opening_of(greedy))

    # the reference that needs no fit: greedy entropy paying for the win chance
    priced = WordleSolver(config=config, mode=ENTROPY, win_bonus=DERIVED_WIN_BONUS)
    label = f"IG + {DERIVED_WIN_BONUS:g}*p_win"
    runs[label] = common.every_answer(priced)
    meta[label] = ("--", opening_of(priced))

    # (objective, mean, loss) per form, ranked by the objective
    scored = {}
    for f in runs:
        mean, loss = common.exact_stats(runs[f], weights)
        scored[f] = (common.objective(mean, loss), mean, loss)
    best = min(scored, key=lambda f: scored[f][0])
    print(f"  {'form':15s} {'terms':>6s} {'opening':>8s} {'objective':>9s} "
          f"{'vs best':>9s} {'mean':>8s} {'loss prob':>10s}")
    for form in sorted(scored, key=lambda f: scored[f][0]):
        objective, mean, loss = scored[form]
        print(f"  {form:15s} {meta[form][0]:>6s} {meta[form][1]:>8s} "
              f"{objective:9.4f} {objective - scored[best][0]:+9.4f} "
              f"{mean:8.4f} {loss * 100:9.4f}%")
    print(f"\n  best: {best}")

    order = sorted(scored, key=lambda f: scored[f][0])
    table = []
    for form in order:
        objective, mean, loss = scored[form]
        gap = objective - scored[best][0]
        table.append((common.pretty(form), expression.get(form, "\u2014"),
                      meta[form][0].replace("--", "\u2014"), meta[form][1],
                      f"{objective:.4f}", f"+{gap:.4f}" if form != best else "\u2014",
                      f"{mean:.4f}", f"{loss * 100:.4f}%"))
    common.record("forms_table", common.md_table(
        ["form", "expression", "terms", "opening", "objective", "vs. best",
         "mean", "loss probability"], table))
    common.record("best_form", best)
    common.record("shortlist", estimator.OPENING_SHORTLIST)
    for form, (word, objective) in alone.items():
        print(f"  {form} left to f opens {word}: objective {objective:.4f}, "
              f"{objective - scored[form][0]:+.4f} against its pinned opening")
    named = [f"`{f}`" for f in sorted(alone)]
    common.record("alone.forms", ", ".join(named[:-1]) + " and " + named[-1]
                  if len(named) > 1 else "".join(named))
    common.record("alone.words", ", ".join(sorted({w for w, _ in alone.values()})))
    costs = [objective - scored[f][0] for f, (_, objective) in alone.items()]
    if costs:
        common.record("alone.cost_lo", min(costs))
        common.record("alone.cost_hi", max(costs))
    fitted = [f for f in order if f in rmse]
    same = [f for f in fitted if meta[f][1] == meta[best][1]]
    common.record("same_opening", len(same))
    common.record("same_opening_spread", scored[same[-1]][0] - scored[best][0])
    entropy = scored["greedy entropy"]
    # these two are in means, the units of the split they head
    common.record("ig_over_entropy", entropy[1] - scored[label][1])
    common.record("ig_loss_ratio", scored[label][2] / entropy[2])
    common.record("entropy_gap", entropy[1] - scored[best][1])
    common.record("rmse_lo", min(rmse[f] for f in same))
    common.record("rmse_hi", max(rmse[f] for f in same))
    # the worst fit of the nine, and how it plays
    worst = max(fitted, key=rmse.get)
    common.record("worst_fit.form", f"`{worst}`")
    common.record("worst_fit.rmse", rmse[worst])
    common.record("worst_fit.gap", scored[worst][0] - scored[best][0])
    common.record("invonly_gap", scored["invonly"][0] - scored[best][0])

    # the fitted curve SOLVER_EXPLAINED section 6 reads: the spline under the
    # shipped shapes, and the same form under flat shapes beside it
    sizes = (2, 4, 16, 100, 1000, 12947)
    rows = []
    for label, cfg in (("shipped shapes", PriorConfig()),
                       ("flat shapes", PriorConfig(repeat_shape="uniform",
                                                   curation_shape="uniform"))):
        # the fit in play, which promote may have kept over the newer archive
        record = estimator.load_record(cfg)
        if record is None or record.get("form") != "spline":
            record = archived(cfg, "spline")
        if record is None:
            continue
        params = np.array(record["params"])
        values = [float(estimator.f_value(np.array([n]), params, "spline")[0])
                  for n in sizes]
        cells = [f"{v:.2f}" for v in values]
        if label == "shipped shapes":
            cells = [f"**{c}**" for c in cells]
            terms = [f"{params[0]:.3f}", f"{params[1]:.3f}\u00b7x"]
            slopes, slope = [params[1]], params[1]
            # a hinge that prints as 0.000 is no bend, so it is left out
            for knot, coef in zip((2, 4, 6, 8), params[2:]):
                if round(coef, 3) != 0.0:
                    sign = "\u2212" if coef < 0 else "+"
                    terms.append(f"{sign} {abs(coef):.3f}\u00b7(x\u2212{knot})\u208a")
                    slope += coef
                    slopes.append(slope)
            common.record("spline.equation", " ".join(
                [terms[0], "+", terms[1]] + terms[2:]))
            common.record("spline.bends", len(slopes) - 1)
            common.record("spline.slopes", ", ".join(f"{x:.3f}" for x in slopes))
            common.record("spline.final_slope", float(slopes[-1]))
            common.record("spline.last_knot", max(
                k for k, c in zip((2, 4, 6, 8), params[2:]) if round(c, 3) != 0.0))
        else:
            common.record("flat_spline.f1000", values[4])
            common.record("flat_spline.f16", values[2])
            common.record("flat_spline.top_hinge", float(params[-1]))
        rows.append((f"`f(n)`, {label}", *cells))
    common.record("fn_table", common.md_table(
        ["n"] + [f"{n:,}" for n in sizes], rows))

if args.part in ("priors", "both"):
    common.header("prior combinations, both modes")
    print("  every word as the answer, weighted by that row's own prior, so the "
          "rows are\n  not comparable to each other; both modes in a row are "
          "exact under it\n")
    print(f"  {'priors':14s} {'opening':>8s} {'entropy':>9s} {'expected':>9s} "
          f"{'solved':>8s} {'form':>11s}")
    rows, table = [], []
    for label, config in common.filter_priors([
        ("none", PriorConfig(repeat=False, curation=False)),
        ("curation only", PriorConfig(repeat=False)),
        ("repeat only", PriorConfig(curation=False)),
        ("both", PriorConfig()),
    ], args):
        means = {}
        for mode in (ENTROPY, EXPECTED):
            solver = WordleSolver(config=config, mode=mode)
            means[mode] = common.exact_stats(common.every_answer(solver),
                                             solver.weights)
            if mode == EXPECTED:
                opening, form = opening_of(solver), solver.form.name
        # the linear form is entropy plus the bonus: left to its own opening it
        # gives the bonus, pinned it adds the opening, and the rest is curvature
        record = archived(config, "loglinear")
        straight = {}
        for pinned in (False, True):
            linear = WordleSolver(config=config, params=record["params"],
                                  form="loglinear",
                                  openings=(estimator.openings_of(record, False, data)
                                            if pinned else []))
            straight[pinned] = common.exact_stats(common.every_answer(linear),
                                                  linear.weights)[0]
        rows.append((label, means[ENTROPY][0], straight[False], straight[True],
                     means[EXPECTED][0]))
        shown = f"**{label} (the default)**" if label == "both" else label
        table.append((shown, form, opening, f"{means[ENTROPY][0]:.4f}",
                      f"{means[EXPECTED][0]:.4f}",
                      f"{(1 - means[EXPECTED][1]) * 100:.2f}%"))
        key = label.replace(" ", "_")
        common.record(f"{key}.gain", means[ENTROPY][0] - means[EXPECTED][0])
        common.record(f"{key}.opening", opening)
        common.record(f"{key}.form", form)
        common.record(f"{key}.expected", means[EXPECTED][0])
        common.record(f"{key}.entropy", means[ENTROPY][0])
        print(f"  {label:14s} {opening:>8s} {means[ENTROPY][0]:9.4f} "
              f"{means[EXPECTED][0]:9.4f} {(1 - means[EXPECTED][1]) * 100:7.2f}% "
              f"{form:>11s}")

    common.header("what the gap between the two modes is made of")
    print("  the linear f is greedy entropy plus the possible-answer bonus;\n"
          "  pinning its opening, then curving it, split the rest\n")
    print(f"  {'priors':14s} {'entropy':>9s} {'linear':>9s} {'pinned':>9s} "
          f"{'best':>9s} {'bonus':>9s} {'opening':>9s} {'curvature':>10s}")
    split = []
    for label, entropy, loose, straight, best in rows:
        print(f"  {label:14s} {entropy:9.4f} {loose:9.4f} {straight:9.4f} "
              f"{best:9.4f} {entropy - loose:+9.4f} {loose - straight:+9.4f} "
              f"{straight - best:+10.4f}")
        split.append((label, f"{entropy:.4f}", f"{loose:.4f}", f"{straight:.4f}",
                      f"{best:.4f}", signed(entropy - loose, 4),
                      signed(loose - straight, 4), signed(straight - best, 4)))
        key = label.replace(" ", "_")
        common.record(f"{key}.bonus", entropy - loose)
        common.record(f"{key}.pin", loose - straight)
        common.record(f"{key}.curvature", straight - best)
    common.record("priors_table", common.arm_table(
        ["priors", "form", "opening", "entropy mean", "expected mean",
         "solve rate"], table, "priors_table"))
    common.record("split_table", common.arm_table(
        ["priors", "entropy", "linear", "linear, pinned", "best", "bonus",
         "opening", "curvature"], split,
        "split_table"))
    # the same rows as SOLVER_EXPLAINED sections 4 and 6 lay them out
    order = ["none", "repeat only", "curation only", "both"]
    by_label = {label: (e, l, p, b) for label, e, l, p, b in rows}
    bold = lambda label, cells: (  # noqa: E731
        (f"**{label} (the default)**", *(f"**{c}**" for c in cells))
        if label == "both" else (label, *cells))
    common.record("entropy_table", common.arm_table(
        ["priors on", "greedy entropy"],
        [(label, f"{by_label[label][0]:.2f}") for label in order if label in by_label],
        "entropy_table"))
    common.record("bonus_table", common.arm_table(
        ["priors on", "possible-answer bonus", "the opening", "curvature in `f`"],
        [bold(label, (signed(by_label[label][0] - by_label[label][1], 3),
                      signed(by_label[label][1] - by_label[label][2], 3),
                      signed(by_label[label][2] - by_label[label][3], 3)))
         for label in order if label in by_label], "bonus_table"))
    # `none` reads no answer record, so a run that dropped it keeps its bonus
    none_bonus = (by_label["none"][0] - by_label["none"][1]
                  if "none" in by_label else common.last("none.bonus"))
    common.record("bonus_ratio",
                  (by_label["both"][0] - by_label["both"][1]) / none_bonus)

# the loop's latest run, from the archives since a fit in play can be older:
# the default prior's rounds and the round counts across the five priors
common.header("the rounds the latest fits took")
# each round's deadline-free mean over every answer, which the seed has too
history = [h["rollout_mean_guesses"]
           for h in archived(PriorConfig(), estimator.DEFAULT_FORM)["history"]]
print(f"  default prior: " + " -> ".join(f"{m:.2f}" for m in history))
common.record("rounds.seed", history[0])
common.record("rounds.iter1", history[1])
common.record("rounds.iter2", history[2])
fitted = [PriorConfig(repeat=False, curation=False), PriorConfig(repeat=False),
          PriorConfig(curation=False), PriorConfig(),
          PriorConfig(curation_shape="frequency")]
iterations = [archived(c, estimator.DEFAULT_FORM)["iterations"] for c in fitted]
print(f"  rounds per prior: {min(iterations)} to {max(iterations)} "
      f"over {len(fitted)} priors")
common.record("rounds.min", min(iterations))
common.record("rounds.max", max(iterations))
common.record("rounds.priors", len(fitted))

# the partition SOLVER_EXPLAINED opens with: one guess against the whole list
common.header("the buckets `crane` makes of the whole list")
counts = np.bincount(data.feedback_table[data.word2ind["crane"]], minlength=N_PATTERNS)
order = np.argsort(-counts, kind="stable")
rows = [(f"`{num_to_feedback(int(p))}`", f"{int(counts[p]):,}") for p in order[:3]]
rows += [("…", f"({int((counts > 0).sum())} non-empty buckets)"),
         ("`GGGGG`", f"{int(counts[WIN_PATTERN])} (`crane` itself)")]
for pattern, size in rows:
    print(f"  {pattern:10s} {size}")
common.record("crane.buckets", int((counts > 0).sum()))
common.record("crane.table", common.md_table(["pattern", "candidates"], rows))
