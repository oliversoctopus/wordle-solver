"""Shared loading for the measurement scripts.

Importing this puts the project root and this directory on ``sys.path``, so the
scripts can be run from anywhere:

    python analysis/repeat_shapes.py
"""

import atexit
import copy
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# both, so the scripts import the same way whether they are run as
# `python analysis/foo.py` or reached as `analysis.common` from tests/
for path in (ROOT, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

from priors import (WORDLEBOT_SNAPSHOT_DATE,  # noqa: E402  -- needs the path above
                    depends_on_answer_record)
from wordle_data import MAX_GUESSES, write_json, wordle_core  # noqa: E402  -- likewise

DATA = os.path.join(ROOT, "data")

# the first repeat in Wordle's history, and the start of the current regime
REGIME_DATE = "2026-02-02"
# the Wayback snapshot the WordleBot list is validated against; `wordlebot.py`
# fetches it and names the file, so the date is not written down twice
SNAPSHOT_DATE = WORDLEBOT_SNAPSHOT_DATE


def add_prior_filter(parser):
    """The flag that drops the arms an extended answer record cannot have moved."""
    parser.add_argument("--repeat-only", action="store_true",
                        help="sweep only the priors whose weights read the "
                             "answer record, i.e. skip the repeat-off arms, "
                             "which solutions.py --write cannot move")
    return parser


def keep_prior(config, args):
    """Whether ``--repeat-only`` keeps this arm."""
    return (not getattr(args, "repeat_only", False)
            or depends_on_answer_record(config))


def filter_priors(items, args):
    """The arms to sweep, given configs or (label, config) pairs.

    Says which it dropped, so a table assembled from two runs says so in both.
    """
    items = list(items)
    if not getattr(args, "repeat_only", False):
        return items
    kept = [it for it in items
            if keep_prior(it[1] if isinstance(it, tuple) else it, args)]
    if not kept:
        raise SystemExit("--repeat-only left nothing to sweep")
    _DROPPED.extend(it for it in items if it not in kept)
    print(f"--repeat-only: {len(kept)} of {len(items)} arms; the rest do not "
          f"read the answer record, so their last figures still stand\n")
    return kept


def load(name):
    with open(os.path.join(DATA, name), "r") as file:
        return json.load(file)


def solutions():
    return load("solutions.json")


def answers():
    return [row["solution"] for row in solutions()]


def puzzle_no(row, index):
    """Wordle's puzzle number.  The pre-NYT rows carry no day count."""
    return row.get("days_since_launch", index) + 1


def regime_start(sol=None):
    sol = sol or solutions()
    return next(i for i, r in enumerate(sol) if r["print_date"] == REGIME_DATE)


def repeat_events(words=None):
    """(when, word, first_used) for every answer that had already been used."""
    words = words if words is not None else answers()
    first, events = {}, []
    for i, word in enumerate(words):
        if word in first:
            events.append((i, word, first[word]))
        else:
            first[word] = i
    return events


def fresh_events(words=None, curated=None, start=None):
    """(when, word) for every first use of a curated word, from `start` on.

    Cut to the regime where the other two arms are not, because a fresh curated
    answer is most of every era and the pre-regime ones would be scored under a
    prior with no repeat events in it at all.
    """
    words = words if words is not None else answers()
    curated = curated if curated is not None else set(load("wordles.json"))
    start = regime_start() if start is None else start
    seen, events = set(words[:start]), []
    for i in range(start, len(words)):
        if words[i] not in seen and words[i] in curated:
            events.append((i, words[i]))
        seen.add(words[i])
    return events


def offlist_events(words=None, curated=None):
    """(when, word) for every first use of a word off the curated list."""
    words = words if words is not None else answers()
    curated = curated if curated is not None else set(load("wordles.json"))
    seen, events = set(), []
    for i, word in enumerate(words):
        if word not in seen and word not in curated:
            events.append((i, word))
        seen.add(word)
    return events


def state_at(words, t):
    """First-use index of every word used before t, and the repeats before t."""
    first, prior = {}, []
    for i, word in enumerate(words[:t]):
        if word in first:
            prior.append((i, first[word]))
        else:
            first[word] = i
    return first, prior


def paired(a, b):
    """Mean difference and its standard error, for two paired sequences."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), d


def as_of(data, t):
    """``data`` with its answer history cut to strictly before puzzle t."""
    view = copy.copy(data)
    view.past_solutions = data.past_solutions[:max(t, 0)]
    return view


def every_answer(solver, max_guesses=MAX_GUESSES):
    """Guesses taken with each of the 12,947 words in turn as the answer.

    The solver is deterministic, so this is the entire sample space, not a
    draw from it.  A loss counts as one guess over the limit, the convention
    every measured result here uses.  `game::every_answer_across_cores`.
    """
    return solver.every_answer(max_guesses)


def exact_stats(lengths, weights, max_guesses=MAX_GUESSES):
    """Prior-weighted mean and loss probability -- computed, not estimated."""
    lost = lengths > max_guesses
    return float(weights @ lengths), float(weights[lost].sum())


def objective(mean, loss, loss_penalty=wordle_core.DEFAULT_LOSS_PENALTY):
    """What the search minimizes, from `exact_stats`' mean and loss: each loss
    costs ``loss_penalty`` over the guesses spent.  README *The penalty*."""
    return wordle_core.objective(mean, loss, loss_penalty)


# ------------------------------------------------- positions and their values
# what a position is worth, played out; shared by lookahead_accuracy.py and
# exact_decisions.py

# a deadline-free playout ends when one candidate is left, so this is a backstop
# against a bug rather than a real limit
PLAYOUT_CAP = 12


def collect_positions(solver, answers, keep):
    """Distinct positions from real games where ``keep(solver, candidates,
    turns_left)`` holds, and how many of the games reach each.

    Turn 1 is skipped: it is the same position in every game, and its value
    costs a playout per word in the list.
    """
    index, out, counts = {}, [], []
    for answer in answers:
        answer = int(answer)
        candidates = solver.all_candidates()
        for turn in range(1, MAX_GUESSES + 1):
            left = MAX_GUESSES - turn + 1
            if turn > 1 and keep(solver, candidates, left):
                key = candidates.tobytes()
                if key in index:
                    counts[index[key]] += 1
                else:
                    index[key] = len(out)
                    out.append((turn, candidates))
                    counts.append(1)
            guess, _ = solver.best_guess(candidates, left)
            if guess == answer:
                break
            candidates = solver.filter(guess, solver.feedback(guess, answer), candidates)
    return out, np.array(counts, dtype=float)


def playout(solver, candidates, answer, turns_left=None):
    """Guesses this solver's policy needs from here, with no deadline.  Given
    ``turns_left`` it plays to that deadline and returns the objective's cost:
    a loss is the turns spent plus the loss penalty."""
    cap = PLAYOUT_CAP if turns_left is None else turns_left
    for used in range(1, cap + 1):
        left = None if turns_left is None else turns_left - used + 1
        guess, _ = solver.best_guess(candidates, left)
        if guess == answer:
            return used
        candidates = solver.filter(guess, solver.feedback(guess, answer), candidates)
    return PLAYOUT_CAP if turns_left is None else turns_left + solver.core.loss_penalty


def position_value(solver, candidates):
    """Expected guesses from here under this policy: computed, not estimated."""
    weights = solver.weights[candidates]
    used = np.array([playout(solver, candidates, int(a)) for a in candidates],
                    dtype=float)
    return float(weights @ used / weights.sum())


def guess_value(solver, candidates, guess, turns_left=None):
    """True expected guesses from playing ``guess`` here, then following the
    solver's policy; given ``turns_left``, the objective under that deadline.
    Every guess is continued the same way, so the difference between two of
    them is the decision at this position and nothing else."""
    weights = solver.weights[candidates]
    used = np.empty(len(candidates), dtype=float)
    for i, answer in enumerate(candidates):
        answer = int(answer)
        if guess == answer:
            used[i] = 1.0
            continue
        rest = solver.filter(guess, solver.feedback(guess, answer), candidates)
        left = None if turns_left is None else turns_left - 1
        used[i] = 1.0 + playout(solver, rest, answer, left)
    return float(weights @ used / weights.sum())


def shortlist(solver, candidates, k):
    """The k best guesses by this solver's own heuristic score, best first."""
    pool = solver.guess_pool(candidates)
    scores = solver.score_all(candidates, pool=pool)
    order = np.argsort(scores)[:k]
    words = [int(i) if pool is None else int(pool[i]) for i in order]
    return words, scores[order]


def weighted(values, weights):
    """Weighted mean, i.e. the per-game figure rather than the per-position one."""
    w = np.asarray(weights, dtype=float)
    return float(np.asarray(values, dtype=float) @ w / w.sum())


def effective_support(weight):
    """2^H of a weight vector: how many equally likely words it spreads over."""
    p = np.asarray(weight, dtype=float)
    p = p / p.sum()
    return 2.0 ** -(p * np.log2(np.maximum(p, 1e-300))).sum()


def rank_correlation(x, y, draws=20000, seed=0):
    """Spearman's rho with tied values sharing their mean rank, plus a
    two-sided permutation p over ``draws`` shuffles of ``y``."""
    def ranks(a):
        a = np.asarray(a, dtype=float)
        order = a.argsort(kind="stable")
        out = np.empty(len(a), dtype=float)
        out[order] = np.arange(1, len(a) + 1)
        for value in np.unique(a):
            tied = a == value
            out[tied] = out[tied].mean()
        return out

    rx, ry = ranks(x), ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    scale = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if scale == 0:
        return float("nan"), float("nan")
    rho = float(rx @ ry / scale)
    rng = np.random.default_rng(seed)
    shuffled = np.array([rx @ rng.permutation(ry) for _ in range(draws)]) / scale
    p = float((1 + (np.abs(shuffled) >= abs(rho) - 1e-12).sum()) / (draws + 1))
    return rho, p


def slope_se(x, y):
    """Least-squares slope of y on x, and its standard error."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    se = np.sqrt((resid ** 2).sum() / (len(x) - 2) / ((x - x.mean()) ** 2).sum())
    return slope, se


def theil_sen(x, y):
    """The median of the slopes between every pair of points with distinct x,
    and the intercept that puts the median residual at zero."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    i, j = np.triu_indices(len(x), 1)
    keep = x[j] != x[i]
    slope = float(np.median((y[j] - y[i])[keep] / (x[j] - x[i])[keep]))
    return slope, float(np.median(y - slope * x))


def theil_sen_interval(x, y, levels=(68, 95), draws=4000, seed=0):
    """Bootstrap percentile intervals for the Theil-Sen slope, one per level."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    slopes = []
    for _ in range(draws):
        pick = rng.integers(0, len(x), len(x))
        if np.unique(x[pick]).size > 1:
            slopes.append(theil_sen(x[pick], y[pick])[0])
    return {level: tuple(float(v) for v in np.percentile(
        slopes, [50 - level / 2, 50 + level / 2])) for level in levels}


def header(title):
    print("=" * 74)
    print(title)
    print("=" * 74)


# ---------------------------------------------------------------- results
# `record(key, value)` at the print site; the values land in
# `analysis/results/<script>.json` on a clean exit, merged into an earlier run's

RESULTS_DIR = os.path.join(HERE, "results")
_RECORDED = {}
_FAILED = False
# the arms `filter_priors` dropped, whose rows an arm table carries over
_DROPPED = []


def _script():
    return os.path.splitext(os.path.basename(sys.argv[0]))[0]


def record(key, value):
    """Note a figure the documents quote.  Returns it, so it can sit inline."""
    if isinstance(value, np.generic):
        value = value.item()
    _RECORDED[key] = value
    return value


def result(script, key, default=None):
    """A figure another script recorded, so nothing here quotes one by hand."""
    path = os.path.join(RESULTS_DIR, f"{script}.json")
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)["values"].get(key, default)


def last(key, default=None):
    """A figure this script recorded on an earlier run."""
    return result(_script(), key, default)


def _row_label(line):
    """A Markdown row's first cell, with the bold and "(the default)" taken off."""
    cell = line.strip("|").split("|")[0].strip().replace("**", "")
    return cell.replace(" (the default)", "")


def arm_table(columns, rows, key):
    """``md_table`` for a table with one row per prior, recorded at ``key``.

    After ``filter_priors`` dropped arms, the rows the last run recorded for
    labels missing here are carried over, in that run's order.
    """
    table = md_table(columns, rows)
    before = last(key)
    if not _DROPPED or not before:
        return table
    lines, old = table.split("\n"), before.split("\n")
    head, new = lines[:2], lines[2:]
    if old[:2] != head:
        print(f"{key}: the columns changed, so no rows are carried over")
        return table
    fresh = {_row_label(line): line for line in new}
    merged, carried = [], []
    for line in old[2:]:
        label = _row_label(line)
        if label in fresh:
            merged.append(fresh.pop(label))
        else:
            merged.append(line)
            carried.append(label)
    merged += fresh.values()
    if carried:
        print(f"{key}: carried over from the last run: {', '.join(carried)}")
    return "\n".join(head + merged)


def md_table(columns, rows):
    """A Markdown table, for recording whole; cells are formatted already."""
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def neg(text):
    """A formatted number with the documents' minus sign."""
    return text.replace("-", "−")


def pretty(expression):
    """A form's expression as the documents typeset it."""
    return (expression.replace("*", "·").replace("x^2", "x²")
            .replace("x^3", "x³").replace("sqrt(x)", "√x")
            .replace("1-1/n", "1−1/n"))


def _fits_present():
    """Which fit each cached prior carries, so a result says what it measured."""
    out = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "estimator_cache", "params_*.json"))):
        with open(path, "r") as file:
            fit = json.load(file)
        out[fit["slug"]] = f"{fit['form']} {fit['fitted_at']}"
    return out


def _write_results():
    if not _RECORDED or _FAILED:
        return
    name = _script()
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    payload = {"runs": {}, "values": {}}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)
    sol = solutions()
    payload["runs"][" ".join([name + ".py"] + sys.argv[1:])] = {
        "at": time.strftime("%Y-%m-%d %H:%M"),
        "solutions": len(sol),
        "through": sol[-1]["print_date"],
        "fits": _fits_present(),
    }
    payload["values"].update(_RECORDED)
    # when the figures were last measured, for the catalog to quote
    payload["values"]["measured"] = time.strftime("%Y-%m-%d")
    payload["values"] = dict(sorted(payload["values"].items()))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    write_json(path, payload)


def _note_failure(kind, value, trace):
    global _FAILED
    _FAILED = True
    sys.__excepthook__(kind, value, trace)


sys.excepthook = _note_failure
atexit.register(_write_results)
