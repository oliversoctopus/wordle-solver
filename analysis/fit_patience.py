"""How many rounds the fitting loop should wait for one that beats its best.

Every form is fitted under each prior, at the shipped off-list probability and
at two others, with the patience and the round cap high enough that only
convergence stops the loop, at `train`'s settings; nothing is saved.  The loop is deterministic, so a
run under a lower patience is a prefix of that run, and each patience is
scored exactly: the rounds it plays and the objective it gives up against the
whole run.  Backs README *What the loop converges to*.
"""

import argparse
import time

import numpy as np

import common
import estimator
import train as training
from priors import ALL_CONFIGS, PriorConfig
from wordle_data import load_data

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rounds", type=int, default=15,
                    help="round cap, and the patience of the uncut runs")
parser.add_argument("--noncurated", type=float, nargs="+", default=[0.3, 0.5],
                    help="off-list probabilities besides the shipped one")
parser.add_argument("--forms", nargs="+", default=sorted(estimator.FORMS))
parser.add_argument("--patience", type=int, nargs="+", default=[1, 2, 3])
args = parser.parse_args()

data = load_data()
configs = list(ALL_CONFIGS)
for prob in args.noncurated:
    configs += [PriorConfig(repeat=c.repeat, curation=c.curation,
                            noncurated_prob=prob, repeat_shape=c.repeat_shape,
                            curation_shape=c.curation_shape)
                for c in ALL_CONFIGS if c.curation]


def cut(objectives, patience):
    """The scored rounds a run under ``patience`` plays, as a prefix length."""
    best, stale = float("inf"), 0
    for i, value in enumerate(objectives):
        if value < best - 1e-12:
            best, stale = value, 0
        else:
            stale += 1
        if stale >= patience:
            return i + 1
    return len(objectives)


runs = []
started = time.perf_counter()
for config in configs:
    common.header(f"{config.slug}, off-list {config.noncurated_prob:g}")
    for form in args.forms:
        clock = time.perf_counter()
        _, meta = training.policy_iteration(
            config, data=data, form=form, max_iters=args.rounds,
            patience=args.rounds, solver_options={"exact_max": 0},
            save=False, verbose=False)
        objectives = [r["objective"] for r in meta["history"]
                      if r["objective"] is not None]
        seconds = [r["seconds"] for r in meta["history"]
                   if r["objective"] is not None]
        runs.append((objectives, seconds, meta["converged"]))
        print(f"  {form:11s} {len(objectives):2d} scored rounds, converged="
              f"{meta['converged']!s:5s} best at round "
              f"{int(np.argmin(objectives)) + 1}  "
              f"[{time.perf_counter() - clock:.0f} s]", flush=True)

common.header(f"{len(runs)} runs, {time.perf_counter() - started:.0f} s")
total_rounds = sum(len(o) for o, _, _ in runs)
total_seconds = sum(sum(s) for _, s, _ in runs)
print(f"  uncut: {total_rounds} scored rounds, {total_seconds:.0f} s of rounds")
common.record("runs", len(runs))
common.record("uncut.rounds", total_rounds)
for patience in args.patience:
    played = [cut(o, patience) for o, _, _ in runs]
    lost = [min(o[:n]) - min(o) for (o, _, _), n in zip(runs, played)]
    seconds = sum(sum(s[:n]) for (_, s, _), n in zip(runs, played))
    hit = sum(x > 1e-12 for x in lost)
    print(f"  patience {patience}: {sum(played)} scored rounds, {seconds:.0f} s; "
          f"gives up something in {hit} runs, {max(lost):.5f} at worst, "
          f"{np.mean(lost):.6f} on average")
    key = f"patience{patience}."
    common.record(key + "rounds", sum(played))
    common.record(key + "seconds", seconds)
    common.record(key + "runs_hit", hit)
    common.record(key + "worst", float(max(lost)))
    common.record(key + "mean", float(np.mean(lost)))
