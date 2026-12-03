"""What one ply of branch-capped lookahead is worth, per prior and blended.

The same answers are played with `--lookahead 0` and with 1 at the default
branch cap, so the difference is paired, in guesses and in the objective.
Both arms read the fit cached for the prior; lookahead sits above `f` and is
not part of the cache key.  Backs README *Lookahead*.  Its value moves with the base policy, so read it against
a run of the same vintage.
"""

import argparse
import math
import time

import numpy as np

import common
from priors import PriorConfig
from solver import (DEFAULT_LOOKAHEAD_BRANCH, EXPECTED, WordleSolver,
                    sample_answers)
from wordle_data import MAX_GUESSES, load_data, wordle_core

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--games", type=int, default=5000, help="answers per prior")
parser.add_argument("--seed", type=int, default=4242)
parser.add_argument("--branch", type=int, default=DEFAULT_LOOKAHEAD_BRANCH)
parser.add_argument("--shipped-only", action="store_true")
common.add_prior_filter(parser)
args = parser.parse_args()

data = load_data()
configs = common.filter_priors(
    [PriorConfig()] if args.shipped_only else
    [PriorConfig(repeat=r, curation=c)
     for r in (False, True) for c in (False, True)], args)


def lengths_of(solver, answers):
    """Guesses taken per game, a failure counted as one over the limit."""
    out = np.empty(len(answers))
    for i, answer in enumerate(answers):
        guesses, _ = solver.play(int(answer), max_guesses=MAX_GUESSES,
                                 deadline=MAX_GUESSES)
        solved = guesses[-1] == int(answer)
        out[i] = len(guesses) if solved else MAX_GUESSES + 1
    return out


def costs_of(lengths):
    """Each game's contribution to the objective: a loss costs the penalty."""
    return lengths + (wordle_core.DEFAULT_LOSS_PENALTY - 1) * (lengths > MAX_GUESSES)


diffs, objective_diffs, losses = [], [], {0: 0, 1: 0}
for config in configs:
    common.header(config.slug)
    answers = sample_answers(
        WordleSolver(data=data, config=config, mode=EXPECTED).weights,
        args.games, seed=args.seed)

    arms = {}
    for ply in (0, 1):
        solver = WordleSolver(data=data, config=config, mode=EXPECTED,
                              lookahead=ply, lookahead_max_branch=args.branch)
        start = time.perf_counter()
        arms[ply] = lengths_of(solver, answers)
        lost = int((arms[ply] > MAX_GUESSES).sum())
        losses[ply] += lost
        print(f"  ply {ply}: mean {arms[ply].mean():.4f}, {lost} lost   "
              f"[{time.perf_counter() - start:.0f}s]")

    delta, se, per_game = common.paired(arms[1], arms[0])
    diffs.append(per_game)
    objective_delta, objective_se, per_cost = common.paired(
        costs_of(arms[1]), costs_of(arms[0]))
    objective_diffs.append(per_cost)
    changed = int((per_game != 0).sum())
    print(f"\n  one ply at branch {args.branch}: {delta:+.4f} +- {se:.4f} guesses, "
          f"{objective_delta:+.4f} +- {objective_se:.4f} on the objective")
    print(f"  games changing length: {changed} of {args.games} "
          f"({int((per_game < 0).sum())} better, {int((per_game > 0).sum())} worse)\n")
    common.record(f"{config.slug}.delta", common.neg(f"{delta:+.4f} \u00b1 {se:.4f}"))
    common.record(f"{config.slug}.objective_delta",
                  common.neg(f"{objective_delta:+.4f} \u00b1 {objective_se:.4f}"))

pooled = np.concatenate(diffs)
se = pooled.std(ddof=1) / np.sqrt(len(pooled))
common.header("blended")
print(f"  {len(pooled)} paired games over {len(configs)} prior(s): "
      f"{pooled.mean():+.4f} +- {se:.4f}  ({abs(pooled.mean()) / se:.1f} sigma)")
print(f"  games changing length: {int((pooled != 0).sum())} "
      f"({int((pooled < 0).sum())} better, {int((pooled > 0).sum())} worse)")
common.record("games", len(pooled))
common.record("per_prior", args.games)
common.record("delta", common.neg(f"{pooled.mean():+.4f} \u00b1 {se:.4f}"))
common.record("sigma", float(abs(pooled.mean()) / se))
# two-sided, under the normal approximation
common.record("p_two_sided", math.erfc(abs(pooled.mean()) / se / math.sqrt(2)))
common.record("better", int((pooled < 0).sum()))
common.record("worse", int((pooled > 0).sum()))
common.record("changed_share", 100 * float((pooled != 0).mean()))
costs = np.concatenate(objective_diffs)
cost_se = costs.std(ddof=1) / np.sqrt(len(costs))
print(f"  on the objective: {costs.mean():+.4f} +- {cost_se:.4f}  "
      f"({abs(costs.mean()) / cost_se:.1f} sigma); losses {losses[0]} without "
      f"lookahead, {losses[1]} with")
common.record("objective_delta", common.neg(f"{costs.mean():+.4f} \u00b1 {cost_se:.4f}"))
common.record("objective_sigma", float(abs(costs.mean()) / cost_se))
common.record("losses.without", losses[0])
common.record("losses.with", losses[1])
