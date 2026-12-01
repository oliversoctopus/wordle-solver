"""What fitting `f` behind the exact search buys, scored by the objective.

Each prior is fitted twice, with the rollouts played at `--exact-max 0` and
at 60.  Every round is scored over all 12,947 words, weighted by the prior,
at the shipped search reach, and each run keeps its best-scoring round; this
checks that it did and compares the two runs' kept fits.  Backs README *What
the loop converges to* and the search figures in README *What it is worth*.
"""

import argparse
import time

import numpy as np

import common
import estimator
import train as training
from priors import ALL_CONFIGS
from wordle_data import load_data

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reaches", type=int, nargs="+", default=[60, 0],
                    help="--exact-max settings to fit under (default 60 and 0)")
common.add_prior_filter(parser)
args = parser.parse_args()

data = load_data()

penalties = []
loops = {reach: 0.0 for reach in args.reaches}
rounds = 0

for config in common.filter_priors(ALL_CONFIGS, args):
    common.header(config.slug)
    form = estimator.get_form(estimator.load_record(config)["form"])
    kept = {}

    for reach in args.reaches:
        started = time.perf_counter()
        params, meta = training.policy_iteration(
            config, data=data, form=form, solver_options={"exact_max": reach},
            save=False, verbose=False)
        loops[reach] += sum(round_["seconds"] for round_ in meta["history"])
        scored = [r["objective"] for r in meta["history"] if r["objective"] is not None]
        rounds += len(scored)
        # the loop keeps the round whose exact objective is least
        assert meta["objective"] == min(scored), (config.slug, reach)
        kept[reach] = meta["objective"]
        print(f"  --exact-max {reach:<3} {meta['iterations']} rounds in "
              f"{time.perf_counter() - started:5.1f} s, converged="
              f"{meta['converged']}, opening {meta['opening_word']}, objective "
              f"{meta['objective']:.5f} (mean {meta['mean_guesses']:.5f}, "
              f"loss {meta['loss'] * 100:.4f}%)")

    if len(args.reaches) == 2:
        wide, narrow = (max(args.reaches), min(args.reaches))
        penalties.append(kept[narrow] - kept[wide])

common.header("over the priors")
print(f"every run kept its best of {rounds} scored rounds")
common.record("rounds", rounds)
if penalties:
    wide, narrow = (max(args.reaches), min(args.reaches))
    print(f"fitting at --exact-max {narrow} rather than {wide} costs "
          f"{np.mean(penalties):+.5f} on the objective on average, "
          f"{max(penalties):+.5f} at worst")
    print(f"and the fitting loop takes {loops[wide] / loops[narrow]:.1f}x as long "
          f"({loops[wide]:.1f} s against {loops[narrow]:.1f} s)")
    # what the search-fitted f changes the objective by: positive where it does worse
    common.record("search_fit.mean", -float(np.mean(penalties)))
    common.record("search_fit.worst", -float(min(penalties)))
    common.record("search_fit.identical", int(sum(abs(p) < 1e-9 for p in penalties)))
    common.record("search_fit.priors", len(penalties))
    common.record("search_fit.loop_ratio", float(loops[wide] / loops[narrow]))
