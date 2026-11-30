"""Policy iteration: fit f, act greedily on it, refit, until the fit settles.

One round plays a batch of games with the current policy, records each
position's effective size and the guesses the policy needed from there, and
least-squares fits f to those pairs.  Round 0 is seeded with greedy entropy.
Training games have no deadline, so the targets are unbiased estimates of
expected guesses; evaluation applies the six-guess limit.  The loop is
`train::policy_iteration`; this file reports it and writes the cache.
"""

import time

import numpy as np

import estimator
from priors import ALL_CONFIGS
from solver import (DEFAULT_DEADLINE, ENTROPY, EXPECTED, WordleSolver,
                    sample_answers)
from wordle_data import MAX_GUESSES, load_data, wordle_core

DEFAULT_GAMES = 2000
DEFAULT_MAX_ITERS = 8
DEFAULT_TOL = 1e-3
# rounds without an improvement in mean guesses before giving up on convergence
DEFAULT_PATIENCE = 3


def pinned_openings(config, data):
    """The prior's pinned opening ranking, from its fit in play; empty where
    there is none to train behind."""
    record = estimator.load_record(config)
    if record is None or record.get("prior") != config.fingerprint():
        return []
    return estimator.openings_of(record, False, data)


def rank_fit(config, params, form, data, hard=False):
    """``[[word, mean], ...]``: f's best openings for this fit, played out
    exactly at the default settings, best first.  README *The opening is
    chosen by playing it out*."""
    probe = WordleSolver(data=data, config=config, mode=EXPECTED,
                         params=params, form=form, hard=hard, openings=[])
    shortlist = [data.word2ind[word] for word, _ in probe.top_guesses(
        probe.all_candidates(), estimator.OPENING_SHORTLIST, MAX_GUESSES)]
    return [[data.all_words[g], mean]
            for g, mean in probe.rank_openings(shortlist)]


def _nan(value):
    """The core reports None where JSON would need a NaN."""
    return float("nan") if value is None else value


def policy_iteration(config, data=None, form=None, n_games=DEFAULT_GAMES,
                     max_iters=DEFAULT_MAX_ITERS, tol=DEFAULT_TOL, seed=0,
                     patience=DEFAULT_PATIENCE, holdout_games=None,
                     solver_options=None, verbose=True, save=True, active=True,
                     chunks=None):
    """Fit f for one prior combination and (optionally) cache it.

    Exact convergence is not guaranteed: the policy is greedy, so a small
    change in f can flip a guess, and the evaluation is a finite sample.  The
    loop therefore also stops when the measured mean stops improving, and what
    gets cached is the parameter set whose *policy* measured best, not simply
    the last fit.  Every round plays behind the prior's pinned opening.
    """
    data = data if data is not None else load_data()
    form = estimator.get_form(form)
    options = dict(solver_options or {})
    if verbose:
        print(f"\n=== {config.slug} / {form.name}: {config.describe()} ===")
        print(f"  form: {form.description}")

    started = time.perf_counter()
    policy = WordleSolver(data=data, config=config, mode=EXPECTED, form=form,
                          load_cached=False,
                          openings=pinned_openings(config, data), **options)
    outcome = wordle_core.policy_iteration(
        policy.core, n_games, max_iters, tol, seed, patience,
        holdout_games=holdout_games, chunks=chunks)
    params = np.array(outcome["params"], dtype=np.float64)
    if verbose:
        for round_ in outcome["history"]:
            preview = "  ".join(
                f"f({n})={v:.3f}" for n, v in zip(
                    (5, 50, 500),
                    estimator.f_value([5, 50, 500], round_["fitted_params"], form)))
            dropped = ("" if round_["terms_used"] == form.n_params
                       else f"  [{round_['terms_used']}/{form.n_params} terms]")
            print(f"  {round_['label']:>12}: mean {round_['mean_guesses']:.4f} "
                  f"guesses   {preview}{dropped}   ({round_['seconds']:.1f}s)")
        print(f"  {outcome['iterations']} rounds in "
              f"{time.perf_counter() - started:.1f}s"
              + (", converged" if outcome["converged"] else ""))

    # a saved fit carries its ranking; an unsaved one reports what it played
    if save:
        openings = {key: rank_fit(config, params, form, data, hard=hard)
                    for key, hard in (("free", False), ("hard", True))}
        opening, opening_score = openings["free"][0]
    else:
        openings = None
        opening = data.all_words[outcome["opening"]]
        opening_score = outcome["opening_expected_guesses"]

    holdout = dict(outcome["holdout"])
    holdout["mean_guesses_solved"] = _nan(holdout["mean_guesses_solved"])
    meta = {
        "n_games": int(n_games),
        "seed": int(seed),
        "iterations": outcome["iterations"],
        "converged": outcome["converged"],
        "terms_used": outcome["terms_used"],
        "entropy_baseline_mean_guesses": outcome["entropy_baseline_mean_guesses"],
        "best_train_mean_guesses": _nan(outcome["best_train_mean_guesses"]),
        "mean_guesses_last_eval": outcome["mean_guesses_last_eval"],
        "fit_rmse": outcome["fit_rmse"],
        "holdout": holdout,
        "opening_word": opening,
        "opening_expected_guesses": float(opening_score),
        "history": outcome["history"],
    }
    if openings is not None:
        meta["openings"] = openings
    if verbose:
        print(f"  fit RMSE {meta['fit_rmse']:.4f} guesses; holdout "
              f"({holdout['games']} unseen answers, {DEFAULT_DEADLINE} guess "
              f"limit): solved {holdout['solve_rate'] * 100:.1f}%, mean "
              f"{holdout['mean_guesses_penalized']:.4f}")
    if save:
        path = estimator.save_params(config, params, form, meta, active=active)
        if verbose:
            print(f"  saved -> {path}")
    if verbose:
        print(f"  opening word: {opening} (exact mean {opening_score:.4f} guesses)")
        print("  " + estimator.describe(params, form).replace("\n", "\n  "))
    return params, meta


def train_all(configs=None, **kwargs):
    """Fit and cache one parameter set per prior combination in ``ALL_CONFIGS``.

    Rollouts use whatever solver options are passed, exact endgame search
    included, so f is fitted to the returns of the policy that will actually
    be played.
    """
    data = kwargs.pop("data", None) or load_data()
    configs = configs if configs is not None else ALL_CONFIGS
    results = {}
    for config in configs:
        params, meta = policy_iteration(config, data=data, **kwargs)
        results[config.slug] = (params, meta)
    return results


def evaluate(solver, n_games=200, seed=12345, max_guesses=DEFAULT_DEADLINE,
             deadline=True, verbose=True):
    """Play games under the real guess limit and report the distribution.

    ``deadline`` (the default) makes the final guess a possible answer; a
    failure counts as ``max_guesses + 1``.
    """
    answers = sample_answers(solver.weights, n_games, seed=seed)
    if deadline:
        lengths = solver.every_answer(max_guesses, answers).astype(np.int64)
    else:
        played = [solver.play(a, max_guesses=max_guesses)[0] for a in answers]
        lengths = np.array([len(g) if g[-1] == a else max_guesses + 1
                            for g, a in zip(played, answers)], dtype=np.int64)
    solved = lengths <= max_guesses
    stats = {
        "games": int(n_games),
        "mean_guesses_solved": float(lengths[solved].mean()) if solved.any() else float("nan"),
        # failures counted as max_guesses + 1, so policies stay comparable
        "mean_guesses_penalized": float(lengths.mean()),
        "solve_rate": float(solved.mean()),
        "distribution": {int(k): int((lengths == k).sum()) for k in np.unique(lengths)},
    }
    if verbose:
        print(f"  mode={solver.mode}  {solver.config.describe()}")
        print(f"  solved {stats['solve_rate'] * 100:.1f}% of {n_games} games, "
              f"mean {stats['mean_guesses_solved']:.4f} guesses when solved "
              f"({stats['mean_guesses_penalized']:.4f} counting a failure as "
              f"{max_guesses + 1})")
        for k in sorted(stats["distribution"]):
            tag = f"{k}" if k <= max_guesses else f"{max_guesses}+ (failed)"
            print(f"    {tag:>12}: {stats['distribution'][k]}")
    return stats


def compare_forms(config, forms=None, data=None, n_games=DEFAULT_GAMES,
                  holdout_games=2000, seed=0, solver_options=None,
                  verbose=True, **kwargs):
    """Run policy iteration once per functional form and tabulate the results.

    Every form sees the same training answers and the same holdout answers, so
    the comparison is paired.
    """
    data = data if data is not None else load_data()
    forms = [estimator.get_form(f) for f in (forms or estimator.FORMS)]

    rows = []
    baseline = WordleSolver(data=data, config=config, mode=ENTROPY,
                            **(solver_options or {}))
    stats = evaluate(baseline, n_games=holdout_games, seed=seed + 10_000, verbose=False)
    rows.append({
        "form": "(greedy entropy)",
        "expression": "no estimator",
        "terms": "-",
        "rmse": float("nan"),
        "opening": data.all_words[baseline.best_guess(baseline.all_candidates())[0]],
        "holdout_mean": stats["mean_guesses_penalized"],
        "holdout_solved_mean": stats["mean_guesses_solved"],
        "solve_rate": stats["solve_rate"],
    })

    for form in forms:
        params, meta = policy_iteration(
            config, data=data, form=form, n_games=n_games, seed=seed,
            holdout_games=holdout_games, solver_options=solver_options,
            verbose=verbose, active=False, **kwargs)
        rows.append({
            "form": form.name,
            "expression": form.description,
            "terms": f"{meta['terms_used']}/{form.n_params}",
            "rmse": meta["fit_rmse"],
            "opening": meta["opening_word"],
            "holdout_mean": meta["holdout"]["mean_guesses_penalized"],
            "holdout_solved_mean": meta["holdout"]["mean_guesses_solved"],
            "solve_rate": meta["holdout"]["solve_rate"],
        })

    rows.sort(key=lambda r: r["holdout_mean"])
    if verbose:
        print_comparison(config, rows, holdout_games)
    return rows


def print_comparison(config, rows, holdout_games):
    print(f"\n=== forms compared on {config.slug}: {config.describe()} ===")
    print(f"    {holdout_games} unseen answers, {DEFAULT_DEADLINE} guess limit, "
          f"failures counted as {DEFAULT_DEADLINE + 1}\n")
    header = f"{'form':<18}{'expression':<34}{'terms':>7}{'RMSE':>8}{'open':>8}{'mean':>9}{'solved%':>9}"
    print(header)
    print("-" * len(header))
    for row in rows:
        rmse = "     -  " if row["rmse"] != row["rmse"] else f"{row['rmse']:8.4f}"
        print(f"{row['form']:<18}{row['expression']:<34}{row['terms']:>7}{rmse}"
              f"{row['opening']:>8}{row['holdout_mean']:>9.4f}"
              f"{row['solve_rate'] * 100:>9.2f}")
