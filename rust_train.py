"""Hands a fit, and its opening ranking, to the native binaries.

The Rust does the work and the Python keeps the reporting; a setting the flags
cannot express raises ``Unavailable``, and `estimator.save_params` still writes
the cache.  ``WORDLE_NO_RUST=1`` or ``train --no-rust`` fits in Python instead.
The two least-squares solves differ in their last bits and policy iteration
amplifies that, so the native fit is a different valid fit and not the
Python's.  README *Fitting in Rust* has the measurement.
"""

import json
import os
import subprocess

import numpy as np

import estimator
from priors import DEFAULT_NONCURATED_PROB, DEFAULT_REPEAT_PROB
from wordle_data import answers_dropped

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(HERE, "target", "release")


class Unavailable(RuntimeError):
    """Work a native binary cannot do with these settings."""


def python_requested():
    """True under ``WORDLE_NO_RUST=1``, which has the Python do the work."""
    return os.environ.get("WORDLE_NO_RUST") == "1"


def native(name):
    """Path to a native binary; raises ``Unavailable`` where it is not built."""
    path = os.path.join(TARGET, name + (".exe" if os.name == "nt" else ""))
    if not os.path.exists(path):
        raise Unavailable(f"{name} is not built; run ./build.sh")
    return path


def prior_flags(config, data):
    """``--prior`` and ``--mask-last`` for this prior and record, which the
    binaries rebuild the weights from; raises where they cannot."""
    if (config.repeat_prob != DEFAULT_REPEAT_PROB
            or config.noncurated_prob != DEFAULT_NONCURATED_PROB):
        raise Unavailable("the binaries name a prior by slug, at the default rates")
    try:
        dropped = answers_dropped(data)
    except ValueError as error:
        raise Unavailable(str(error)) from None
    return (["--prior", config.slug]
            + (["--mask-last", str(dropped)] if dropped else []))


def binary():
    """Path to the native trainer, or None where it has not been built."""
    if os.environ.get("WORDLE_NO_RUST") == "1":
        return None
    path = os.path.join(TARGET, "train" + (".exe" if os.name == "nt" else ""))
    return path if os.path.exists(path) else None


def _flags(config, form, n_games, seed, max_iters, tol, patience,
           holdout_games, solver_options, data):
    """Flags reproducing this fit; raises ``Unavailable`` for a setting the
    trainer has no flag for, since it would fit a different policy."""
    options = dict(solver_options or {})
    if options.get("hard"):
        raise Unavailable("the trainer has no flag for hard mode")
    if options.get("lookahead"):
        raise Unavailable("the trainer has no flag for lookahead")
    if options.get("win_bonus"):
        raise Unavailable("the trainer has no flag for a win bonus")
    if options.get("answers") is not None:
        raise Unavailable("the trainer has no flag for a fixed answer list")
    # the caps are read from the environment by both, so they already agree
    from exact import DEFAULT_MAX_BRANCH, DEFAULT_ROOT_BRANCH
    branch = options.get("exact_max_branch", DEFAULT_MAX_BRANCH)
    if branch is not None and branch != DEFAULT_MAX_BRANCH:
        raise Unavailable("the trainer has no flag for a branch cap")
    if options.get("exact_root_branch", DEFAULT_ROOT_BRANCH) != DEFAULT_ROOT_BRANCH:
        raise Unavailable("the trainer has no flag for a root branch cap")

    flags = prior_flags(config, data) + [
        "--form", estimator.get_form(form).name,
        "--games", str(int(n_games)), "--seed", str(int(seed)),
        "--max-iters", str(int(max_iters)), "--tol", repr(float(tol)),
        "--patience", str(int(patience))]
    if holdout_games is not None:
        flags += ["--holdout-games", str(int(holdout_games))]
    flags += ["--exact-max", str(int(options.get("exact_max", 60)))]
    flags += ["--loss-penalty", repr(float(options.get("loss_penalty", 5.0)))]
    if not options.get("use_exact", True):
        flags.append("--no-exact")
    return flags


def policy_iteration(config, form, n_games, seed, max_iters, tol, patience,
                     holdout_games, solver_options, data, verbose=True):
    """``(params, meta)`` from the native trainer; raises ``Unavailable``
    where it cannot reproduce the settings."""
    path = native("train")
    flags = _flags(config, form, n_games, seed, max_iters, tol, patience,
                   holdout_games, solver_options, data)
    done = subprocess.run([path, HERE] + flags, capture_output=True, text=True)
    if done.returncode != 0 or not done.stdout.strip():
        message = (done.stdout + done.stderr).strip().splitlines()
        raise Unavailable(f"the trainer failed: {message[-1] if message else '?'}")
    if verbose and done.stderr:
        print(done.stderr.rstrip())

    outcome = json.loads(done.stdout)[0]
    params = np.array(outcome["params"], dtype=np.float64)
    meta = {
        "n_games": int(n_games),
        "seed": int(seed),
        "iterations": outcome["iterations"],
        "converged": outcome["converged"],
        "terms_used": outcome["terms_used"],
        "entropy_baseline_mean_guesses": outcome["entropy_baseline_mean_guesses"],
        # the loop writes NaN where only the seed round ran, and JSON has no NaN
        "best_train_mean_guesses": _nan(outcome["best_train_mean_guesses"]),
        "mean_guesses_last_eval": outcome["mean_guesses_last_eval"],
        "fit_rmse": outcome["fit_rmse"],
        "holdout": _holdout(outcome["holdout"]),
        "opening_word": outcome["opening_word"],
        "opening_expected_guesses": outcome["opening_expected_guesses"],
        "openings": outcome["openings"],
        "history": outcome["history"],
        "fitted_by": "rust",
    }
    return params, meta


def _nan(value):
    return float("nan") if value is None else value


def _holdout(record):
    return {
        "games": record["games"],
        "mean_guesses_solved": _nan(record["mean_guesses_solved"]),
        "mean_guesses_penalized": record["mean_guesses_penalized"],
        "solve_rate": record["solve_rate"],
        "distribution": {int(k): v for k, v in record["distribution"].items()},
    }


def rank_openings(config, params, form, hard, data):
    """``[[word, mean], ...]`` from the native ranker for this fit; raises
    ``Unavailable`` where it cannot reproduce the prior."""
    path = native("rank_openings")
    flags = prior_flags(config, data) + ["--form", estimator.get_form(form).name,
             "--params", ",".join(repr(float(p)) for p in params),
             "--top", str(estimator.OPENING_SHORTLIST), "--json"]
    if hard:
        flags.append("--hard")
    done = subprocess.run([path, HERE] + flags, capture_output=True, text=True)
    if done.returncode != 0 or not done.stdout.strip():
        message = (done.stdout + done.stderr).strip().splitlines()
        raise Unavailable(f"the ranker failed: {message[-1] if message else '?'}")
    return json.loads(done.stdout)
