"""Handing a whole workload to the native binaries.

The boundary that pays is a whole sweep: one subprocess, settings on the
command line, lengths back as a little-endian f64 file.  A sweep the binary
cannot run as asked raises ``Unavailable`` naming why; ``WORDLE_NO_RUST=1`` is
the one way to have the Python play instead, and the two are compared under it.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rust_train import Unavailable, python_requested  # noqa: E402
from wordle_data import answers_dropped  # noqa: E402

TARGET = os.path.join(ROOT, "target", "release")


def binary(name):
    """Path to a native binary, or None where it has not been built."""
    if python_requested():
        return None
    path = os.path.join(TARGET, name + (".exe" if os.name == "nt" else ""))
    return path if os.path.exists(path) else None


def _settings(solver, max_guesses):
    """Flags reproducing this solver; raises ``Unavailable`` for a setting the
    binary has no flag for, since a sweep without it would answer a different
    question."""
    from exact import DEFAULT_MAX_BRANCH, DEFAULT_ROOT_BRANCH
    from priors import DEFAULT_NONCURATED_PROB, DEFAULT_REPEAT_PROB
    from solver import ENTROPY, EXPECTED

    # the native sweep plays to six and has no flag for anything else
    if max_guesses != 6:
        raise Unavailable("every_answer has no flag for a limit other than six guesses")
    # lookahead has no counterpart on the native side at all
    if solver.lookahead:
        raise Unavailable("every_answer has no flag for lookahead")
    # nor does a fixed answer list, which replaces the prior's weights
    if solver.answers is not None:
        raise Unavailable("every_answer has no flag for a fixed answer list")
    # the caps are read from the environment by both, so they already agree
    if solver.exact.max_branch != DEFAULT_MAX_BRANCH:
        raise Unavailable("every_answer has no flag for a branch cap other than the default")
    if solver.exact.root_branch != DEFAULT_ROOT_BRANCH:
        raise Unavailable("every_answer has no flag for a root branch cap other than the default")

    # the binary names a prior by its slug, which cannot carry other rates
    if (solver.config.repeat_prob != DEFAULT_REPEAT_PROB
            or solver.config.noncurated_prob != DEFAULT_NONCURATED_PROB):
        raise Unavailable("every_answer names a prior by slug, at the default rates")
    flags = ["--prior", solver.config.slug]
    try:
        dropped = answers_dropped(solver.data)
    except ValueError as error:
        raise Unavailable(str(error)) from None
    if dropped:
        flags += ["--mask-last", str(dropped)]
    flags += ["--mode", "entropy" if solver.mode == ENTROPY else "expected"]
    if solver.hard:
        flags.append("--hard")
    if not solver.use_exact:
        flags.append("--no-exact")
    if solver.win_bonus:
        flags += ["--win-bonus", repr(float(solver.win_bonus))]
    flags += ["--exact-max", str(int(solver.exact_max))]
    flags += ["--loss-penalty", repr(float(solver.exact.loss_penalty))]
    # the fit is passed outright rather than looked up, since a script may be
    # replaying an archived one the cache no longer holds
    if solver.mode == EXPECTED:
        flags += ["--form", solver.form.name]
        flags += ["--params", ",".join(repr(float(p)) for p in solver.params)]
        # the pinned opening travels too, or the binary plays f's pick
        if solver.openings:
            flags += ["--opening", solver.data.all_words[solver.openings[0][0]]]
    return flags


def every_answer(solver, max_guesses):
    """Lengths for every answer under this solver, or None under
    ``WORDLE_NO_RUST=1``; raises ``Unavailable`` where the binary cannot."""
    if python_requested():
        return None
    path = binary("every_answer")
    if path is None:
        raise Unavailable("every_answer is not built; run ./build.sh")
    flags = _settings(solver, max_guesses)

    with tempfile.TemporaryDirectory() as out_dir:
        dump = os.path.join(out_dir, "lengths.f64")
        done = subprocess.run([path, ROOT, "--json", "--dump", dump] + flags,
                              capture_output=True, text=True)
        if done.returncode != 0 or not os.path.exists(dump):
            message = (done.stdout + done.stderr).strip().splitlines()
            raise Unavailable(f"every_answer failed: {message[-1] if message else '?'}")
        lengths = np.fromfile(dump, dtype="<f8")

    if lengths.shape != solver.weights.shape:
        raise Unavailable(f"every_answer returned {lengths.shape} lengths")
    return lengths
