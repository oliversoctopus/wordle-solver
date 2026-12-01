"""The solver against the promises it makes about itself.

Each check runs over positions nobody chose and compares two routes the code
says must agree: the exact search against a brute-force minimax, the sweep
across cores against games played singly, the ranking against the pick, the
answer-major scorer against the shipped one, and the trainer in chunks.

    python tests/properties.py --seed 7     other positions
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from priors import PriorConfig  # noqa: E402
from solver import ENTROPY, EXPECTED, WordleSolver  # noqa: E402
from wordle_data import (FEEDBACK_TABLE_PATH, WIN_PATTERN,  # noqa: E402
                         load_data, wordle_core)

problems = []


def check(claim, ok, detail=""):
    print("  %s %s%s" % ("ok  " if ok else "FAIL", claim,
                         "" if not detail else "   " + detail))
    if not ok:
        problems.append(claim)


def positions(solver, rng, games, sizes=(3, 400)):
    """``(candidates, turns left)`` from games played against random guesses,
    kept where the count falls in ``sizes``."""
    out = []
    n = len(solver.weights)
    for _ in range(games):
        answer = int(rng.integers(n))
        live = solver.all_candidates()
        for turn in range(1, 5):
            guess = int(rng.integers(n))
            live = solver.filter(guess, solver.feedback(guess, answer), live)
            if sizes[0] <= len(live) <= sizes[1]:
                out.append((live, 6 - turn))
    return out


# ------------------------------------------------- exact search, brute force

def brute(table, weights, candidates, turns, penalty, memo):
    """Optimal expected guesses over every distinct split of every word, a
    loss costing ``penalty`` past the guesses spent."""
    key = (candidates.tobytes(), turns)
    if key in memo:
        return memo[key]
    w = weights[candidates]
    total = w.sum()
    if len(candidates) == 1:
        value = 1.0
    elif turns == 1:
        value = 1.0 + (1.0 - w.max() / total) * penalty
    else:
        splits = np.unique(table[:, candidates], axis=0)
        value = np.inf
        for split in splits:
            cost = 1.0
            for pattern in np.unique(split):
                if pattern == WIN_PATTERN:
                    continue
                bucket = candidates[split == pattern]
                cost += (weights[bucket].sum() / total
                         * brute(table, weights, bucket, turns - 1, penalty, memo))
            value = min(value, cost)
    memo[key] = value
    return value


def exact_search(data, rng, rounds):
    table = np.load(FEEDBACK_TABLE_PATH)
    worst, checked = 0.0, 0
    for penalty in (1.0, 5.0):
        solver = WordleSolver(data=data, mode=EXPECTED, load_cached=False,
                              loss_penalty=penalty, exact_max_branch=None)
        memo = {}
        for candidates, _ in positions(solver, rng, rounds, sizes=(2, 5)):
            for turns in (1, 2, 3):
                truth = brute(table, solver.weights, candidates, turns, penalty, memo)
                _, value = solver.exact_solve(candidates, turns)
                worst = max(worst, abs(value - truth))
                checked += 1
    check("the uncapped search finds the optimum in %d positions" % checked,
          worst < 1e-9, "worst gap %.2e" % worst)


# ------------------------------------------------------- the sweep and play

def sweep_matches_play(data, rng):
    settings = [
        ("expected", dict()),
        ("hard mode", dict(hard=True)),
        ("greedy entropy", dict(mode=ENTROPY)),
        ("a flat prior", dict(config=PriorConfig(repeat=False, curation=False))),
    ]
    for label, kw in settings:
        solver = WordleSolver(data=data, **kw)
        answers = rng.choice(len(solver.weights), 150, replace=False)
        swept = solver.every_answer(6, answers)
        played = []
        for answer in answers:
            guesses, _ = solver.play(int(answer), 6, 6)
            played.append(len(guesses) if guesses[-1] == answer else 7)
        check("%s: the sweep across cores is the games played singly" % label,
              list(swept) == played)


# ---------------------------------------------------- the ranking and the pick

def ranking(data, rng):
    settings = [("expected", dict()), ("hard mode", dict(hard=True)),
                ("greedy entropy", dict(mode=ENTROPY))]
    for label, kw in settings:
        solver = WordleSolver(data=data, **kw)
        found = positions(solver, rng, 40)
        opens, scored, ordered, distinct, siblings = 0, 0, 0, 0, 0
        for candidates, left in found:
            top = solver.top_guesses(candidates, 5, left)
            pick, _ = solver.best_guess(candidates, left)
            words = [data.word2ind[w] for w, _ in top]
            opens += words[0] == pick
            score, _ = solver.score_guess(candidates, words[0], left)
            scored += score == top[0][1]
            values = [s for _, s in top]
            better = values if solver.mode == EXPECTED else [-v for v in values]
            ordered += better == sorted(better)
            rows = {data.feedback_table[g][candidates].tobytes() for g in words}
            distinct += len(rows) == len(words)
            row = data.feedback_table[pick][candidates]
            siblings += all(np.array_equal(data.feedback_table[s][candidates], row)
                            for s in solver.split_siblings(pick, candidates))
        n = len(found)
        check("%s: the ranking opens on the pick in %d positions" % (label, n),
              opens == n, "%d of %d" % (opens, n))
        check("%s: score_guess gives the top word its ranked score" % label,
              scored == n, "%d of %d" % (scored, n))
        check("%s: the ranking runs best first" % label, ordered == n)
        check("%s: no two ranked words split alike" % label, distinct == n)
        check("%s: every sibling splits as the pick does" % label, siblings == n)


def last_turn(data, rng):
    solver = WordleSolver(data=data)
    found = positions(solver, rng, 60)
    can_win = sum(solver.best_guess(c, 1)[0] in set(c.tolist()) for c, _ in found)
    check("on the last turn the guess could be the answer, %d positions" % len(found),
          can_win == len(found))


# ------------------------------------------------ the knobs that are speed only

def fused_scores(data, rng):
    for mode in (EXPECTED, ENTROPY):
        plain = WordleSolver(data=data, mode=mode, fused=False)
        fused = WordleSolver(data=data, mode=mode, fused=True)
        found = positions(plain, rng, 30, sizes=(wordle_core.FUSED_MIN,
                                                 wordle_core.FUSED_MAX))
        same = all(np.array_equal(plain.score_all(c), fused.score_all(c))
                   for c, _ in found)
        check("%s: the answer-major scorer gives identical scores, %d positions"
              % (mode, len(found)), same)


def trainer_chunks(data, rng):
    answers = rng.choice(len(data.all_words), 150, replace=False)
    outcomes = []
    for chunks in (1, 3):
        policy = WordleSolver(data=data, mode=EXPECTED, load_cached=False,
                              answers=answers, exact_max=0)
        outcomes.append(wordle_core.policy_iteration(
            policy.core, 2, 1e-3, 3, 0, chunks=chunks))
    keys = ("params", "iterations", "fit_rmse", "objective", "distribution",
            "opening")
    same = all(outcomes[0][k] == outcomes[1][k] for k in keys)
    check("the trainer fits the same f in one chunk as in three", same)
    scored = [r["objective"] for r in outcomes[0]["history"]
              if r["objective"] is not None]
    check("the trainer keeps the round with the least objective",
          outcomes[0]["objective"] == min(scored))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--rounds", type=int, default=40,
                        help="games the brute-force positions come from")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    data = load_data()

    print("the exact search against brute force")
    exact_search(data, rng, args.rounds)
    print("\nthe sweep against the games")
    sweep_matches_play(data, rng)
    print("\nthe ranking against the pick")
    ranking(data, rng)
    last_turn(data, rng)
    print("\nspeed knobs change no result")
    fused_scores(data, rng)
    trainer_chunks(data, rng)

    print()
    if problems:
        print("%d propert%s failed" % (len(problems),
                                       "y" if len(problems) == 1 else "ies"))
        return 1
    print("every property holds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
