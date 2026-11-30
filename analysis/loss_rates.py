"""Greedy entropy against the estimator, by how often each loses, exactly.

Plays all 12,947 words once under the shipped prior for four policies, and
the 2,309 curated words unweighted.  A live figure, rerun by `refresh.py`.
Backs README *Greedy entropy loses less, not more*.
"""

import numpy as np

import common
from priors import PriorConfig
from solver import ENTROPY, EXPECTED, WordleSolver
from wordle_data import MAX_GUESSES, load_data

data = load_data()
curated = set(common.load("wordles.json"))


def play_all(solver):
    """Guesses taken for every word as the answer, a loss counted as one over."""
    lengths = np.empty(len(solver.weights))
    for answer in range(len(lengths)):
        guesses, _ = solver.play(answer, max_guesses=MAX_GUESSES,
                                 deadline=MAX_GUESSES)
        solved = guesses[-1] == answer
        lengths[answer] = len(guesses) if solved else MAX_GUESSES + 1
    return lengths, solver.weights


def policies():
    """The four policies over every word, and the curated-list sweep.

    Every row plays the same 12,947 answers, so a difference between two rows is
    a difference in policy and nothing else.  Which words each row loses is a
    set, not a count, so "are the losses the same losses" is answered by
    intersecting them rather than by a test.
    """
    config = PriorConfig()
    rows = {
        "greedy entropy": WordleSolver(data=data, config=config, mode=ENTROPY),
        "expected, no exact search, penalty 1": WordleSolver(
            data=data, config=config, mode=EXPECTED, use_exact=False,
            loss_penalty=1.0),
        "expected, exact-max 24, penalty 5": WordleSolver(
            data=data, config=config, mode=EXPECTED, exact_max=24),
        "expected, exact-max 60, penalty 5 (default)": WordleSolver(
            data=data, config=config, mode=EXPECTED),
    }

    common.header("Policies, over every word as the answer")
    print(f"  {'policy':<44} {'mean':>8} {'loss prob':>10} {'solve rate':>11}")
    played, table, losses = {}, [], {}
    for label, solver in rows.items():
        lengths, weights = play_all(solver)
        played[label] = lengths
        lost = lengths > MAX_GUESSES
        loss = float(weights[lost].sum())
        mean = float(weights @ lengths)
        print(f"  {label:<44} {mean:8.4f} "
              f"{loss * 100:9.4f}% {(1 - loss) * 100:10.4f}%")
        losses[label] = loss * 100
        cells = (label, f"{mean:.4f}",
                 f"{loss * 100:.4f}%", f"{(1 - loss) * 100:.4f}%")
        table.append(tuple(f"**{c}**" for c in cells) if "default" in label else cells)
    common.record("policies.table", common.md_table(
        ["policy", "mean", "loss probability", "solve rate"], table))
    entropy_loss, bare_loss, _, default_loss = losses.values()
    common.record("policies.loss_ratio", default_loss / entropy_loss)
    common.record("policies.default_loss", default_loss)
    # the share of the bare estimator's excess over entropy the defaults remove
    common.record("policies.closed",
                  100 * (bare_loss - default_loss) / (bare_loss - entropy_loss))
    # what a 200-game benchmark sees: the chance it meets no loss at all
    for key, label in (("entropy", list(rows)[0]), ("default", list(rows)[-1])):
        common.record(f"policies.benchmark_clean.{key}",
                      100 * (1 - losses[label] / 100) ** 200)

    labels = list(rows)
    entropy = played[labels[0]] > MAX_GUESSES
    default = played[labels[-1]] > MAX_GUESSES
    print(f"\n  entropy loses {int(entropy.sum())} words, the default "
          f"{int(default.sum())}, sharing {int((entropy & default).sum())}")
    common.record("policies.default_lost", int(default.sum()))
    common.record("policies.entropy_lost", int(entropy.sum()))
    common.record("policies.shared_lost", int((entropy & default).sum()))
    never = np.array([w not in curated for w in data.all_words])
    common.record("policies.default_lost_uncurated", int((default & never).sum()))
    common.record("policies.default_lost_uncurated_mass",
                  100 * weights[default & never].sum() / weights[default].sum())

    curated_idx = np.array([i for i, word in enumerate(data.all_words)
                            if word in curated])
    print(f"\n  all {len(curated_idx)} curated words as the answer, unweighted:")
    table = []
    for label, lengths in played.items():
        sub = lengths[curated_idx]
        lost = [data.all_words[curated_idx[i]] for i in np.where(sub > MAX_GUESSES)[0]]
        print(f"    {label:<44} mean {sub.mean():.4f}  worst {int(sub.max())}  "
              f"losses {len(lost)} / {len(curated_idx)}")
        if lost:
            print(f"      {' '.join(sorted(lost))}")
        if label in (labels[0], labels[-1]):
            shown = "greedy entropy" if label == labels[0] else "expected (defaults)"
            table.append((shown, f"{sub.mean():.4f}", str(int(sub.max())),
                          f"{len(lost)} / {len(curated_idx)}"))
        if label == labels[-1]:
            common.record("curated.losses", len(lost))
            common.record("curated.lost_words", ", ".join(f"`{w}`" for w in sorted(lost)))
            used = {r["solution"] for r in common.solutions()}
            common.record("curated.lost_used", sum(1 for w in lost if w in used))
    common.record("curated.table", common.md_table(
        ["policy", "mean", "worst", "losses"], table))


policies()
