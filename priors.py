"""The answer prior, assembled from two independently toggleable assumptions.

The editor picks a used word with probability ``repeat_prob`` (the *repeat*
prior), and otherwise an unused word that is off the curated 2022 list with
probability ``noncurated_prob`` (the *curation* prior).  Either prior can be
off, and that split is then not made.  Each group also has a *shape*, how its
mass is spread over its members; both default to the sharpened shape, and
``uniform`` gives a flat spread.  README *The two priors* has what each is
worth.
"""

import os
from dataclasses import dataclass

import numpy as np

from wordle_data import DATA_DIR, wordle_core

WORDLEBOT_PATH = os.path.join(DATA_DIR, "wordlebot_weights.json")
ANSWER_LIKE_PATH = os.path.join(DATA_DIR, "answer_like.json")

# the frozen copy the live list is validated against; `wordlebot.py` rebuilds it
# and `analysis/curation_shapes.py` scores it
WORDLEBOT_SNAPSHOT_DATE = "2023-10-12"
WORDLEBOT_SNAPSHOT_PATH = os.path.join(
    DATA_DIR, f"wordlebot_weights_{WORDLEBOT_SNAPSHOT_DATE}.json")

# the shipped settings live in `core/src/priors.rs`; README *The regime the
# defaults describe* has where the two rates come from
DEFAULT_REPEAT_PROB = wordle_core.DEFAULT_REPEAT_PROB
DEFAULT_NONCURATED_PROB = wordle_core.DEFAULT_NONCURATED_PROB
RECENT_PUZZLES = wordle_core.RECENT_PUZZLES
BIN_WIDTH = wordle_core.BIN_WIDTH
BIN_ALPHA = wordle_core.BIN_ALPHA
FREQ_TEMPERATURE = wordle_core.FREQ_TEMPERATURE
OFFLIST_HEDGE = wordle_core.OFFLIST_HEDGE

REPEAT_SHAPES = ("uniform", "binned")
CURATION_SHAPES = ("uniform", "frequency", "wordlebot")

@dataclass(frozen=True)
class PriorConfig:
    """Which priors are enabled, plus the probabilities they use."""

    repeat: bool = True
    curation: bool = True
    repeat_prob: float = DEFAULT_REPEAT_PROB
    noncurated_prob: float = DEFAULT_NONCURATED_PROB
    repeat_shape: str = "binned"
    curation_shape: str = "wordlebot"

    def __post_init__(self):
        if self.repeat_shape not in REPEAT_SHAPES:
            raise ValueError(f"repeat_shape must be one of {REPEAT_SHAPES}")
        if self.curation_shape not in CURATION_SHAPES:
            raise ValueError(f"curation_shape must be one of {CURATION_SHAPES}")

    @property
    def slug(self):
        """Filename-safe key; one per prior, shapes included.

        The shape belongs in the key because the best form of f depends on it:
        'sqrt' is right for the uniform shapes and picks the wrong opening word
        for the sharpened ones.
        """
        parts = [f"repeat{int(self.repeat)}", f"curation{int(self.curation)}"]
        if self.repeat and self.repeat_shape != "uniform":
            parts.append(f"r-{self.repeat_shape}")
        if self.curation and self.curation_shape != "uniform":
            parts.append(f"c-{self.curation_shape}")
        return "_".join(parts)

    def flags(self):
        """The `wordle_solver.py` flags that rebuild this configuration, so a
        message about a missing fit can name the command that makes it."""
        out = []
        if not self.repeat:
            out.append("--no-repeat-prior")
        else:
            if self.repeat_prob != DEFAULT_REPEAT_PROB:
                out.append(f"--repeat-prob {self.repeat_prob:g}")
            if self.repeat_shape != PriorConfig.repeat_shape:
                out.append(f"--repeat-shape {self.repeat_shape}")
        if not self.curation:
            out.append("--no-curation-prior")
        else:
            if self.noncurated_prob != DEFAULT_NONCURATED_PROB:
                out.append(f"--noncurated-prob {self.noncurated_prob:g}")
            if self.curation_shape != PriorConfig.curation_shape:
                out.append(f"--curation-shape {self.curation_shape}")
        return out

    def describe(self):
        parts = []
        parts.append(
            f"repeat prior {'ON' if self.repeat else 'OFF'}"
            + (f" (p={self.repeat_prob:.3g}, {self.repeat_shape})"
               if self.repeat else "")
        )
        parts.append(
            f"curation prior {'ON' if self.curation else 'OFF'}"
            + (f" (p={self.noncurated_prob:.3g}, {self.curation_shape})"
               if self.curation else "")
        )
        return ", ".join(parts)

    def fingerprint(self):
        """Everything a cached fit depends on besides the rollouts themselves."""
        return {
            "repeat": self.repeat,
            "curation": self.curation,
            "repeat_prob": self.repeat_prob if self.repeat else None,
            "noncurated_prob": self.noncurated_prob if self.curation else None,
            "repeat_shape": self.repeat_shape if self.repeat else None,
            "curation_shape": self.curation_shape if self.curation else None,
        }


ALL_CONFIGS = [
    PriorConfig(repeat=r, curation=c)
    for r in (False, True)
    for c in (False, True)
] + [
    # the fallback curation shape, which needs no vendored word list
    PriorConfig(curation_shape="frequency"),
]


def depends_on_answer_record(config):
    """Does this prior read the answer record at all?

    `build_weights` consults the used-word mask only under ``config.repeat``, so
    a repeat-off prior -- and every fit and prior-weighted figure made under it
    -- is unchanged when `solutions.py --write` extends the record.
    """
    return config.repeat


def build_weights(data, config, temper=(1.0, 1.0)):
    """Return the prior over answers as a length-``n_words`` probability vector.

    Every word keeps a strictly positive weight so that log-weights stay finite.
    ``temper`` raises the (repeat, curation) shapes to a power before each
    group renormalizes; nothing ships anything but 1.  `priors::build_weights`.
    """
    return np.asarray(wordle_core.build_weights(
        config, data.curated_list, data.past_solutions, temper),
        dtype=np.float64)


def regime_stats(data):
    """The rates the two default probabilities are set from, measured rather
    than written down, so they follow ``solutions.json`` as it grows.

    The regime starts at the first repeat in the record; off-list is
    conditional on not being a repeat.  ``recent`` is the same pair over the
    last ``RECENT_PUZZLES``.  `priors::regime_stats`.
    """
    return wordle_core.regime_stats(data.curated_list, data.past_solutions,
                                    data.puzzle_numbers)
