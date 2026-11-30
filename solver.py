"""The solver: pick a guess, apply feedback, play a game out.

`WordleSolver` is the Python face of `solver::Solver` in the Rust core.  It
resolves the prior, the fit and the pinned opening, and the core does the rest.
"""

import numpy as np

import estimator
from priors import PriorConfig, build_weights
from wordle_data import MAX_GUESSES, load_data, wordle_core

ENTROPY = "entropy"
EXPECTED = "expected"
MODES = (ENTROPY, EXPECTED)

# price of being a possible answer, in bits, for the reference policy
# IG(g) + a*p_win(g); README *Results* says where the 2 comes from
DERIVED_WIN_BONUS = 2.0

DEFAULT_DEADLINE = MAX_GUESSES

# the core's defaults, under the names the front ends and scripts use
DEFAULT_EXACT_MAX = wordle_core.DEFAULT_EXACT_MAX
DEFAULT_LOOKAHEAD_BRANCH = wordle_core.DEFAULT_LOOKAHEAD_BRANCH
DEFAULT_LOSS_PENALTY = wordle_core.DEFAULT_LOSS_PENALTY
DEFAULT_MAX_BRANCH = wordle_core.DEFAULT_MAX_BRANCH
DEFAULT_ROOT_BRANCH = wordle_core.DEFAULT_ROOT_BRANCH
MAX_TURNS = wordle_core.MAX_TURNS
BRANCH_TIE_TOL = wordle_core.BRANCH_TIE_TOL
SPLIT_TIE_TOL = wordle_core.SPLIT_TIE_TOL
SearchBudgetExceeded = wordle_core.SearchBudgetExceeded


def solver_options(args):
    """The keywords a front end's flags name.  ``--exact-max`` is a sentinel
    on the terminal, resolved per subcommand through ``default_exact_max``."""
    exact_max = args.exact_max
    if exact_max is None:
        exact_max = getattr(args, "default_exact_max", DEFAULT_EXACT_MAX)
    return {
        "use_exact": not args.no_exact,
        "exact_max": exact_max,
        "loss_penalty": args.loss_penalty,
        "exact_max_branch": None if args.exact_branch <= 0 else args.exact_branch,
        "exact_root_branch": args.exact_root_branch,
        "lookahead": args.lookahead,
        "lookahead_max_branch": args.lookahead_branch,
    }


def _ints(values):
    """Word indices as the list the core takes."""
    if isinstance(values, np.ndarray):
        return values.astype(np.int64, copy=False).tolist()
    return [int(v) for v in values]


def _indices(values):
    return np.asarray(values, dtype=np.int64)


class WordleSolver:
    """Chooses guesses under a given prior, in one of two modes.

    ``entropy`` maximizes information gain; ``expected`` minimizes E(g, S) =
    1 + sum_{r != GGGGG} p_r f(n_r), searching exactly where affordable.
    ``answers`` swaps the prior for a list weighted uniformly; ``openings``
    pins the opening, or None takes the cached fit's.  README *Hard mode* and
    *The opening is chosen by playing it out* have more.
    """

    def __init__(self, data=None, config=None, mode=EXPECTED, params=None,
                 form=None, load_cached=True,
                 use_exact=True, exact_max=DEFAULT_EXACT_MAX,
                 loss_penalty=DEFAULT_LOSS_PENALTY,
                 exact_max_branch=DEFAULT_MAX_BRANCH,
                 exact_root_branch=DEFAULT_ROOT_BRANCH, hard=False,
                 lookahead=0, lookahead_max_branch=DEFAULT_LOOKAHEAD_BRANCH,
                 lookahead_exact_max=None, fused=None, win_bonus=0.0,
                 answers=None, openings=None, temper=(1.0, 1.0)):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.data = data if data is not None else load_data()
        self.config = config if config is not None else PriorConfig()
        self.mode = mode
        self.weights = build_weights(self.data, self.config, temper)
        # a fixed answer list replaces the prior: uniform on it, zero elsewhere
        self.answers = None
        if answers is not None:
            self.answers = np.unique(np.asarray(answers, dtype=np.int64))
            self.weights = np.zeros_like(self.weights)
            self.weights[self.answers] = 1.0 / len(self.answers)

        given = params is not None
        if given:
            self.form = estimator.get_form(form)
            params = np.asarray(params, dtype=np.float64)
        elif mode == EXPECTED and load_cached:
            if form is None:
                params, self.form = estimator.load_active(self.config)
            else:
                self.form = estimator.get_form(form)
                params = estimator.load_form_params(self.config, self.form)
        else:
            # entropy mode never reads f, and load_cached=False asks for no
            # fit; expected play raises instead
            self.form = estimator.get_form(form)
            params = np.zeros(self.form.n_params, dtype=np.float64)

        # the ranking a cached fit carries holds at the settings it was made at
        defaults = (use_exact and exact_max == DEFAULT_EXACT_MAX
                    and loss_penalty == DEFAULT_LOSS_PENALTY
                    and exact_max_branch == DEFAULT_MAX_BRANCH
                    and exact_root_branch == DEFAULT_ROOT_BRANCH
                    and not lookahead and answers is None
                    and tuple(temper) == (1.0, 1.0))
        if (openings is None and not given and mode == EXPECTED
                and load_cached and defaults):
            record = estimator.load_record(self.config, form)
            openings = ([] if record is None
                        else estimator.openings_of(record, hard, self.data))
        self.openings = [(int(g), float(v)) for g, v in (openings or [])]

        self.hard = bool(hard)
        self.use_exact = use_exact
        self.exact_max = exact_max
        self.lookahead = int(lookahead)
        self.win_bonus = float(win_bonus)
        self.core = wordle_core.Solver(
            self.weights.tolist(), mode=mode, params=params.tolist(),
            form=self.form.name, hard=self.hard, use_exact=use_exact,
            exact_max=exact_max, loss_penalty=loss_penalty,
            exact_max_branch=exact_max_branch,
            exact_root_branch=exact_root_branch, lookahead=self.lookahead,
            lookahead_branch=lookahead_max_branch,
            lookahead_exact_max=lookahead_exact_max, fused=fused,
            win_bonus=self.win_bonus,
            answers=None if self.answers is None else _ints(self.answers),
            openings=self.openings)

    # ------------------------------------------------------------------ state

    @property
    def params(self):
        return np.asarray(self.core.params, dtype=np.float64)

    def set_params(self, params, form=None):
        """Swap in new estimator parameters (used between policy iterations)."""
        if form is not None:
            self.form = estimator.get_form(form)
        self.core.set_params([float(p) for p in params], self.form.name)

    def reset_memo(self):
        """Drop the cached guesses, for a sweep playing many independent
        configurations in one process.  The exact search keeps its memo; its
        values depend only on the weights."""
        self.core.reset_memo()

    def all_candidates(self):
        if self.answers is not None:
            return self.answers.copy()
        return self.data.all_candidates()

    def guess_pool(self, candidates):
        """Rows of the feedback table a guess may come from: every word, or in
        hard mode only the words that could still be the answer."""
        return candidates if self.hard else None

    def effective_size(self, candidates):
        return self.core.effective_size(_ints(candidates))

    def win_probability(self, candidates, guess):
        """Prior probability that ``guess`` is the answer, given the candidates."""
        return self.core.win_probability(_ints(candidates), int(guess))

    def filter(self, guess, pattern, candidates):
        return _indices(self.core.filter(int(guess), int(pattern), _ints(candidates)))

    def feedback(self, guess, answer):
        return self.core.feedback(int(guess), int(answer))

    @property
    def exact_hits(self):
        return self.core.exact_hits

    @property
    def exact_bailouts(self):
        return self.core.exact_bailouts

    # ----------------------------------------------------------------- search

    def score_all(self, candidates, pool=None):
        """Score for every guessable word, or, with ``pool``, for the words it
        names and in its order.  Higher is better in entropy mode, lower in
        expected."""
        pool = None if pool is None else _ints(pool)
        return np.array(self.core.score_all(_ints(candidates), pool))

    def score_one(self, guess, candidates):
        """The same score, for a single guess."""
        return self.core.score_one(int(guess), _ints(candidates))

    def at_opening(self, candidates, guesses_left=None):
        """True where the pinned ranking answers: the full list with every
        turn left, in expected mode."""
        return self.core.at_opening(_ints(candidates), guesses_left)

    def best_guess(self, candidates, guesses_left=None):
        """Return ``(guess_index, score)``: bits of information in entropy
        mode, or estimated total guesses remaining in expected mode.
        ``guesses_left`` counts this turn; at 1 the guess must be a possible
        answer."""
        return self.core.best_guess(_ints(candidates), guesses_left)

    def solved_exactly(self, candidates, guesses_left=None):
        """True if the guess for this position comes from somewhere other than
        the heuristic scorer, so its score is a true value."""
        return self.core.solved_exactly(_ints(candidates), guesses_left)

    def split_siblings(self, guess, candidates):
        """Every other word that gives the same feedback as ``guess`` against
        every candidate, and so plays identically from here on."""
        return _indices(self.core.split_siblings(int(guess), _ints(candidates)))

    def top_guesses(self, candidates, k=5, guesses_left=None):
        """``[(word, score), ...]`` for the k best guesses, best first, one
        word per distinct split.  Exact scores where the position is settled
        exactly, never mixed with estimates."""
        return [(self.data.all_words[g], s) for g, s in
                self.core.top_guesses(_ints(candidates), k, guesses_left)]

    def score_guess(self, candidates, guess, guesses_left=None):
        """``(score, exact)`` for one guess, as ``top_guesses`` scores it."""
        return self.core.score_guess(_ints(candidates), int(guess), guesses_left)

    # --------------------------------------------------------- exact search

    def exact_solve(self, candidates, turns):
        """``(guess, value)`` from the exact search alone, or
        ``SearchBudgetExceeded``."""
        return self.core.exact_solve(_ints(candidates), int(turns))

    def exact_top(self, candidates, turns, k):
        return self.core.exact_top(_ints(candidates), int(turns), int(k))

    def exact_value_of(self, candidates, turns, guess):
        return self.core.exact_value_of(_ints(candidates), int(turns), int(guess))

    # --------------------------------------------------------------- rollouts

    def play(self, answer, max_guesses=12, deadline=None):
        """Play a full game against ``answer``.

        Returns ``(guesses, states)`` where ``states[i]`` is
        ``(effective_size, candidate_count)`` of the position *before* guess i.
        ``deadline`` is the turn the game must be won by; None plays with no
        deadline, as training rollouts do.
        """
        return self.core.play(int(answer), max_guesses, deadline)

    def every_answer(self, max_guesses=MAX_GUESSES, answers=None):
        """Guesses taken with each word as the answer, or each of ``answers``,
        a loss counting as one over the limit.  Played across cores."""
        answers = None if answers is None else _ints(answers)
        return np.array(self.core.every_answer(max_guesses, answers))

    def rank_openings(self, shortlist):
        """``[(word_index, mean), ...]``: each opening in ``shortlist`` played
        behind this policy over every answer, best first."""
        return self.core.rank_openings(_ints(shortlist))


def sample_answers(weights, n_games, seed=0):
    """Draw answers from the prior, which is the distribution the estimator is
    supposed to be accurate under; numpy's ``default_rng(seed).choice``."""
    return _indices(wordle_core.sample_answers(
        np.asarray(weights, dtype=np.float64).tolist(), int(n_games), int(seed)))
