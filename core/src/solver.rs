//! Choosing a guess: the dispatch that decides which valuation answers.
//!
//! Four things can settle a position: a closed form at one or two candidates,
//! the exact search where it reaches, the heaviest candidate on the last turn,
//! and otherwise the heuristic scorer. Lend the solver a `Transposed` and
//! mid-sized positions go to `fused`, with identical scores.

use crate::estimator::{effective_size, Form};
use crate::exact::{BudgetExceeded, ExactEndgame, Solved, MAX_TURNS, SPLIT_TIE_TOL};
use crate::fused;
use crate::kernels;
use crate::memo::Memo;
use crate::source::{Source, Transposed};
use crate::sum::{pairwise, pairwise_of};

pub const DEFAULT_EXACT_MAX: usize = 60;
pub const DEFAULT_LOOKAHEAD_BRANCH: usize = 10;
pub const DEFAULT_LOSS_PENALTY: f64 = 5.0;
pub const DEFAULT_MEMO_LIMIT: usize = 200_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Maximize expected information gain, and nothing else.
    Entropy,
    /// Minimize the estimated total guesses the game will take.
    Expected,
}


/// How many positions a browser may keep. The native sweeps keep
/// `DEFAULT_MEMO_LIMIT`. See `memo`.
pub const BROWSER_MEMO_LIMIT: usize = 50_000;
pub const BROWSER_EXACT_MEMO_LIMIT: usize = 100_000;

/// The positions a solver has already worked out, held apart from the solver.
///
/// A `Solver` borrows its source and its weights, so it cannot outlive the
/// request that built it. A position's value is a pure function of the
/// position, so these outlive it, and a board sent twice is solved once.
pub struct Memos {
    best: Memo<(Vec<usize>, usize), (i64, f64)>,
    lookahead: Memo<(Vec<usize>, usize, usize), (i64, f64)>,
    exact: Memo<(Vec<usize>, usize), Solved>,
}

impl Memos {
    pub fn new() -> Memos {
        Memos {
            best: Memo::new(BROWSER_MEMO_LIMIT),
            lookahead: Memo::new(BROWSER_MEMO_LIMIT),
            exact: Memo::new(BROWSER_EXACT_MEMO_LIMIT),
        }
    }
}

impl Default for Memos {
    fn default() -> Memos {
        Memos::new()
    }
}
pub struct Solver<'a, S: Source> {
    source: &'a S,
    weights: &'a [f64],
    params: Vec<f64>,
    form: Form,
    pub mode: Mode,
    pub hard: bool,
    pub use_exact: bool,
    pub exact_max: usize,
    pub lookahead: usize,
    pub lookahead_branch: usize,
    pub lookahead_exact_max: usize,
    /// Bits paid to a guess that could itself be the answer. Priced in bits, so
    /// it only means something against information gain.
    pub win_bonus: f64,
    /// An answer-major copy of the table, or `None` to score the shipped
    /// way. A speed knob and never a behavior one: the scores are identical.
    fused: Option<&'a Transposed>,
    /// The opening ranked by playing each word out exactly, best first, which
    /// the full list with every turn left is answered from.
    openings: Vec<(usize, f64)>,
    /// A fixed answer list the game starts from, or `None` for every word.
    answers: Option<Vec<usize>>,
    exact: ExactEndgame<'a, S>,
    memo: Memo<(Vec<usize>, usize), (i64, f64)>,
    lookahead_memo: Memo<(Vec<usize>, usize, usize), (i64, f64)>,
    pub exact_hits: usize,
    pub exact_bailouts: usize,
}

impl<'a, S: Source> Solver<'a, S> {
    pub fn new(
        source: &'a S,
        weights: &'a [f64],
        params: Vec<f64>,
        form: Form,
        mode: Mode,
    ) -> Solver<'a, S> {
        Solver {
            source,
            weights,
            params,
            form,
            mode,
            hard: false,
            use_exact: true,
            exact_max: DEFAULT_EXACT_MAX,
            lookahead: 0,
            lookahead_branch: DEFAULT_LOOKAHEAD_BRANCH,
            lookahead_exact_max: DEFAULT_EXACT_MAX,
            win_bonus: 0.0,
            fused: None,
            openings: Vec::new(),
            answers: None,
            exact: ExactEndgame::new(source, weights, DEFAULT_LOSS_PENALTY),
            memo: Memo::new(DEFAULT_MEMO_LIMIT),
            lookahead_memo: Memo::new(DEFAULT_MEMO_LIMIT),
            exact_hits: 0,
            exact_bailouts: 0,
        }
    }

    /// Exchanges the solver's caches for the ones given. Called twice around a
    /// request: once to lend them, once to take back what the request added.
    pub fn swap_memos(&mut self, memos: &mut Memos) {
        std::mem::swap(&mut self.memo, &mut memos.best);
        std::mem::swap(&mut self.lookahead_memo, &mut memos.lookahead);
        self.exact.swap_memo(&mut memos.exact);
    }

    /// Lends the solver an answer-major copy of the table, which `fused`
    /// dispatches mid-sized positions to. Off unless asked for: it is a second
    /// copy of the table, and it wins nothing at the widest positions or the
    /// smallest.
    pub fn with_fused(mut self, fused: Option<&'a Transposed>) -> Self {
        self.fused = fused;
        self.exact = self.exact.with_fused(fused);
        self
    }

    pub fn with_hard(mut self, hard: bool) -> Self {
        self.hard = hard;
        self.exact = self.exact.with_hard(hard);
        self
    }

    pub fn with_loss_penalty(mut self, penalty: f64) -> Self {
        self.exact.loss_penalty = penalty;
        self.exact.bound_penalty = penalty.min(1.0);
        self
    }

    /// What a loss costs the exact search beyond the guesses spent.
    pub fn loss_penalty(&self) -> f64 {
        self.exact.loss_penalty
    }

    /// The exact search's branch caps; `None` for `max_branch` searches every
    /// split at both. See `ExactEndgame::with_branch`.
    pub fn with_branch(mut self, max_branch: Option<usize>, root_branch: Option<usize>) -> Self {
        self.exact.max_branch = max_branch;
        self.exact.root_branch = if max_branch.is_none() { None } else { root_branch };
        self
    }

    /// Starts every game from this answer list, which the weights should
    /// already be confined to.
    pub fn with_answers(mut self, answers: Option<Vec<usize>>) -> Self {
        self.answers = answers;
        self
    }

    /// The candidates a game opens on: the answer list, or every word.
    pub fn all_candidates(&self) -> Vec<usize> {
        match &self.answers {
            Some(list) => list.clone(),
            None => (0..self.n_words()).collect(),
        }
    }

    /// Swaps in new estimator parameters, and a new form if given, and drops
    /// the guesses worked out under the old ones.
    pub fn set_params(&mut self, params: Vec<f64>, form: Option<Form>) {
        self.params = params;
        if let Some(form) = form {
            self.form = form;
        }
        self.reset_memo();
    }

    pub fn params(&self) -> &[f64] {
        &self.params
    }

    pub fn form(&self) -> &Form {
        &self.form
    }

    pub fn weights(&self) -> &[f64] {
        self.weights
    }

    pub fn openings(&self) -> &[(usize, f64)] {
        &self.openings
    }

    pub fn exact_ref(&self) -> &ExactEndgame<'a, S> {
        &self.exact
    }

    /// The exact search itself, for callers asking it directly.
    pub fn exact_mut(&mut self) -> &mut ExactEndgame<'a, S> {
        &mut self.exact
    }

    pub fn with_exact_max(mut self, exact_max: usize) -> Self {
        self.exact_max = exact_max;
        self.lookahead_exact_max = exact_max;
        self
    }

    pub fn with_use_exact(mut self, use_exact: bool) -> Self {
        self.use_exact = use_exact;
        self
    }

    pub fn with_lookahead(mut self, plies: usize) -> Self {
        self.lookahead = plies;
        self
    }

    pub fn with_win_bonus(mut self, bonus: f64) -> Self {
        self.win_bonus = bonus;
        self
    }

    /// Pins the opening to an exact ranking, `(word, mean guesses)` best first.
    /// The caller passes one only at the settings it was ranked under, or to
    /// train behind it.
    pub fn with_openings(mut self, openings: Vec<(usize, f64)>) -> Self {
        self.openings = openings;
        self
    }

    /// True where the pinned ranking answers: the full list with every turn
    /// left, in expected mode.
    pub fn at_opening(&self, candidates: &[usize], guesses_left: Option<usize>) -> bool {
        !self.openings.is_empty()
            && self.mode == Mode::Expected
            && guesses_left.unwrap_or(MAX_TURNS) >= MAX_TURNS
            && candidates.len() == self.weights.len()
    }

    /// How many guessable words there are, and so how big the opening
    /// candidate set is.
    pub fn n_words(&self) -> usize {
        self.source.n_guesses()
    }

    /// Rows of the feedback table a guess may come from: every word, or in hard
    /// mode only the words that could still be the answer.
    pub fn guess_pool<'c>(&self, candidates: &'c [usize]) -> Option<&'c [usize]> {
        if self.hard {
            Some(candidates)
        } else {
            None
        }
    }

    /// The word a pooled score belongs to. Without a pool the score's own
    /// position is already the word index.
    fn row(pool: Option<&[usize]>, index: usize) -> usize {
        match pool {
            Some(p) => p[index],
            None => index,
        }
    }

    fn slice_weights(&self, candidates: &[usize]) -> Vec<f64> {
        candidates.iter().map(|&c| self.weights[c]).collect()
    }

    pub fn effective_size(&self, candidates: &[usize]) -> f64 {
        effective_size(&self.slice_weights(candidates))
    }

    /// Score for every guessable word, or, with `pool`, for the words it names
    /// and in its order. Higher is better in entropy mode, lower in expected.
    pub fn score_all(&self, candidates: &[usize], pool: Option<&[usize]>) -> Vec<f64> {
        let weights = self.slice_weights(candidates);
        match self.mode {
            Mode::Entropy => {
                let scores = fused::ig_all(self.source, self.fused, candidates, &weights, pool);
                if self.win_bonus != 0.0 {
                    self.priced_win(scores, candidates, &weights, pool)
                } else {
                    scores
                }
            }
            Mode::Expected => fused::expected_guesses_all(
                self.source,
                self.fused,
                candidates,
                &weights,
                &self.params,
                &self.form,
                pool,
            ),
        }
    }

    /// Pay each guess that could itself be the answer for the chance it is one.
    fn priced_win(
        &self,
        mut scores: Vec<f64>,
        candidates: &[usize],
        weights: &[f64],
        pool: Option<&[usize]>,
    ) -> Vec<f64> {
        let total = pairwise(weights);
        if total <= 0.0 {
            return scores;
        }
        match pool {
            None => {
                for (i, &c) in candidates.iter().enumerate() {
                    scores[c] += self.win_bonus * weights[i] / total;
                }
            }
            // candidates run ascending and a pool need not, so each pooled
            // word is searched for among the candidates
            Some(p) => {
                for (slot, guess) in p.iter().enumerate() {
                    if let Ok(i) = candidates.binary_search(guess) {
                        scores[slot] += self.win_bonus * weights[i] / total;
                    }
                }
            }
        }
        scores
    }

    /// The same score, for a single guess.
    pub fn score_one(&self, guess: usize, candidates: &[usize]) -> f64 {
        self.score_all(candidates, Some(&[guess]))[0]
    }

    /// Two turns or fewer costs one pass over the guesses, the same as scoring
    /// them heuristically, so it is always worth doing. Deeper than that, only
    /// small candidate sets are affordable.
    fn exact_applies(&self, m: usize, turns: usize, cap: Option<usize>) -> bool {
        // the exact value is a score in guesses, so it only composes with the
        // expected-guess objective; entropy mode stays a clean baseline
        if !self.use_exact || self.mode != Mode::Expected {
            return false;
        }
        turns <= 2 || m <= cap.unwrap_or(self.exact_max)
    }

    /// `(guess, score)`: bits gained in entropy mode, or estimated total
    /// guesses remaining in expected mode.
    ///
    /// `guesses_left` counts this turn; at 1 the guess must be a possible
    /// answer. The memo key holds it in full.
    pub fn best_guess(
        &mut self,
        candidates: &[usize],
        guesses_left: Option<usize>,
    ) -> (usize, f64) {
        if self.at_opening(candidates, guesses_left) {
            return self.openings[0];
        }
        let turns = guesses_left.unwrap_or(MAX_TURNS).min(MAX_TURNS);
        let key = (candidates.to_vec(), turns);
        if let Some(hit) = self.memo.get(&key) {
            return (hit.0 as usize, hit.1);
        }
        let result = self.best_guess_uncached(candidates, guesses_left, None);
        self.memo.put(key, (result.0 as i64, result.1));
        result
    }

    /// `best_guess` with the heuristic scorer choosing from `pool` instead of
    /// `guess_pool`, and no memo, since the pool is not part of its key.
    pub fn best_guess_from(
        &mut self,
        candidates: &[usize],
        guesses_left: Option<usize>,
        pool: &[usize],
    ) -> (usize, f64) {
        if self.at_opening(candidates, guesses_left) {
            return self.openings[0];
        }
        self.best_guess_uncached(candidates, guesses_left, Some(pool))
    }

    fn best_guess_uncached(
        &mut self,
        candidates: &[usize],
        guesses_left: Option<usize>,
        pool: Option<&[usize]>,
    ) -> (usize, f64) {
        let m = candidates.len();
        assert!(
            m > 0,
            "no candidates left; the feedback given is inconsistent"
        );

        if m == 1 {
            return (
                candidates[0],
                if self.mode == Mode::Entropy { 0.0 } else { 1.0 },
            );
        }

        if m == 2 {
            // exact either way: guess the likelier one, and if wrong the other
            // is known
            let weights = self.slice_weights(candidates);
            let total = pairwise(&weights);
            let p: Vec<f64> = weights.iter().map(|w| w / total).collect();
            let first = if p[0] >= p[1] { 0 } else { 1 };
            if self.mode == Mode::Entropy {
                let h = -pairwise_of(p.len(), |i| p[i] * p[i].log2());
                return (candidates[first], h);
            }
            return (candidates[first], kernels::two_candidates(p[first]));
        }

        let turns = guesses_left.unwrap_or(MAX_TURNS);
        if self.exact_applies(m, turns, None) {
            match self.exact.solve(candidates, turns) {
                Ok((guess, value)) => {
                    self.exact_hits += 1;
                    return (guess as usize, value);
                }
                Err(BudgetExceeded { .. }) => self.exact_bailouts += 1,
            }
        }

        if guesses_left == Some(1) {
            // last turn: a guess that cannot be the answer loses outright, so
            // take the likeliest candidate however uninformative it is
            let heaviest = self.heaviest(candidates);
            return (heaviest, self.score_one(heaviest, candidates));
        }

        if self.lookahead > 0 && self.mode == Mode::Expected {
            return self.lookahead_guess(candidates, turns, self.lookahead);
        }

        let pool = pool.or(self.guess_pool(candidates));
        let scores = self.score_all(candidates, pool);
        let best = match self.mode {
            Mode::Expected => kernels::argmin(&scores),
            Mode::Entropy => kernels::argmax(&scores),
        };
        (Self::row(pool, best), scores[best])
    }

    fn heaviest(&self, candidates: &[usize]) -> usize {
        let mut best = candidates[0];
        for &c in candidates {
            if self.weights[c] > self.weights[best] {
                best = c;
            }
        }
        best
    }

    /// `[(mass, members), ...]` over the non-winning feedback buckets.
    fn partition(&self, guess: usize, candidates: &[usize]) -> Vec<(f64, Vec<usize>)> {
        // one pass for the patterns and one for the distinct ones
        let scored: Vec<u8> = candidates
            .iter()
            .map(|&c| self.source.score(guess, c))
            .collect();
        let mut patterns = scored.clone();
        patterns.sort_unstable();
        patterns.dedup();

        let mut out = Vec::with_capacity(patterns.len());
        for pattern in patterns {
            if pattern == crate::feedback::WIN_PATTERN {
                continue; // winning now costs nothing further
            }
            let members: Vec<usize> = candidates
                .iter()
                .zip(&scored)
                .filter(|(_, &p)| p == pattern)
                .map(|(&c, _)| c)
                .collect();
            let mass = pairwise_of(members.len(), |i| self.weights[members[i]]);
            out.push((mass, members));
        }
        out
    }

    /// Value of a position under the branch-capped search.
    fn lookahead_value(&mut self, candidates: &[usize], turns: usize, depth: usize) -> f64 {
        let m = candidates.len();
        if m == 1 {
            return 1.0;
        }
        // how far the exact search may reach inside a lookahead sub-position; its own knob
        if self.exact_applies(m, turns, Some(self.lookahead_exact_max)) {
            match self.exact.solve(candidates, turns) {
                Ok((_, value)) => {
                    self.exact_hits += 1;
                    return value;
                }
                Err(BudgetExceeded { .. }) => self.exact_bailouts += 1,
            }
        }
        if depth == 0 || turns <= 1 {
            let pool = self.guess_pool(candidates);
            let scores = self.score_all(candidates, pool);
            return scores.iter().copied().fold(f64::INFINITY, f64::min);
        }
        self.lookahead_guess(candidates, turns, depth).1
    }

    /// `(guess, value)` from expanding the best `lookahead_branch` guesses and
    /// scoring each by what its buckets are really worth.
    ///
    /// Only the guess is pruned, never the feedback. The cap limits the fan-out
    /// at this node, and every level below pays it again.
    fn lookahead_guess(
        &mut self,
        candidates: &[usize],
        turns: usize,
        depth: usize,
    ) -> (usize, f64) {
        let key = (candidates.to_vec(), turns, depth);
        if let Some(hit) = self.lookahead_memo.get(&key) {
            return (hit.0 as usize, hit.1);
        }

        let pool = self.guess_pool(candidates);
        let scores = self.score_all(candidates, pool);
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| {
            scores[a]
                .partial_cmp(&scores[b])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        order.truncate(self.lookahead_branch);
        let total = pairwise_of(candidates.len(), |i| self.weights[candidates[i]]);

        let mut best_guess = Self::row(pool, order[0]);
        let mut best_value = f64::INFINITY;
        for &slot in &order {
            let guess = Self::row(pool, slot);
            let mut value = 1.0;
            for (mass, members) in self.partition(guess, candidates) {
                value += mass / total * self.lookahead_value(&members, turns - 1, depth - 1);
                if value >= best_value {
                    break; // the remaining buckets can only add to it
                }
            }
            if value < best_value {
                best_value = value;
                best_guess = guess;
            }
        }

        self.lookahead_memo
            .put(key, (best_guess as i64, best_value));
        (best_guess, best_value)
    }

    /// True if the guess for this position comes from somewhere other than the
    /// heuristic scorer, so its score is a true value rather than an estimate.
    pub fn solved_exactly(&self, candidates: &[usize], guesses_left: Option<usize>) -> bool {
        let turns = guesses_left.unwrap_or(MAX_TURNS);
        candidates.len() <= 2
            || guesses_left == Some(1)
            || self.exact_applies(candidates.len(), turns, None)
    }

    /// `[(guess, score), ...]` for the k best guesses, best first.
    ///
    /// One word per distinct split; `split_siblings` names the rest. Where the
    /// solver settles the position exactly the scores are true values, and the
    /// list never mixes those with estimates.
    pub fn top_guesses(
        &mut self,
        candidates: &[usize],
        k: usize,
        guesses_left: Option<usize>,
    ) -> Vec<(usize, f64)> {
        let k = k.max(1);
        if self.at_opening(candidates, guesses_left) {
            return self.openings.iter().take(k).copied().collect();
        }
        if self.solved_exactly(candidates, guesses_left) {
            if let Some(top) = self.exact_top(candidates, k, guesses_left) {
                return top;
            }
        }

        let pool = self.guess_pool(candidates);
        let scores = self.score_all(candidates, pool);
        let mut order: Vec<usize> = (0..scores.len()).collect();
        // stable, so a tie leaves the winner where argmin and argmax have it
        // and the ranking opens on the guess best_guess would play
        order.sort_by(|&a, &b| {
            let (x, y) = if self.mode == Mode::Entropy {
                (scores[b], scores[a])
            } else {
                (scores[a], scores[b])
            };
            x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut kept: Vec<(usize, f64, Vec<u8>)> = Vec::new();
        for i in order {
            let guess = Self::row(pool, i);
            let score = scores[i];
            let split: Vec<u8> = candidates
                .iter()
                .map(|&c| self.source.score(guess, c))
                .collect();
            let duplicate = kept
                .iter()
                .any(|(_, seen, other)| (score - seen).abs() <= SPLIT_TIE_TOL && *other == split);
            if duplicate {
                continue;
            }
            kept.push((guess, score, split));
            if kept.len() == k {
                break;
            }
        }
        kept.into_iter().map(|(g, s, _)| (g, s)).collect()
    }

    /// `[(guess, value), ...]` for a position settled without the heuristic
    /// scorer, or `None` where the exact search ran out of budget. The same
    /// cases `best_guess_uncached` decides, reporting the runners-up too.
    fn exact_top(
        &mut self,
        candidates: &[usize],
        k: usize,
        guesses_left: Option<usize>,
    ) -> Option<Vec<(usize, f64)>> {
        let m = candidates.len();
        if m == 1 {
            let value = if self.mode == Mode::Entropy { 0.0 } else { 1.0 };
            return Some(vec![(candidates[0], value)]);
        }
        if m == 2 {
            let weights = self.slice_weights(candidates);
            let total = pairwise(&weights);
            let p: Vec<f64> = weights.iter().map(|w| w / total).collect();
            // equal weights leave the winner where best_guess has it
            let order = if p[0] >= p[1] { [0, 1] } else { [1, 0] };
            if self.mode == Mode::Entropy {
                let h = -pairwise_of(p.len(), |i| p[i] * p[i].log2());
                return Some(order.iter().map(|&i| (candidates[i], h)).collect());
            }
            return Some(
                order
                    .iter()
                    .map(|&i| (candidates[i], kernels::two_candidates(p[i])))
                    .collect(),
            );
        }
        let turns = guesses_left.unwrap_or(MAX_TURNS);
        if self.exact_applies(m, turns, None) {
            return match self.exact.top(candidates, turns, k) {
                Ok(top) => {
                    self.exact_hits += 1;
                    Some(top.into_iter().map(|(g, v)| (g as usize, v)).collect())
                }
                Err(BudgetExceeded { .. }) => {
                    self.exact_bailouts += 1;
                    None
                }
            };
        }
        if guesses_left == Some(1) {
            // a guess that cannot be the answer loses outright, so the ranking
            // is the candidates by weight however uninformative they are
            let mut order: Vec<usize> = (0..m).collect();
            order.sort_by(|&a, &b| {
                self.weights[candidates[b]]
                    .partial_cmp(&self.weights[candidates[a]])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let best: Vec<usize> = order.iter().take(k).map(|&i| candidates[i]).collect();
            let scores = self.score_all(candidates, Some(&best));
            return Some(best.into_iter().zip(scores).collect());
        }
        None
    }

    /// `(score, exact)` for one guess, taken the way `top_guesses` takes the
    /// scores it ranks, so a word in its list scores here as it scored there.
    pub fn score_guess(
        &mut self,
        candidates: &[usize],
        guess: usize,
        guesses_left: Option<usize>,
    ) -> (f64, bool) {
        if self.at_opening(candidates, guesses_left) {
            if let Some(&(_, value)) = self.openings.iter().find(|(g, _)| *g == guess) {
                return (value, true);
            }
        }
        // entropy mode's closed forms are its own information gain, in bits
        if self.mode == Mode::Expected && self.solved_exactly(candidates, guesses_left) {
            let turns = guesses_left.unwrap_or(MAX_TURNS);
            if let Ok(value) = self.exact.value_of(candidates, turns, guess) {
                return (value, true);
            }
        }
        (self.score_one(guess, candidates), false)
    }

    /// The prior probability that `guess` is itself the answer, here.
    pub fn win_probability(&self, candidates: &[usize], guess: usize) -> f64 {
        let total = pairwise_of(candidates.len(), |i| self.weights[candidates[i]]);
        if total <= 0.0 {
            return 0.0;
        }
        let mine: Vec<f64> = candidates
            .iter()
            .filter(|&&c| c == guess)
            .map(|&c| self.weights[c])
            .collect();
        pairwise(&mine) / total
    }

    /// Every other word that gives the same feedback as `guess` against every
    /// candidate, and so plays identically from here on.
    pub fn split_siblings(&self, guess: usize, candidates: &[usize]) -> Vec<usize> {
        kernels::same_split(self.source, candidates, guess, self.guess_pool(candidates))
            .into_iter()
            .filter(|&w| w != guess)
            .collect()
    }

    pub fn filter(&self, guess: usize, pattern: u8, candidates: &[usize]) -> Vec<usize> {
        kernels::filter_candidates(self.source, guess, pattern, candidates)
    }

    pub fn feedback(&self, guess: usize, answer: usize) -> u8 {
        self.source.score(guess, answer)
    }

    pub fn reset_memo(&mut self) {
        self.memo.clear();
        self.lookahead_memo.clear();
    }
}
