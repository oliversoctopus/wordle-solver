//! Playing games out, and the sweep over every possible answer.
//!
//! The solver is deterministic, so `every_answer` is the entire sample space
//! and the mean it feeds is computed, not estimated.

#[cfg(not(target_arch = "wasm32"))]
use crate::exact::BRANCH_TIE_TOL;
use crate::solver::Solver;
use crate::source::Source;
use crate::sum::{pairwise, pairwise_of};

pub const MAX_GUESSES: usize = 6;

/// How many of `f`'s best openings a fit's ranking plays out exactly;
/// `estimator.OPENING_SHORTLIST`.
pub const OPENING_SHORTLIST: usize = 5;

/// A position as it stood before a guess: its effective size and its count.
pub type State = (f64, usize);

/// Plays a full game against `answer`, returning the guesses and the state
/// before each.
///
/// `deadline` is the turn on which the game must be won, which restricts that
/// turn's guess to possible answers. `None` plays with no deadline at all, so
/// the recorded counts are unbiased estimates of the value function -- which is
/// what training rollouts want and what measured results do not.
pub fn play<S: Source>(
    solver: &mut Solver<S>,
    answer: usize,
    max_guesses: usize,
    deadline: Option<usize>,
) -> (Vec<usize>, Vec<State>) {
    let mut candidates = solver.all_candidates();
    let mut guesses = Vec::new();
    let mut states = Vec::new();

    for turn in 1..=max_guesses {
        states.push((solver.effective_size(&candidates), candidates.len()));
        let guesses_left = deadline.map(|d| (d + 1).saturating_sub(turn).max(1));
        let (guess, _) = solver.best_guess(&candidates, guesses_left);
        guesses.push(guess);
        if guess == answer {
            return (guesses, states);
        }
        let pattern = solver.feedback(guess, answer);
        candidates = solver.filter(guess, pattern, &candidates);
    }
    (guesses, states)
}

/// Guesses taken with each word in turn as the answer.
///
/// A loss counts as one guess over the limit, the convention every measured
/// result in this repository uses.
pub fn every_answer<S: Source>(solver: &mut Solver<S>, max_guesses: usize) -> Vec<f64> {
    let n = solver.n_words();
    let mut out = vec![0.0; n];
    for (answer, slot) in out.iter_mut().enumerate() {
        *slot = length(solver, answer, max_guesses);
    }
    out
}

/// The same sweep, played a few games at a time.
///
/// The games are independent and a memo holds pure functions of a position,
/// so this returns the same lengths as `every_answer`, in the same order.
/// The kernels already spread each scan across every core; this gives a core
/// somewhere to go while one game is between scans. Two or three games in
/// flight covers that; README *Keeping the port in step* has the measurement.
#[cfg(not(target_arch = "wasm32"))]
pub fn every_answer_across_cores<'a, S, F>(n: usize, max_guesses: usize, solver: F) -> Vec<f64>
where
    S: Source + 'a,
    F: Fn() -> Solver<'a, S> + Sync,
{
    let everything: Vec<usize> = (0..n).collect();
    lengths_of(&everything, max_guesses, solver)
}

/// The same sweep over the answers given, in their order.
#[cfg(not(target_arch = "wasm32"))]
pub fn lengths_of<'a, S, F>(answers: &[usize], max_guesses: usize, solver: F) -> Vec<f64>
where
    S: Source + 'a,
    F: Fn() -> Solver<'a, S> + Sync,
{
    use rayon::prelude::*;

    let chunk = answers.len().div_ceil(SWEEP_CHUNKS).max(1);
    let mut out = vec![0.0; answers.len()];
    out.par_chunks_mut(chunk).enumerate().for_each(|(b, slot)| {
        let mut solver = solver();
        for (i, cell) in slot.iter_mut().enumerate() {
            *cell = length(&mut solver, answers[b * chunk + i], max_guesses);
        }
    });
    out
}

/// The openings in `shortlist` ranked by the mean each scores with every word
/// played behind it, best first, as `(word, mean)`. A tie goes to the lower
/// word index over the mean rounded to `BRANCH_TIE_TOL`. `solver` builds the
/// policy behind the opening.
#[cfg(not(target_arch = "wasm32"))]
pub fn rank_openings<'a, S, F>(shortlist: &[usize], weights: &[f64], solver: F) -> Vec<(usize, f64)>
where
    S: Source + 'a,
    F: Fn() -> Solver<'a, S> + Sync,
{
    let n = weights.len();
    let everything: Vec<usize> = (0..n).collect();
    let mut ranked: Vec<(usize, f64)> = shortlist
        .iter()
        .map(|&word| {
            let forced = || solver().with_openings(vec![(word, 0.0)]);
            assert!(forced().at_opening(&everything, None), "openings are ranked in expected mode");
            let lengths = every_answer_across_cores(n, MAX_GUESSES, forced);
            (word, exact_stats(&lengths, weights, MAX_GUESSES).0)
        })
        .collect();
    let key = |v: f64| (v / BRANCH_TIE_TOL + 0.5).floor();
    ranked.sort_by(|a, b| {
        key(a.1)
            .partial_cmp(&key(b.1))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    ranked
}

/// Games in flight at once. Not a thread count -- the threads are the kernels'
/// -- but how many of them may be between scans before the cache gives out.
#[cfg(not(target_arch = "wasm32"))]
pub const SWEEP_CHUNKS: usize = 3;

/// Guesses taken against one answer, a loss counting as one over the limit.
fn length<S: Source>(solver: &mut Solver<S>, answer: usize, max_guesses: usize) -> f64 {
    let (guesses, _) = play(solver, answer, max_guesses, Some(max_guesses));
    if guesses.last() == Some(&answer) {
        guesses.len() as f64
    } else {
        (max_guesses + 1) as f64
    }
}

/// What the search minimizes, from a mean that counts a loss as one guess over
/// the limit: each loss costs `loss_penalty` over the guesses spent, not one.
pub fn objective(mean: f64, loss: f64, loss_penalty: f64) -> f64 {
    mean + (loss_penalty - 1.0) * loss
}

/// Prior-weighted mean and loss probability -- computed, not estimated.
pub fn exact_stats(lengths: &[f64], weights: &[f64], max_guesses: usize) -> (f64, f64) {
    let limit = max_guesses as f64;
    let mean = pairwise_of(lengths.len(), |i| weights[i] * lengths[i]);
    let lost: Vec<f64> = lengths
        .iter()
        .zip(weights)
        .filter(|(&len, _)| len > limit)
        .map(|(_, &w)| w)
        .collect();
    (mean, pairwise(&lost))
}
