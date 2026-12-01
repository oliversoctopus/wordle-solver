//! Policy iteration: fit `f`, act greedily on it, refit, until the fit settles.
//!
//! Every round plays every answer the prior gives weight, and each sample
//! counts by its answer's weight. Rollouts have no deadline, so the targets
//! are the value function; each round's policy is also scored exactly under
//! the deadline by the objective the search minimizes, and the best-scoring
//! policy is what comes back. Round 0 is seeded with greedy entropy.
//!
//! `train.policy_iteration` reports the outcome and `estimator.save_params`
//! writes it, so the cache keeps one writer and one format.

use std::time::Instant;

use crate::estimator::{f_eval, Form};
use crate::fit::fit;
use crate::game::{objective, play, MAX_GUESSES, SWEEP_CHUNKS};
use crate::solver::{Mode, Solver};
use crate::source::Source;
use crate::sum::pairwise_of;

/// `f` is only ever asked about buckets of three or more, since one and two are
/// closed forms, so it is only fitted on those.
pub const MIN_COUNT_FOR_FIT: usize = 3;
/// Training games run long enough to finish rather than to a deadline.
pub const MAX_ROLLOUT_GUESSES: usize = 12;
/// The real limit, which scoring does apply.
pub const DEADLINE: usize = MAX_GUESSES;

#[derive(Clone)]
pub struct Options {
    pub max_iters: usize,
    pub tol: f64,
    pub patience: usize,
    /// Games in flight at once, in the rollouts and in the scoring sweep.
    pub chunks: usize,
    pub score_chunks: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            max_iters: 8,
            tol: 1e-3,
            patience: 3,
            chunks: SWEEP_CHUNKS,
            score_chunks: SWEEP_CHUNKS,
        }
    }
}

/// Fitting samples, each carrying its answer's prior weight, and each game's
/// length with no deadline.
#[derive(Default)]
pub struct Rollouts {
    pub n_eff: Vec<f64>,
    pub counts: Vec<usize>,
    pub targets: Vec<f64>,
    pub weights: Vec<f64>,
    pub lengths: Vec<usize>,
    pub game_weights: Vec<f64>,
}

/// A policy scored over every answer under the deadline, a loss counting as
/// one guess over in `mean`.
#[derive(Clone)]
pub struct Score {
    pub mean: f64,
    pub loss: f64,
    pub objective: f64,
    /// Prior mass on each game length, a loss as `DEADLINE + 1`.
    pub distribution: Vec<(usize, f64)>,
}

pub struct Round {
    pub label: String,
    /// Weighted mean of the deadline-free rollouts.
    pub rollout_mean: f64,
    /// The policy's exact score; `None` for the entropy seed.
    pub score: Option<Score>,
    /// `f`'s error against the rollouts its own policy played.
    pub fit_rmse: Option<f64>,
    pub policy_params: Option<Vec<f64>>,
    pub fitted_params: Vec<f64>,
    pub terms_used: usize,
    pub seconds: f64,
}

pub struct Outcome {
    pub params: Vec<f64>,
    pub terms_used: usize,
    pub iterations: usize,
    pub converged: bool,
    pub entropy_baseline: f64,
    pub loss_penalty: f64,
    pub kept: Score,
    pub fit_rmse: f64,
    pub opening: usize,
    pub opening_score: f64,
    pub history: Vec<Round>,
}

/// Play every answer and keep the (state, guesses-still-needed) samples, each
/// weighted by its answer's entry in `prior`.
pub fn collect_rollouts<S: Source>(
    solver: &mut Solver<S>,
    answers: &[usize],
    prior: &[f64],
) -> Rollouts {
    let mut out = Rollouts::default();
    for &answer in answers {
        let (guesses, states) = play(solver, answer, MAX_ROLLOUT_GUESSES, None);
        let total = guesses.len();
        out.lengths.push(total);
        out.game_weights.push(prior[answer]);
        // states[0] is the whole word list, identical in every game and never an
        // argument to f, so it is not a fitting sample
        for (depth, &(size, count)) in states.iter().enumerate().skip(1) {
            out.n_eff.push(size);
            out.counts.push(count);
            out.targets.push((total - depth) as f64);
            out.weights.push(prior[answer]);
        }
    }
    out
}

/// The same rollouts, a few games in flight at once.
///
/// Chunks are collected in index order and each game's samples are appended
/// whole, so the fit sees the identical vector in the identical order: a speed
/// knob, never a behavior one. README *Fitting in Rust* says when it is on.
#[cfg(not(target_arch = "wasm32"))]
pub fn collect_rollouts_across_cores<'a, S, F>(
    answers: &[usize],
    prior: &[f64],
    chunks: usize,
    build: F,
) -> Rollouts
where
    S: Source + 'a,
    F: Fn() -> Solver<'a, S> + Sync,
{
    use rayon::prelude::*;

    if chunks <= 1 {
        return collect_rollouts(&mut build(), answers, prior);
    }
    let chunk = answers.len().div_ceil(chunks).max(1);
    let pieces: Vec<Rollouts> = answers
        .par_chunks(chunk)
        .map(|slice| collect_rollouts(&mut build(), slice, prior))
        .collect();

    let mut out = Rollouts::default();
    for piece in pieces {
        out.n_eff.extend(piece.n_eff);
        out.counts.extend(piece.counts);
        out.targets.extend(piece.targets);
        out.weights.extend(piece.weights);
        out.lengths.extend(piece.lengths);
        out.game_weights.extend(piece.game_weights);
    }
    out
}

/// Guesses each answer took under the real limit, a loss counting as one over.
#[cfg(not(target_arch = "wasm32"))]
fn lengths_across_cores<'a, S, F>(answers: &[usize], chunks: usize, build: F) -> Vec<usize>
where
    S: Source + 'a,
    F: Fn() -> Solver<'a, S> + Sync,
{
    use rayon::prelude::*;

    let chunk = answers.len().div_ceil(chunks.max(1)).max(1);
    answers
        .par_chunks(chunk)
        .map(|slice| {
            let mut solver = build();
            slice
                .iter()
                .map(|&answer| {
                    let (guesses, _) = play(&mut solver, answer, DEADLINE, Some(DEADLINE));
                    // play stops after DEADLINE guesses whether or not it has won
                    if guesses.last() == Some(&answer) {
                        guesses.len()
                    } else {
                        DEADLINE + 1
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<Vec<usize>>>()
        .concat()
}

/// The policy `build` makes, played against every answer in `answers` under
/// the deadline and scored by the prior.
#[cfg(not(target_arch = "wasm32"))]
pub fn score_policy<'a, S, F>(
    answers: &[usize],
    prior: &[f64],
    loss_penalty: f64,
    chunks: usize,
    build: F,
) -> Score
where
    S: Source + 'a,
    F: Fn() -> Solver<'a, S> + Sync,
{
    let lengths = lengths_across_cores(answers, chunks, build);
    let weight = |i: usize| prior[answers[i]];
    let total = pairwise_of(answers.len(), weight);
    let mean = pairwise_of(answers.len(), |i| weight(i) * lengths[i] as f64) / total;
    let loss = pairwise_of(answers.len(), |i| {
        if lengths[i] > DEADLINE {
            weight(i)
        } else {
            0.0
        }
    }) / total;
    let distribution = (1..=DEADLINE + 1)
        .map(|length| {
            let mass = pairwise_of(answers.len(), |i| {
                if lengths[i] == length {
                    weight(i)
                } else {
                    0.0
                }
            });
            (length, mass / total)
        })
        .filter(|&(_, mass)| mass > 0.0)
        .collect();
    Score {
        mean,
        loss,
        objective: objective(mean, loss, loss_penalty),
        distribution,
    }
}

/// The samples `f` decides, with their targets and weights.
fn kept(rollouts: &Rollouts) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut n_eff = Vec::new();
    let mut targets = Vec::new();
    let mut weights = Vec::new();
    for i in 0..rollouts.counts.len() {
        if rollouts.counts[i] >= MIN_COUNT_FOR_FIT {
            n_eff.push(rollouts.n_eff[i]);
            targets.push(rollouts.targets[i]);
            weights.push(rollouts.weights[i]);
        }
    }
    (n_eff, targets, weights)
}

/// `n_max` is the largest effective size `f` must stay monotone up to: the full
/// word count, so a bucket wider than anything seen in training can never be
/// scored as cheaper than a narrower one.
pub fn fit_from_rollouts(rollouts: &Rollouts, form: &Form, n_max: f64) -> (Vec<f64>, usize) {
    let (n_eff, targets, weights) = kept(rollouts);
    fit(&n_eff, &targets, &weights, form, n_max)
}

/// How far `f` sits from the guesses actually needed on the states it decides,
/// as a weighted root mean square.
pub fn fit_rmse(rollouts: &Rollouts, params: &[f64], form: &Form) -> f64 {
    let (n_eff, targets, weights) = kept(rollouts);
    if n_eff.is_empty() {
        return f64::NAN;
    }
    let total = pairwise_of(weights.len(), |i| weights[i]);
    let squares = pairwise_of(n_eff.len(), |i| {
        let gap = f_eval(n_eff[i], params, form) - targets[i];
        weights[i] * gap * gap
    });
    (squares / total).sqrt()
}

/// Fit `f` for one prior combination.
///
/// The policy is greedy, so a small change in `f` can flip a guess and the
/// loop need not converge; it also stops when the objective stops improving,
/// and returns the parameters whose policy scored best. `build` makes the
/// rollout policy for parameters and a mode; `build_scored` makes the policy
/// a round is scored as, whose loss penalty sets the objective.
pub fn policy_iteration<'a, S, B, C>(
    weights: &[f64],
    form: &Form,
    n_words: usize,
    options: &Options,
    build: B,
    build_scored: C,
) -> Outcome
where
    S: Source + 'a,
    B: Fn(Vec<f64>, Mode) -> Solver<'a, S> + Sync,
    C: Fn(Vec<f64>) -> Solver<'a, S> + Sync,
{
    // an answer the prior rules out adds nothing to a fit or a score
    let answers: Vec<usize> = (0..weights.len()).filter(|&a| weights[a] > 0.0).collect();
    let chunks = options.chunks;
    let loss_penalty = build_scored(vec![0.0; form.codes.len()]).loss_penalty();
    let score = |params: &Vec<f64>| {
        score_policy(&answers, weights, loss_penalty, options.score_chunks, || {
            build_scored(params.clone())
        })
    };

    let mut params: Option<Vec<f64>> = None;
    let mut history: Vec<Round> = Vec::new();
    let mut converged = false;
    let mut best: Option<usize> = None;
    let mut stale_rounds = 0usize;

    for iteration in 0..=options.max_iters {
        let (policy, mode, label) = match &params {
            None => (
                vec![0.0; form.codes.len()],
                Mode::Entropy,
                "entropy seed".to_string(),
            ),
            Some(current) => (current.clone(), Mode::Expected, format!("iter {iteration}")),
        };

        let started = Instant::now();
        let rollouts =
            collect_rollouts_across_cores(&answers, weights, chunks, || build(policy.clone(), mode));
        let rollout_mean = pairwise_of(rollouts.lengths.len(), |i| {
            rollouts.game_weights[i] * rollouts.lengths[i] as f64
        }) / pairwise_of(rollouts.game_weights.len(), |i| rollouts.game_weights[i]);
        let (new_params, terms_used) = fit_from_rollouts(&rollouts, form, n_words as f64);
        // `current` is what produced these rollouts, so this is its value
        let (scored, rmse) = match &params {
            Some(current) => (Some(score(current)), Some(fit_rmse(&rollouts, current, form))),
            None => (None, None),
        };
        let seconds = started.elapsed().as_secs_f64();

        let mut done = false;
        if let (Some(current), Some(this)) = (&params, &scored) {
            let best_objective = best
                .and_then(|b| history[b].score.as_ref())
                .map_or(f64::INFINITY, |s| s.objective);
            if this.objective < best_objective - 1e-12 {
                best = Some(history.len());
                stale_rounds = 0;
            } else {
                stale_rounds += 1;
            }
            let delta = current
                .iter()
                .zip(&new_params)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            if delta < options.tol {
                converged = true;
                done = true;
            }
        }
        history.push(Round {
            label,
            rollout_mean,
            score: scored,
            fit_rmse: rmse,
            policy_params: params.clone(),
            fitted_params: new_params.clone(),
            terms_used,
            seconds,
        });
        if done || stale_rounds >= options.patience {
            break;
        }
        params = Some(new_params);
    }

    let entropy_baseline = history[0].rollout_mean;
    let (params, kept, rmse) = match best {
        Some(b) => {
            let round = &history[b];
            let params = round.policy_params.clone().expect("a scored round has a policy");
            let kept = round.score.clone().expect("the kept round is scored");
            (params, kept, round.fit_rmse.unwrap_or(f64::NAN))
        }
        None => {
            // only the seed round ran: its fit is played once to be scored
            let params = params.unwrap_or_else(|| history[0].fitted_params.clone());
            let rollouts = collect_rollouts_across_cores(&answers, weights, chunks, || {
                build(params.clone(), Mode::Expected)
            });
            let rmse = fit_rmse(&rollouts, &params, form);
            (params.clone(), score(&params), rmse)
        }
    };
    let terms_used = params.iter().filter(|p| **p != 0.0).count();

    let mut final_solver = build(params.clone(), Mode::Expected);
    let all = final_solver.all_candidates();
    let (opening, opening_score) = final_solver.best_guess(&all, None);

    Outcome {
        params,
        terms_used,
        iterations: history.len(),
        converged,
        entropy_baseline,
        loss_penalty,
        kept,
        fit_rmse: rmse,
        opening,
        opening_score,
        history,
    }
}
