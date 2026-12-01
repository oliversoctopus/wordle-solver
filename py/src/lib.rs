//! `wordle_core` for Python: the solver, the trainer and the prior, called in
//! process. The scripts and front ends at the repository root drive the solver
//! through this module; `solver.py` wraps `Solver` for them.
//!
//! The feedback table and the word list load once, on first use, from the root
//! `init` names.

use std::mem::ManuallyDrop;
use std::sync::OnceLock;

use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use wc::estimator::{self, f_eval, get_form, term_value, Form};
use wc::exact::{BudgetExceeded, BRANCH_TIE_TOL, DEFAULT_MAX_BRANCH, MAX_TURNS, SPLIT_TIE_TOL};
use wc::game::{self, exact_stats, OPENING_SHORTLIST};
use wc::priors::{CurationShape, PriorConfig, RepeatShape, ShapeTables};
use wc::solver::{Mode, Solver, DEFAULT_EXACT_MAX, DEFAULT_LOOKAHEAD_BRANCH, DEFAULT_LOSS_PENALTY};
use wc::source::{Table, Transposed};
use wc::train::{self, Options};
use wc::{WordList, WordleData};

create_exception!(wordle_core, SearchBudgetExceeded, PyRuntimeError);

static ROOT: OnceLock<String> = OnceLock::new();
static WORDS: OnceLock<WordList> = OnceLock::new();
static TABLE: OnceLock<Table> = OnceLock::new();
static TRANSPOSED: OnceLock<Transposed> = OnceLock::new();
static SHAPES: OnceLock<ShapeTables> = OnceLock::new();

fn root() -> PyResult<&'static str> {
    ROOT.get()
        .map(String::as_str)
        .ok_or_else(|| PyRuntimeError::new_err("wordle_core.init(root) has not been called"))
}

fn words() -> PyResult<&'static WordList> {
    if let Some(words) = WORDS.get() {
        return Ok(words);
    }
    let path = format!("{}/data/derived/ind2word.json", root()?);
    let list =
        WordList::load(&path).map_err(|e| PyRuntimeError::new_err(format!("{path}: {e}")))?;
    Ok(WORDS.get_or_init(|| list))
}

fn table() -> PyResult<&'static Table> {
    if let Some(table) = TABLE.get() {
        return Ok(table);
    }
    let path = format!("{}/data/derived/feedback_table.npy", root()?);
    let n = words()?.len();
    let loaded = Table::load(&path, n).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(TABLE.get_or_init(|| loaded))
}

fn transposed() -> PyResult<&'static Transposed> {
    let table = table()?;
    Ok(TRANSPOSED.get_or_init(|| Transposed::build(table)))
}

fn shapes() -> PyResult<&'static ShapeTables> {
    if let Some(shapes) = SHAPES.get() {
        return Ok(shapes);
    }
    let loaded = ShapeTables::load(root()?).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(SHAPES.get_or_init(|| loaded))
}

fn form_named(name: Option<&str>) -> PyResult<Form> {
    let name = name.unwrap_or(estimator::DEFAULT_FORM);
    get_form(name).ok_or_else(|| PyValueError::new_err(format!("unknown form {name:?}")))
}

fn mode_named(name: &str) -> PyResult<Mode> {
    match name {
        "entropy" => Ok(Mode::Entropy),
        "expected" => Ok(Mode::Expected),
        other => Err(PyValueError::new_err(format!(
            "mode must be 'entropy' or 'expected', got {other:?}"
        ))),
    }
}

fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::Entropy => "entropy",
        Mode::Expected => "expected",
    }
}

fn budget(error: BudgetExceeded) -> PyErr {
    SearchBudgetExceeded::new_err(error.to_string())
}

/// Names where the root is, so the table and lists can load from it.
#[pyfunction]
fn init(path: String) -> PyResult<()> {
    match ROOT.get() {
        Some(existing) if *existing != path => Err(PyRuntimeError::new_err(format!(
            "wordle_core is already rooted at {existing}"
        ))),
        _ => {
            let _ = ROOT.set(path);
            Ok(())
        }
    }
}

/// Feedback for one guess as a base-3 number, N=0, Y=1, G=2.
#[pyfunction]
fn score_guess(guess: &str, answer: &str) -> PyResult<u8> {
    if guess.len() != 5 || answer.len() != 5 {
        return Err(PyValueError::new_err("both words must be five letters"));
    }
    Ok(wc::score_guess(guess.as_bytes(), answer.as_bytes()))
}

/// Every form of `f` as a dict: name, codes, knots, base, description, terms.
#[pyfunction]
fn forms(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    estimator::forms()
        .into_iter()
        .map(|form| {
            let out = PyDict::new(py);
            out.set_item("name", form.name)?;
            out.set_item("codes", form.codes.clone())?;
            out.set_item("knots", form.knots.clone())?;
            out.set_item("base", form.base)?;
            out.set_item("description", form.description)?;
            out.set_item("terms", form.term_labels())?;
            Ok(out)
        })
        .collect()
}

/// `f(n)` at each effective size, floored at 1.
#[pyfunction]
fn f_value(ns: Vec<f64>, params: Vec<f64>, form: &str) -> PyResult<Vec<f64>> {
    let form = form_named(Some(form))?;
    check_params(&params, &form)?;
    Ok(ns.iter().map(|&n| f_eval(n, &params, &form)).collect())
}

/// The basis of `form` at each effective size, one row per size.
#[pyfunction]
fn design_matrix(ns: Vec<f64>, form: &str) -> PyResult<Vec<Vec<f64>>> {
    let form = form_named(Some(form))?;
    Ok(ns
        .iter()
        .map(|&n| {
            let x = n.log2();
            form.codes
                .iter()
                .zip(&form.knots)
                .map(|(&code, &knot)| term_value(code, knot, x))
                .collect()
        })
        .collect())
}

/// `(params, terms kept)`: `f` fitted to the samples, monotone up to `n_max`,
/// each sample weighted by `weights` (all one when omitted).
#[pyfunction]
#[pyo3(signature = (n_eff, targets, form, n_max, weights=None))]
fn fit(
    n_eff: Vec<f64>,
    targets: Vec<f64>,
    form: &str,
    n_max: f64,
    weights: Option<Vec<f64>>,
) -> PyResult<(Vec<f64>, usize)> {
    let form = form_named(Some(form))?;
    let weights = weights.unwrap_or_else(|| vec![1.0; n_eff.len()]);
    if n_eff.len() != targets.len()
        || weights.len() != n_eff.len()
        || n_eff.len() < form.codes.len() + 1
    {
        return Err(PyValueError::new_err(
            "not enough samples to fit the estimator",
        ));
    }
    Ok(wc::fit::fit(&n_eff, &targets, &weights, &form, n_max))
}

/// `mean + (loss_penalty - 1) * loss`: a mean that counts a loss as one guess
/// over the limit, rescored at the penalty the search plays to.
#[pyfunction]
fn objective(mean: f64, loss: f64, loss_penalty: f64) -> f64 {
    game::objective(mean, loss, loss_penalty)
}

/// `2 ** (entropy of the normalized weights)`.
#[pyfunction]
fn effective_size(weights: Vec<f64>) -> f64 {
    estimator::effective_size(&weights)
}

/// `rng.choice(len(weights), n, p=weights)` under numpy's default generator.
#[pyfunction]
fn sample_answers(weights: Vec<f64>, n: usize, seed: u64) -> Vec<usize> {
    wc::rng::sample_answers(&weights, n, seed)
}

/// `(mean, loss probability)` of game lengths under the weights.
#[pyfunction]
#[pyo3(signature = (lengths, weights, max_guesses=6))]
fn weighted_stats(lengths: Vec<f64>, weights: Vec<f64>, max_guesses: usize) -> (f64, f64) {
    exact_stats(&lengths, &weights, max_guesses)
}

fn check_params(params: &[f64], form: &Form) -> PyResult<()> {
    if params.len() != form.codes.len() {
        return Err(PyValueError::new_err(format!(
            "{} parameters for the {} form, which has {}",
            params.len(),
            form.name,
            form.codes.len()
        )));
    }
    Ok(())
}

fn prior_config(config: &Bound<'_, PyAny>) -> PyResult<PriorConfig> {
    let repeat_shape: String = config.getattr("repeat_shape")?.extract()?;
    let curation_shape: String = config.getattr("curation_shape")?.extract()?;
    Ok(PriorConfig {
        repeat: config.getattr("repeat")?.extract()?,
        curation: config.getattr("curation")?.extract()?,
        repeat_prob: config.getattr("repeat_prob")?.extract()?,
        noncurated_prob: config.getattr("noncurated_prob")?.extract()?,
        repeat_shape: match repeat_shape.as_str() {
            "uniform" => RepeatShape::Uniform,
            "binned" => RepeatShape::Binned,
            other => return Err(PyValueError::new_err(format!("no repeat shape {other:?}"))),
        },
        curation_shape: match curation_shape.as_str() {
            "uniform" => CurationShape::Uniform,
            "frequency" => CurationShape::Frequency,
            "wordlebot" => CurationShape::Wordlebot,
            other => {
                return Err(PyValueError::new_err(format!(
                    "no curation shape {other:?}"
                )))
            }
        },
    })
}

fn record(
    curated: Vec<String>,
    past_solutions: Vec<String>,
    puzzle_numbers: Vec<i64>,
) -> PyResult<WordleData> {
    Ok(WordleData {
        words: words()?.clone(),
        curated,
        past_solutions,
        puzzle_numbers,
        record_through: String::new(),
    })
}

/// The prior over answers, as a probability vector over the word list.
/// `config` is a `priors.PriorConfig`; the record is the answers used so far;
/// `temper` raises the (repeat, curation) shapes to a power.
#[pyfunction]
#[pyo3(signature = (config, curated, past_solutions, temper=(1.0, 1.0)))]
fn build_weights(
    config: &Bound<'_, PyAny>,
    curated: Vec<String>,
    past_solutions: Vec<String>,
    temper: (f64, f64),
) -> PyResult<Vec<f64>> {
    let config = prior_config(config)?;
    let data = record(curated, past_solutions, Vec::new())?;
    wc::priors::build_weights_tempered(&data, &config, shapes()?, temper)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// The rates the default probabilities are set from, as `priors.regime_stats`
/// reports them.
#[pyfunction]
fn regime_stats<'py>(
    py: Python<'py>,
    curated: Vec<String>,
    past_solutions: Vec<String>,
    puzzle_numbers: Vec<i64>,
) -> PyResult<Bound<'py, PyDict>> {
    let data = record(curated, past_solutions, puzzle_numbers)?;
    let stats = wc::priors::regime_stats(&data);
    let pair = |repeat: f64, noncurated: f64| -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("repeat", repeat)?;
        out.set_item("noncurated", noncurated)?;
        Ok(out)
    };
    let out = PyDict::new(py);
    out.set_item("start_puzzle", stats.start_puzzle)?;
    out.set_item("puzzles", stats.puzzles)?;
    out.set_item(
        "regime",
        pair(stats.regime_repeat, stats.regime_noncurated)?,
    )?;
    out.set_item(
        "recent",
        pair(stats.recent_repeat, stats.recent_noncurated)?,
    )?;
    out.set_item("recent_puzzles", stats.recent_puzzles)?;
    out.set_item(
        "all_time",
        pair(stats.all_time_repeat, stats.all_time_noncurated)?,
    )?;
    out.set_item("words", stats.words)?;
    out.set_item("curated", stats.curated)?;
    out.set_item("used", stats.used)?;
    Ok(out)
}

/// Everything a solver is built from besides its weights, so one can be built
/// again per core.
#[derive(Clone)]
struct Settings {
    mode: Mode,
    params: Vec<f64>,
    form: Form,
    hard: bool,
    use_exact: bool,
    exact_max: usize,
    loss_penalty: f64,
    max_branch: Option<usize>,
    root_branch: Option<usize>,
    lookahead: usize,
    lookahead_branch: usize,
    lookahead_exact_max: usize,
    fused: bool,
    win_bonus: f64,
    answers: Option<Vec<usize>>,
    openings: Vec<(usize, f64)>,
}

impl Settings {
    fn build(&self, weights: &'static [f64]) -> PyResult<Solver<'static, Table>> {
        let fused = if self.fused {
            Some(transposed()?)
        } else {
            None
        };
        Ok(self.build_from(table()?, fused, weights))
    }

    fn build_from(
        &self,
        table: &'static Table,
        fused: Option<&'static Transposed>,
        weights: &'static [f64],
    ) -> Solver<'static, Table> {
        let mut solver = Solver::new(
            table,
            weights,
            self.params.clone(),
            self.form.clone(),
            self.mode,
        )
        .with_hard(self.hard)
        .with_use_exact(self.use_exact)
        .with_exact_max(self.exact_max)
        .with_loss_penalty(self.loss_penalty)
        .with_branch(self.max_branch, self.root_branch)
        .with_lookahead(self.lookahead)
        .with_win_bonus(self.win_bonus)
        .with_openings(self.openings.clone())
        .with_answers(self.answers.clone())
        .with_fused(fused);
        solver.lookahead_branch = self.lookahead_branch;
        solver.lookahead_exact_max = self.lookahead_exact_max;
        solver
    }
}

/// Weights a solver borrows for as long as it lives. Freed in `Drop`, after
/// the solver that borrows them.
struct Leaked(*mut [f64]);

// the pointer is written once and only read, from whichever thread holds the GIL
unsafe impl Send for Leaked {}
unsafe impl Sync for Leaked {}

impl Leaked {
    fn new(weights: Vec<f64>) -> Leaked {
        Leaked(Box::into_raw(weights.into_boxed_slice()))
    }

    fn get(&self) -> &'static [f64] {
        // SAFETY: freed only in `PySolver::drop`, after every borrower is gone
        unsafe { &*self.0 }
    }
}

/// `wordle_core::solver::Solver` over the feedback table.
#[pyclass(name = "Solver", module = "wordle_core")]
struct PySolver {
    solver: ManuallyDrop<Solver<'static, Table>>,
    weights: Leaked,
    settings: Settings,
}

impl Drop for PySolver {
    fn drop(&mut self) {
        // SAFETY: the solver borrows the weights, so it goes first
        unsafe {
            ManuallyDrop::drop(&mut self.solver);
            drop(Box::from_raw(self.weights.0));
        }
    }
}

impl PySolver {
    fn rebuild(&mut self) -> PyResult<()> {
        let fresh = self.settings.build(self.weights.get())?;
        let old = std::mem::replace(&mut *self.solver, fresh);
        drop(old);
        Ok(())
    }
}

#[pymethods]
impl PySolver {
    #[new]
    #[pyo3(signature = (
        weights, mode="expected", params=None, form=None, hard=false, use_exact=true,
        exact_max=DEFAULT_EXACT_MAX, loss_penalty=DEFAULT_LOSS_PENALTY,
        exact_max_branch=Some(DEFAULT_MAX_BRANCH), exact_root_branch=None, lookahead=0,
        lookahead_branch=DEFAULT_LOOKAHEAD_BRANCH, lookahead_exact_max=None, fused=None,
        win_bonus=0.0, answers=None, openings=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        weights: Vec<f64>,
        mode: &str,
        params: Option<Vec<f64>>,
        form: Option<&str>,
        hard: bool,
        use_exact: bool,
        exact_max: usize,
        loss_penalty: f64,
        exact_max_branch: Option<usize>,
        exact_root_branch: Option<usize>,
        lookahead: usize,
        lookahead_branch: usize,
        lookahead_exact_max: Option<usize>,
        fused: Option<bool>,
        win_bonus: f64,
        answers: Option<Vec<usize>>,
        openings: Option<Vec<(usize, f64)>>,
    ) -> PyResult<PySolver> {
        let mode = mode_named(mode)?;
        if win_bonus != 0.0 && mode != Mode::Entropy {
            return Err(PyValueError::new_err(
                "win_bonus is priced in bits, so it only means something against information gain",
            ));
        }
        let form = form_named(form)?;
        let params = params.unwrap_or_else(|| vec![0.0; form.codes.len()]);
        check_params(&params, &form)?;
        let n = words()?.len();
        if weights.len() != n {
            return Err(PyValueError::new_err(format!(
                "{} weights for {n} words",
                weights.len()
            )));
        }
        let answers = answers.map(|mut list| {
            list.sort_unstable();
            list.dedup();
            list
        });
        let settings = Settings {
            mode,
            params,
            form,
            hard,
            use_exact,
            exact_max,
            loss_penalty,
            max_branch: exact_max_branch,
            root_branch: exact_root_branch.or(Some(wc::exact::root_branch_default())),
            lookahead,
            lookahead_branch,
            lookahead_exact_max: lookahead_exact_max.unwrap_or(exact_max),
            fused: fused.unwrap_or_else(wc::fused::enabled_by_default),
            win_bonus,
            answers,
            openings: openings.unwrap_or_default(),
        };
        let weights = Leaked::new(weights);
        let solver = settings.build(weights.get())?;
        Ok(PySolver {
            solver: ManuallyDrop::new(solver),
            weights,
            settings,
        })
    }

    #[getter]
    fn mode(&self) -> &'static str {
        mode_name(self.settings.mode)
    }

    #[getter]
    fn weights(&self) -> Vec<f64> {
        self.weights.get().to_vec()
    }

    #[getter]
    fn params(&self) -> Vec<f64> {
        self.solver.params().to_vec()
    }

    #[getter]
    fn form(&self) -> &'static str {
        self.solver.form().name
    }

    #[getter]
    fn hard(&self) -> bool {
        self.settings.hard
    }

    #[getter]
    fn use_exact(&self) -> bool {
        self.settings.use_exact
    }

    #[getter]
    fn exact_max(&self) -> usize {
        self.settings.exact_max
    }

    #[getter]
    fn loss_penalty(&self) -> f64 {
        self.settings.loss_penalty
    }

    #[getter]
    fn max_branch(&self) -> Option<usize> {
        self.solver.exact_ref().max_branch
    }

    #[getter]
    fn root_branch(&self) -> Option<usize> {
        self.solver.exact_ref().root_branch
    }

    #[getter]
    fn lookahead(&self) -> usize {
        self.settings.lookahead
    }

    #[getter]
    fn fused(&self) -> bool {
        self.settings.fused
    }

    #[getter]
    fn win_bonus(&self) -> f64 {
        self.settings.win_bonus
    }

    #[getter]
    fn openings(&self) -> Vec<(usize, f64)> {
        self.solver.openings().to_vec()
    }

    #[getter]
    fn answers(&self) -> Option<Vec<usize>> {
        self.settings.answers.clone()
    }

    #[getter]
    fn exact_hits(&self) -> usize {
        self.solver.exact_hits
    }

    #[getter]
    fn exact_bailouts(&self) -> usize {
        self.solver.exact_bailouts
    }

    /// Nodes the exact search visited in its last search.
    #[getter]
    fn exact_nodes(&self) -> usize {
        self.solver.exact_ref().nodes
    }

    /// The node budget a single exact search may spend before giving up.
    #[getter]
    fn exact_max_nodes(&self) -> usize {
        self.solver.exact_ref().max_nodes
    }

    #[setter]
    fn set_exact_max_nodes(&mut self, nodes: usize) {
        self.solver.exact_mut().max_nodes = nodes;
    }

    /// The candidates a game opens on: the answer list, or every word.
    fn all_candidates(&self) -> Vec<usize> {
        self.solver.all_candidates()
    }

    #[pyo3(signature = (params, form=None))]
    fn set_params(&mut self, params: Vec<f64>, form: Option<&str>) -> PyResult<()> {
        let form = match form {
            Some(name) => form_named(Some(name))?,
            None => self.solver.form().clone(),
        };
        check_params(&params, &form)?;
        self.settings.params = params.clone();
        self.settings.form = form.clone();
        self.solver.set_params(params, Some(form));
        Ok(())
    }

    /// Drops the cached guesses; the exact search keeps its own.
    fn reset_memo(&mut self) {
        self.solver.reset_memo();
    }

    /// A fresh solver at the same settings: every memo empty.
    fn clear(&mut self) -> PyResult<()> {
        self.rebuild()
    }

    fn effective_size(&self, candidates: Vec<usize>) -> f64 {
        self.solver.effective_size(&candidates)
    }

    fn win_probability(&self, candidates: Vec<usize>, guess: usize) -> f64 {
        self.solver.win_probability(&candidates, guess)
    }

    fn filter(&self, guess: usize, pattern: u8, candidates: Vec<usize>) -> Vec<usize> {
        self.solver.filter(guess, pattern, &candidates)
    }

    fn feedback(&self, guess: usize, answer: usize) -> u8 {
        self.solver.feedback(guess, answer)
    }

    #[pyo3(signature = (candidates, pool=None))]
    fn score_all(&self, candidates: Vec<usize>, pool: Option<Vec<usize>>) -> Vec<f64> {
        self.solver.score_all(&candidates, pool.as_deref())
    }

    fn score_one(&self, guess: usize, candidates: Vec<usize>) -> f64 {
        self.solver.score_one(guess, &candidates)
    }

    #[pyo3(signature = (candidates, guesses_left=None))]
    fn at_opening(&self, candidates: Vec<usize>, guesses_left: Option<usize>) -> bool {
        self.solver.at_opening(&candidates, guesses_left)
    }

    #[pyo3(signature = (candidates, guesses_left=None))]
    fn best_guess(
        &mut self,
        candidates: Vec<usize>,
        guesses_left: Option<usize>,
    ) -> PyResult<(usize, f64)> {
        nonempty(&candidates)?;
        Ok(self.solver.best_guess(&candidates, guesses_left))
    }

    /// `best_guess` with the heuristic scorer choosing from `pool`, uncached.
    #[pyo3(signature = (candidates, guesses_left, pool))]
    fn best_guess_from(
        &mut self,
        candidates: Vec<usize>,
        guesses_left: Option<usize>,
        pool: Vec<usize>,
    ) -> PyResult<(usize, f64)> {
        nonempty(&candidates)?;
        Ok(self
            .solver
            .best_guess_from(&candidates, guesses_left, &pool))
    }

    #[pyo3(signature = (candidates, guesses_left=None))]
    fn solved_exactly(&self, candidates: Vec<usize>, guesses_left: Option<usize>) -> bool {
        self.solver.solved_exactly(&candidates, guesses_left)
    }

    #[pyo3(signature = (candidates, k=5, guesses_left=None))]
    fn top_guesses(
        &mut self,
        candidates: Vec<usize>,
        k: usize,
        guesses_left: Option<usize>,
    ) -> PyResult<Vec<(usize, f64)>> {
        nonempty(&candidates)?;
        Ok(self.solver.top_guesses(&candidates, k, guesses_left))
    }

    /// `(score, exact)` for one guess, as `top_guesses` scores it.
    #[pyo3(signature = (candidates, guess, guesses_left=None))]
    fn score_guess(
        &mut self,
        candidates: Vec<usize>,
        guess: usize,
        guesses_left: Option<usize>,
    ) -> PyResult<(f64, bool)> {
        nonempty(&candidates)?;
        Ok(self.solver.score_guess(&candidates, guess, guesses_left))
    }

    fn split_siblings(&self, guess: usize, candidates: Vec<usize>) -> Vec<usize> {
        self.solver.split_siblings(guess, &candidates)
    }

    /// `(guesses, states)` for one game; `states[i]` is `(effective size,
    /// count)` before guess i. `deadline` None plays with no deadline.
    #[pyo3(signature = (answer, max_guesses=12, deadline=None))]
    fn play(
        &mut self,
        answer: usize,
        max_guesses: usize,
        deadline: Option<usize>,
    ) -> (Vec<usize>, Vec<(f64, usize)>) {
        game::play(&mut self.solver, answer, max_guesses, deadline)
    }

    /// Guesses taken with each word as the answer, a loss counting as one
    /// over the limit, played a few games at a time across cores.
    #[pyo3(signature = (max_guesses=6, answers=None))]
    fn every_answer(
        &self,
        py: Python<'_>,
        max_guesses: usize,
        answers: Option<Vec<usize>>,
    ) -> PyResult<Vec<f64>> {
        let (settings, weights) = (self.settings.clone(), self.weights.get());
        let fused = if settings.fused {
            Some(transposed()?)
        } else {
            None
        };
        let table = table()?;
        Ok(py.allow_threads(|| {
            let build = || settings.build_from(table, fused, weights);
            match answers {
                None => game::every_answer_across_cores(weights.len(), max_guesses, build),
                Some(list) => game::lengths_of(&list, max_guesses, build),
            }
        }))
    }

    /// `[(word, mean), ...]` for each opening in `shortlist` played out behind
    /// this policy over every answer, best first.
    fn rank_openings(&self, py: Python<'_>, shortlist: Vec<usize>) -> PyResult<Vec<(usize, f64)>> {
        if self.settings.mode != Mode::Expected {
            return Err(PyValueError::new_err(
                "openings are ranked in expected mode",
            ));
        }
        let (settings, weights) = (self.settings.clone(), self.weights.get());
        let fused = if settings.fused {
            Some(transposed()?)
        } else {
            None
        };
        let table = table()?;
        Ok(py.allow_threads(|| {
            game::rank_openings(&shortlist, weights, || {
                settings.build_from(table, fused, weights)
            })
        }))
    }

    /// `(guess, value)` from the exact search alone, or `SearchBudgetExceeded`.
    fn exact_solve(&mut self, candidates: Vec<usize>, turns: usize) -> PyResult<(i64, f64)> {
        nonempty(&candidates)?;
        self.solver
            .exact_mut()
            .solve(&candidates, turns)
            .map_err(budget)
    }

    /// The k best splits by exact value, best first.
    fn exact_top(
        &mut self,
        candidates: Vec<usize>,
        turns: usize,
        k: usize,
    ) -> PyResult<Vec<(i64, f64)>> {
        nonempty(&candidates)?;
        self.solver
            .exact_mut()
            .top(&candidates, turns, k)
            .map_err(budget)
    }

    /// The exact value of playing `guess` here and on optimally after.
    fn exact_value_of(
        &mut self,
        candidates: Vec<usize>,
        turns: usize,
        guess: usize,
    ) -> PyResult<f64> {
        nonempty(&candidates)?;
        self.solver
            .exact_mut()
            .value_of(&candidates, turns, guess)
            .map_err(budget)
    }

    fn exact_clear_memo(&mut self) {
        self.solver.exact_mut().clear_memo();
    }
}

fn nonempty(candidates: &[usize]) -> PyResult<()> {
    if candidates.is_empty() {
        return Err(PyValueError::new_err(
            "no candidates left; the feedback given is inconsistent",
        ));
    }
    Ok(())
}

/// Policy iteration for one prior, every round built from `solver`'s settings
/// with the parameters and mode swapped, and scored with the search reaching
/// `score_exact_max`. Returns the outcome as a dict.
#[pyfunction]
#[pyo3(signature = (solver, max_iters, tol, patience, score_exact_max, chunks=None))]
fn policy_iteration<'py>(
    py: Python<'py>,
    solver: &PySolver,
    max_iters: usize,
    tol: f64,
    patience: usize,
    score_exact_max: usize,
    chunks: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = solver.settings.clone();
    let weights = solver.weights.get();
    let fused = if settings.fused {
        Some(transposed()?)
    } else {
        None
    };
    let table = table()?;
    // only the search's reach gives a core somewhere to go between scans
    let in_flight = |reach: usize| {
        if settings.use_exact && reach > 0 {
            game::SWEEP_CHUNKS
        } else {
            1
        }
    };
    let options = Options {
        max_iters,
        tol,
        patience,
        chunks: chunks.unwrap_or(in_flight(settings.exact_max)),
        score_chunks: chunks.unwrap_or(in_flight(score_exact_max)),
    };
    let form = settings.form.clone();
    let n_words = weights.len();
    let outcome = py.allow_threads(|| {
        train::policy_iteration(
            weights,
            &form,
            n_words,
            &options,
            |params, mode| {
                let mut round = settings.clone();
                round.params = params;
                round.mode = mode;
                round.build_from(table, fused, weights)
            },
            |params| {
                let mut scored = settings.clone();
                scored.params = params;
                scored.mode = Mode::Expected;
                scored.exact_max = score_exact_max;
                scored.build_from(table, fused, weights)
            },
        )
    });

    let nan_none = |v: f64| if v.is_nan() { None } else { Some(v) };
    // a score's figures, set on `entry`; the seed round's are None
    let put_score = |entry: &Bound<'py, PyDict>, score: Option<&train::Score>| -> PyResult<()> {
        entry.set_item("mean_guesses", score.map(|s| s.mean))?;
        entry.set_item("loss", score.map(|s| s.loss))?;
        entry.set_item("objective", score.map(|s| s.objective))?;
        Ok(())
    };
    let out = PyDict::new(py);
    out.set_item("params", outcome.params.clone())?;
    out.set_item("terms_used", outcome.terms_used)?;
    out.set_item("iterations", outcome.iterations)?;
    out.set_item("converged", outcome.converged)?;
    out.set_item("entropy_baseline_mean_guesses", outcome.entropy_baseline)?;
    out.set_item("loss_penalty", outcome.loss_penalty)?;
    put_score(&out, Some(&outcome.kept))?;
    let distribution = PyDict::new(py);
    for (length, mass) in &outcome.kept.distribution {
        distribution.set_item(*length, *mass)?;
    }
    out.set_item("distribution", distribution)?;
    out.set_item("fit_rmse", nan_none(outcome.fit_rmse))?;
    out.set_item("opening", outcome.opening)?;
    out.set_item("opening_expected_guesses", outcome.opening_score)?;
    let mut history = Vec::new();
    for round in &outcome.history {
        let entry = PyDict::new(py);
        entry.set_item("label", &round.label)?;
        entry.set_item("rollout_mean_guesses", round.rollout_mean)?;
        put_score(&entry, round.score.as_ref())?;
        entry.set_item("fit_rmse", round.fit_rmse)?;
        entry.set_item("policy_params", round.policy_params.clone())?;
        entry.set_item("fitted_params", round.fitted_params.clone())?;
        entry.set_item("terms_used", round.terms_used)?;
        entry.set_item("seconds", round.seconds)?;
        history.push(entry);
    }
    out.set_item("history", history)?;
    Ok(out)
}

#[pymodule]
fn wordle_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "SearchBudgetExceeded",
        m.py().get_type::<SearchBudgetExceeded>(),
    )?;
    m.add("MAX_TURNS", MAX_TURNS)?;
    m.add("MAX_GUESSES", game::MAX_GUESSES)?;
    m.add("DEFAULT_EXACT_MAX", DEFAULT_EXACT_MAX)?;
    m.add("DEFAULT_LOSS_PENALTY", DEFAULT_LOSS_PENALTY)?;
    m.add("DEFAULT_LOOKAHEAD_BRANCH", DEFAULT_LOOKAHEAD_BRANCH)?;
    m.add("DEFAULT_MAX_BRANCH", DEFAULT_MAX_BRANCH)?;
    m.add("DEFAULT_ROOT_BRANCH", wc::exact::root_branch_default())?;
    m.add("BRANCH_TIE_TOL", BRANCH_TIE_TOL)?;
    m.add("SPLIT_TIE_TOL", SPLIT_TIE_TOL)?;
    m.add("OPENING_SHORTLIST", OPENING_SHORTLIST)?;
    m.add("DEFAULT_FORM", estimator::DEFAULT_FORM)?;
    m.add("FUSED_MIN", wc::fused::FUSED_MIN)?;
    m.add("FUSED_MAX", wc::fused::FUSED_MAX)?;
    m.add("FUSED_DEFAULT", wc::fused::enabled_by_default())?;
    m.add("MIN_COUNT_FOR_FIT", train::MIN_COUNT_FOR_FIT)?;
    m.add("DEFAULT_REPEAT_PROB", wc::priors::DEFAULT_REPEAT_PROB)?;
    m.add(
        "DEFAULT_NONCURATED_PROB",
        wc::priors::DEFAULT_NONCURATED_PROB,
    )?;
    m.add("RECENT_PUZZLES", wc::priors::RECENT_PUZZLES)?;
    m.add("BIN_WIDTH", wc::priors::BIN_WIDTH)?;
    m.add("BIN_ALPHA", wc::priors::BIN_ALPHA)?;
    m.add("FREQ_TEMPERATURE", wc::priors::FREQ_TEMPERATURE)?;
    m.add("OFFLIST_HEDGE", wc::priors::OFFLIST_HEDGE)?;
    m.add_class::<PySolver>()?;
    m.add_function(wrap_pyfunction!(init, m)?)?;
    m.add_function(wrap_pyfunction!(score_guess, m)?)?;
    m.add_function(wrap_pyfunction!(forms, m)?)?;
    m.add_function(wrap_pyfunction!(f_value, m)?)?;
    m.add_function(wrap_pyfunction!(design_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(fit, m)?)?;
    m.add_function(wrap_pyfunction!(effective_size, m)?)?;
    m.add_function(wrap_pyfunction!(sample_answers, m)?)?;
    m.add_function(wrap_pyfunction!(weighted_stats, m)?)?;
    m.add_function(wrap_pyfunction!(objective, m)?)?;
    m.add_function(wrap_pyfunction!(build_weights, m)?)?;
    m.add_function(wrap_pyfunction!(regime_stats, m)?)?;
    m.add_function(wrap_pyfunction!(policy_iteration, m)?)?;
    Ok(())
}
