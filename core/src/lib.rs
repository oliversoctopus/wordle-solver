//! The Wordle solver core, the one implementation in this repository.
//!
//! It compiles three ways: to WASM, where it backs a static page with no server
//! and no feedback table; to `wordle_core`, the Python module every script
//! calls; and into the native binaries that build the site and probe it.
//!
//! `README.md` is the reference for what the solver does and
//! `SOLVER_EXPLAINED.md` derives why it is built this way.

pub mod api;
pub mod data;
pub mod estimator;
pub mod exact;
pub mod feedback;
pub mod fit;
pub mod fused;
pub mod game;
pub mod json;
pub mod kernels;
pub mod memo;
pub mod priors;
pub mod rng;
pub mod profile;
pub mod solver;
pub mod source;
pub mod state;
pub mod sum;
// the fitting loop plays games across cores, which the wasm build has none of
#[cfg(not(target_arch = "wasm32"))]
pub mod train;
pub mod words;

pub use data::WordleData;
pub use feedback::{score_guess, N_PATTERNS, WIN_PATTERN, WORD_LEN};
pub use priors::{build_weights, PriorConfig};
pub use words::WordList;
