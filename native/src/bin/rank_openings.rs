//! Ranks the openings `f` likes best by playing each one out exactly.
//!
//! Takes `f`'s top `--top` openings for one prior and fit, plays every word
//! as the answer behind each at the default settings, and prints them best
//! first. README *The opening is chosen by playing it out*.
//!
//!     rank_openings <repo root> [--prior <slug>] [--form <name>]
//!         [--params a,b,c] [--hard] [--top <k>] [--mask-last <n>] [--json]

use std::env;
use std::process::ExitCode;

use wordle_core::estimator::{get_form, load_fit, load_form_fit};
use wordle_core::game::{rank_openings, MAX_GUESSES, OPENING_SHORTLIST};
use wordle_core::json::{write_f64, write_string};
use wordle_core::priors::{build_weights, config_for_slug, PriorConfig, ShapeTables};
use wordle_core::solver::{Mode, Solver};
use wordle_core::source::Table;
use wordle_core::WordleData;

struct Options {
    root: String,
    prior: Option<String>,
    form: Option<String>,
    params: Option<Vec<f64>>,
    hard: bool,
    top: usize,
    mask_last: usize,
    json: bool,
}

fn parse() -> Result<Options, String> {
    let mut out = Options {
        root: ".".to_string(),
        prior: None,
        form: None,
        params: None,
        hard: false,
        top: OPENING_SHORTLIST,
        mask_last: 0,
        json: false,
    };
    let mut args = env::args().skip(1);
    let mut positional = 0;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--prior" => out.prior = args.next(),
            "--form" => out.form = args.next(),
            "--params" => {
                let text = args.next().ok_or("--params wants a comma-separated list")?;
                let mut values = Vec::new();
                for field in text.split(',').filter(|f| !f.trim().is_empty()) {
                    values.push(field.trim().parse().map_err(|_| format!("{field:?} is not a number"))?);
                }
                out.params = Some(values);
            }
            "--hard" => out.hard = true,
            "--top" => {
                let text = args.next().ok_or("--top wants a count")?;
                out.top = text.parse().map_err(|_| format!("--top got {text:?}"))?;
            }
            "--mask-last" => {
                let text = args.next().ok_or("--mask-last wants a count")?;
                out.mask_last = text.parse().map_err(|_| format!("--mask-last got {text:?}"))?;
            }
            "--json" => out.json = true,
            _ if positional == 0 => {
                out.root = arg;
                positional += 1;
            }
            _ => return Err(format!("unexpected argument {arg}")),
        }
    }
    Ok(out)
}

fn run(options: &Options) -> Result<(), Box<dyn std::error::Error>> {
    let data = WordleData::load(&options.root, options.mask_last)?;
    let config = match &options.prior {
        None => PriorConfig::default(),
        Some(slug) => config_for_slug(slug).ok_or_else(|| format!("no prior with slug {slug:?}"))?,
    };
    let slug = config.slug();
    let tables = ShapeTables::load(&options.root)?;
    let weights = build_weights(&data, &config, &tables)?;
    let (form, params) = match (&options.form, &options.params) {
        (Some(name), Some(values)) => (
            get_form(name).ok_or_else(|| format!("no form named {name:?}"))?,
            values.clone(),
        ),
        (Some(name), None) => (
            get_form(name).ok_or_else(|| format!("no form named {name:?}"))?,
            load_form_fit(&options.root, &slug, name)?,
        ),
        _ => load_fit(&options.root, &slug)?,
    };
    let path = format!("{}/data/derived/feedback_table.npy", options.root);
    let table = Table::load(&path, data.n_words()).unwrap_or_else(|_| Table::build(&data.words));

    let build = || {
        Solver::new(&table, &weights, params.clone(), form.clone(), Mode::Expected)
            .with_hard(options.hard)
    };
    let everything: Vec<usize> = (0..data.n_words()).collect();
    let shortlist: Vec<usize> = build()
        .top_guesses(&everything, options.top, Some(MAX_GUESSES))
        .into_iter()
        .map(|(word, _)| word)
        .collect();
    let ranked = rank_openings(&shortlist, &weights, build);

    if options.json {
        let mut out = String::from("[");
        for (i, (word, mean)) in ranked.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('[');
            write_string(&mut out, data.words.word(*word));
            out.push(',');
            write_f64(&mut out, *mean);
            out.push(']');
        }
        out.push(']');
        println!("{out}");
    } else {
        println!("  {slug} / {}{}", form.name, if options.hard { ", hard" } else { "" });
        for (word, mean) in &ranked {
            let rank = shortlist.iter().position(|w| w == word).unwrap_or(0) + 1;
            println!("  {:<6} {mean:.4}   f's rank {rank}", data.words.word(*word));
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let options = match parse() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::FAILURE;
        }
    };
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
