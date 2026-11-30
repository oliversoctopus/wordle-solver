"""f(n): a fitted estimate of how many guesses are still needed from a state
whose candidate set has effective size n = 2 ** H, with H the entropy of the
candidates' normalized weights.

Every form in ``FORMS`` is f(n) = base + sum_i params[i] * term_i(log2 n),
floored at 1; `core/src/estimator.rs` defines them and evaluates f.  Fits come
from policy iteration (train.py), cached under estimator_cache/: one active per
prior, plus a per-form archive from ``wordle_solver.py compare``.
"""

import json
import os
import time
from dataclasses import dataclass

import numpy as np

from wordle_data import wordle_core, write_json

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "estimator_cache")
FORM_CACHE_DIR = os.path.join(CACHE_DIR, "forms")


@dataclass(frozen=True)
class Form:
    """A basis for f, as `estimator::Form` defines it.  Terms are ordered so
    that dropping from the end removes the most flexible term first."""

    name: str
    codes: tuple
    knots: tuple
    base: float
    description: str
    term_labels: tuple

    @property
    def n_params(self):
        return len(self.codes)


FORMS = {f["name"]: Form(name=f["name"], codes=tuple(f["codes"]),
                         knots=tuple(f["knots"]), base=f["base"],
                         description=f["description"],
                         term_labels=tuple(f["terms"]))
         for f in wordle_core.forms()}

# the form every prior is fitted in (README *Which form is the default*)
DEFAULT_FORM = wordle_core.DEFAULT_FORM

# how many of f's best openings a fit's ranking plays out exactly
OPENING_SHORTLIST = wordle_core.OPENING_SHORTLIST


def get_form(form):
    """Accept a Form, a form name, or None (meaning the default)."""
    if isinstance(form, Form):
        return form
    if form is None:
        return FORMS[DEFAULT_FORM]
    if form not in FORMS:
        raise ValueError(f"unknown form {form!r}; known: {', '.join(sorted(FORMS))}")
    return FORMS[form]


def _sizes(n):
    return [float(v) for v in np.atleast_1d(np.asarray(n, dtype=np.float64))]


def design_matrix(n, form):
    """Basis functions evaluated at effective sizes ``n``, one row per size."""
    form = get_form(form)
    return np.array(wordle_core.design_matrix(_sizes(n), form.name),
                    dtype=np.float64).reshape(-1, form.n_params)


def f_value(n, params, form):
    """f at each effective size in ``n``, as an array."""
    form = get_form(form)
    return np.array(wordle_core.f_value(_sizes(n), [float(p) for p in params],
                                        form.name), dtype=np.float64)


def effective_size(weights):
    """2 ** (entropy of the normalized weights)."""
    return wordle_core.effective_size(
        [float(w) for w in np.asarray(weights, dtype=np.float64)])


def fit(n_eff, targets, form, n_max=None):
    """Least-squares fit of f, trimmed from the end until it is monotone up to
    ``n_max``.  Returns the full-length parameters and how many terms survived.
    """
    form = get_form(form)
    n_eff = _sizes(n_eff)
    if n_max is None:
        n_max = max(n_eff)
    params, kept = wordle_core.fit(n_eff, _sizes(targets), form.name, float(n_max))
    return np.array(params, dtype=np.float64), kept


# --------------------------------------------------------------------- caching

def cache_path(config):
    """The active fit for a prior combination (one file per combination)."""
    return os.path.join(CACHE_DIR, f"params_{config.slug}.json")


def form_cache_path(config, form):
    """The archived fit for one (prior combination, form) pair."""
    return os.path.join(FORM_CACHE_DIR, f"{config.slug}__{get_form(form).name}.json")


def save_params(config, params, form, meta=None, active=True):
    form = get_form(form)
    path = cache_path(config) if active else form_cache_path(config, form)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "slug": config.slug,
        "prior": config.fingerprint(),
        "form": form.name,
        "form_expression": form.description,
        "terms": list(form.term_labels),
        "params": [float(p) for p in params],
        "fitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if meta:
        payload.update(meta)
    return write_json(path, payload)


def load_record(config, form=None):
    """Cached record: the active one if ``form`` is None, else the archived
    fit for that form.  None if there isn't one."""
    path = cache_path(config) if form is None else form_cache_path(config, form)
    if not os.path.exists(path):
        return None
    with open(path, "r") as file:
        return json.load(file)


def _record_params(record, form):
    params = np.array(record["params"], dtype=np.float64)
    if params.shape != (form.n_params,):
        return None
    return params


def _prior_matches(record, config):
    return record.get("prior") == config.fingerprint()


class NotFitted(RuntimeError):
    """There is no fit for this prior, so there is no f to play with."""


def _not_fitted(config, reason, form=None):
    """The refusal, with the command that ends it.

    Inventing an f here would hand back a policy nobody has measured, and it
    would not be saved, so the next run would invent it again.
    """
    parts = ["python wordle_solver.py train --this-config-only", *config.flags()]
    if form is not None:
        parts.append(f"--form {form.name}")
    return NotFitted(f"{reason} for {config.slug}. Fit and cache it with:\n"
                     f"    {' '.join(parts)}")


def active_form_name(config):
    """The form the active cache holds for this prior combination, or None if
    there is no usable fit and ``load_active`` would refuse to play."""
    record = load_record(config)
    name = record.get("form") if record else None
    return name if name in FORMS else None


def load_active(config):
    """``(params, form)`` from the active cache, or ``NotFitted``."""
    record = load_record(config)
    if record is None:
        raise _not_fitted(config, "No cached fit")
    name = record.get("form")
    if name not in FORMS:  # written before forms existed, so the term order is unknown
        raise _not_fitted(config, "The cached fit predates the form registry")
    form = get_form(name)
    params = _record_params(record, form)
    if params is None:
        raise _not_fitted(config, f"The cached fit does not fit the '{name}' form",
                          form)
    if not _prior_matches(record, config):
        raise _not_fitted(config, "The cached fit was made with other prior "
                                  "probabilities", form)
    return params, form


def load_form_params(config, form):
    """Parameters for a specific form: its archive, else the active cache if it
    happens to use that form, else ``NotFitted``."""
    form = get_form(form)
    for record in (load_record(config, form), load_record(config)):
        if record is None or record.get("form") != form.name:
            continue
        params = _record_params(record, form)
        if params is not None and _prior_matches(record, config):
            return params
    raise _not_fitted(config, f"No cached fit in the '{form.name}' form", form)


def describe(params, form):
    form = get_form(form)
    params = np.asarray(params, dtype=np.float64)
    samples = [2, 5, 20, 100, 500, 2000]
    terms = ", ".join(f"{label}: {val:+.4f}"
                      for label, val in zip(form.term_labels, params))
    preview = "  ".join(f"f({n})={v:.3f}"
                        for n, v in zip(samples, f_value(samples, params, form)))
    prefix = "1 + " if form.base else ""
    return f"f(n) = {prefix}[{terms}]   ({form.name})\n    {preview}"


def openings_of(record, hard, data):
    """The opening ranking a fit record carries, ``[(word_index, mean), ...]``
    best first, for free play or hard mode; empty where it has none."""
    listed = (record.get("openings") or {}).get("hard" if hard else "free") or []
    return [(data.word2ind[word], float(mean)) for word, mean in listed
            if word in data.word2ind]
