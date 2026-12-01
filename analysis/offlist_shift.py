"""Did the off-list rate step up, or is it climbing?

Four models of the regime's off-list share among non-repeats: a constant, a
logistic trend in the puzzle number, one step and two steps.  Each is scored
in sample by BIC and out of sample prequentially, every answer predicted from
the ones before it.  Backs the off-list default in README *The regime the
defaults describe*.
"""

import numpy as np

import common
from priors import DEFAULT_NONCURATED_PROB

# the fewest non-repeats a step model allows on either side of a break
MIN_SEGMENT = 20
# the first answer the prequential score counts, so every model can fit
SCORE_FROM = 3 * MIN_SEGMENT
LN2 = np.log(2)

sol = common.solutions()
words = [r["solution"] for r in sol]
curated = set(common.load("wordles.json"))
start = common.regime_start(sol)
regime_no = common.puzzle_no(sol[start], start)

seen, nos, ys, dates = set(), [], [], []
for j, word in enumerate(words):
    if j >= start and word not in seen:
        nos.append(common.puzzle_no(sol[j], j))
        ys.append(word not in curated)
        dates.append(sol[j]["print_date"])
    seen.add(word)
nos, y = np.array(nos), np.array(ys, dtype=float)
x = (nos - regime_no) / 100.0
n = len(y)


def ll(k, m):
    """The maximized Bernoulli log likelihood of k events in m trials."""
    k, m = np.asarray(k, float), np.asarray(m, float)
    out = np.zeros(np.broadcast(k, m).shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        for part, total in ((k, m), (m - k, m)):
            out += np.where(part > 0, part * np.log(part / total), 0)
    return out


def smoothed(k, m):
    """A rate to predict with: never exactly 0 or 1."""
    return (k + 0.5) / (m + 1.0)


def fit_step(yy):
    """The best single break: (log lik, break index, rate before, rate after)."""
    t, c = len(yy), np.concatenate([[0], np.cumsum(yy)])
    b = np.arange(MIN_SEGMENT, t - MIN_SEGMENT + 1)
    score = ll(c[b], b) + ll(c[t] - c[b], t - b)
    i = int(np.argmax(score))
    k = b[i]
    return score[i], k, c[k] / k, (c[t] - c[k]) / (t - k)


def fit_two_steps(yy):
    """The best pair of breaks: (log lik, (b1, b2), the three segments' counts)."""
    t, c = len(yy), np.concatenate([[0], np.cumsum(yy)])
    b = np.arange(MIN_SEGMENT, t - MIN_SEGMENT + 1)
    b1, b2 = b[:, None], b[None, :]
    score = (ll(c[b1], b1) + ll(c[b2] - c[b1], b2 - b1)
             + ll(c[t] - c[b2], t - b2))
    score = np.where(b2 - b1 >= MIN_SEGMENT, score, -np.inf)
    i, j = np.unravel_index(np.argmax(score), score.shape)
    k1, k2 = int(b[i]), int(b[j])
    segments = [(c[k1], k1), (c[k2] - c[k1], k2 - k1), (c[t] - c[k2], t - k2)]
    return score[i, j], (k1, k2), segments


def fit_trend(xx, yy, ridge=1e-3):
    """A logistic trend by Newton's method: (log lik, coefficients, their SEs)."""
    X = np.column_stack([np.ones_like(xx), xx])
    beta = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ beta))
        H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(2)
        step = np.linalg.solve(H, X.T @ (yy - p) - ridge * beta)
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    p = np.clip(1 / (1 + np.exp(-X @ beta)), 1e-12, 1 - 1e-12)
    return (float(np.sum(yy * np.log(p) + (1 - yy) * np.log(1 - p))), beta,
            np.sqrt(np.diag(np.linalg.inv(H))))


def logistic(v):
    return 1 / (1 + np.exp(-v))


common.header("the off-list share among the regime's non-repeats")
print(f"{n} non-repeats from Wordle #{regime_no} to #{nos[-1]}, "
      f"{int(y.sum())} of them off-list ({100 * y.mean():.1f}%)")
common.record("regime_no", regime_no)
common.record("nonrepeats", n)
common.record("last_no", int(nos[-1]))

# in sample
const_ll = float(ll(y.sum(), n))
trend_ll, beta, beta_se = fit_trend(x, y)
step_ll, k, before, after = fit_step(y)
two_ll, (k1, k2), segments = fit_two_steps(y)
models = {"constant": (const_ll, 1), "trend": (trend_ll, 2),
          "step": (float(step_ll), 3), "two_steps": (float(two_ll), 5)}

after_n, after_k = n - k, int(y[k:].sum())
after_se = np.sqrt(after * (1 - after) / after_n)
common.header("the fits")
print(f"  one step at #{nos[k]}: {100 * before:.1f}% of {k} before, "
      f"{100 * after:.1f}% +- {100 * after_se:.1f} of {after_n} from then on")
common.record("step.break_no", int(nos[k]))
common.record("step.break_date", dates[k])
common.record("step.into_regime", int(nos[k] - regime_no))
common.record("step.before", 100 * before)
common.record("step.before_n", int(k))
common.record("step.after", 100 * after)
common.record("step.after_se", 100 * after_se)
common.record("step.after_n", int(after_n))
common.record("step.after_events", after_k)

rates = [s / m for s, m in segments]
print(f"  two steps at #{nos[k1]} and #{nos[k2]}: "
      + ", ".join(f"{100 * r:.1f}% of {m}" for r, (_, m) in zip(rates, segments)))
common.record("two_steps.breaks", [int(nos[k1]), int(nos[k2])])
common.record("two_steps.rates", [100 * r for r in rates])

now = logistic(beta[0] + beta[1] * x[-1])
print(f"  trend: {beta[1]:+.2f} +- {beta_se[1]:.2f} log-odds per 100 puzzles, "
      f"{100 * now:.1f}% at #{nos[-1]}")
common.record("trend.intercept", float(beta[0]))
common.record("trend.slope", float(beta[1]))
common.record("trend.slope_se", float(beta_se[1]))
common.record("trend.now", 100 * now)

# the trend's slope against the slope inside each side of the step
common.header("a trend inside each side of the step")
inside = []
for name, part in (("before", slice(0, k)), ("after", slice(k, n))):
    _, b, se = fit_trend(x[part] - x[part][0], y[part])
    inside.append((b[1], se[1]))
    print(f"  {name:6s} {b[1]:+.2f} +- {se[1]:.2f} log-odds per 100 puzzles")
    common.record(f"{name}_trend.slope", float(b[1]))
    common.record(f"{name}_trend.slope_se", float(se[1]))
weights = np.array([1 / se ** 2 for _, se in inside])
pooled = float(np.dot(weights, [b for b, _ in inside]) / weights.sum())
pooled_se = float(np.sqrt(1 / weights.sum()))
z = (beta[1] - pooled) / pooled_se
print(f"  pooled {pooled:+.2f} +- {pooled_se:.2f}, against the trend's "
      f"{beta[1]:+.2f}: {z:.1f} standard errors")
common.record("inside_trend.slope", pooled)
common.record("inside_trend.slope_se", pooled_se)
common.record("inside_trend.z", float(z))

# the trend's largest miss in the running count, against the count's noise
p_trend = logistic(beta[0] + beta[1] * x)
gap = np.cumsum(p_trend) - np.cumsum(y)
worst = int(np.argmax(np.abs(gap)))
noise = float(np.sqrt(np.sum(p_trend[:worst + 1] * (1 - p_trend[:worst + 1]))))
print(f"  the trend's count misses by {gap[worst]:+.1f} at #{nos[worst]}, "
      f"where chance moves it by {noise:.1f}")
common.record("trend.worst_miss", float(gap[worst]))
common.record("trend.worst_miss_no", int(nos[worst]))
common.record("trend.worst_noise", noise)

# out of sample: every answer predicted from the ones before it
loss = {name: 0.0 for name in models}
for t in range(SCORE_FROM, n):
    head, hx = y[:t], x[:t]
    p = {"constant": smoothed(head.sum(), t)}
    _, b, _ = fit_trend(hx, head)
    p["trend"] = logistic(b[0] + b[1] * x[t])
    _, kk, _, _ = fit_step(head)
    p["step"] = smoothed(head[kk:].sum(), t - kk)
    _, (_, kk2), _ = fit_two_steps(head)
    p["two_steps"] = smoothed(head[kk2:].sum(), t - kk2)
    for name, q in p.items():
        loss[name] -= np.log(q if y[t] else 1 - q) / LN2
scored = n - SCORE_FROM
common.record("scored", scored)
common.record("scored_from_no", int(nos[SCORE_FROM]))

common.header("the four models")
print(f"  BIC over all {n}; prequential bits over the last {scored}, from "
      f"#{nos[SCORE_FROM]}, saved against the constant")
print(f"  {'model':10s} {'params':>6s} {'BIC':>8s} {'bits saved':>11s}")
table = []
for name, (lik, params) in models.items():
    bic = -2 * lik + params * np.log(n)
    saved = loss["constant"] - loss[name]
    print(f"  {name:10s} {params:6d} {bic:8.1f} {saved:+11.1f}")
    common.record(f"{name}.bic", float(bic))
    common.record(f"{name}.saved", float(saved))
    table.append((name.replace("_", " "), params, f"{bic:.1f}", f"{saved:+.1f}"))
common.record("table", common.md_table(
    ["model", "parameters", "BIC", "bits saved out of sample"], table))
best_bic = min(models, key=lambda m: -2 * models[m][0] + models[m][1] * np.log(n))
best_out = max(loss, key=lambda m: -loss[m])
common.record("best_bic", best_bic.replace("_", " "))
common.record("best_out", best_out.replace("_", " "))
print(f"\n  best by BIC: {best_bic}; best out of sample: {best_out}")
print(f"  the shipped default: {DEFAULT_NONCURATED_PROB}")
