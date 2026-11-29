# %% [markdown]
# # Q1: Modeling and Analyzing Neural Spike Patterns
# Cells are delimited with `# %%` so this file can be opened as a notebook
# (VS Code / Jupytext) or run top to bottom as a plain script.

# %%
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # remove this line when running interactively in Jupyter
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)
DURATION = 5.0  # seconds (required by the assignment)
SEED = 42

# %% [markdown]
# ## A. Constructing the models
#
# All three models are *renewal-style interval generators*: spike times are the
# cumulative sum of inter-spike intervals (ISIs), which guarantees ordering
# (ISIs > 0  =>  strictly increasing spike times). Spikes past T are discarded.
#
# | Neuron    | Deterministic part                  | Stochastic part                      | Controlling parameters |
# |-----------|-------------------------------------|--------------------------------------|------------------------|
# | Regular   | Fixed period 1/rate                 | Small Gaussian jitter (CV ~ 0.05)    | rate, jitter_cv        |
# | Irregular | Mean rate                           | Exponential ISIs (Poisson process)   | rate                   |
# | Bursting  | Structure (bursts of spikes)        | Burst count, spikes/burst, all gaps  | burst_rate, mean_spikes_per_burst, intra_isi, ... |
#
# Assumptions (explicit):
# * Regular: ISI ~ Normal(1/r, (cv/r)^2), truncated to a small positive floor
#   (refractory period). Nearly, but not exactly, periodic.
# * Irregular: homogeneous Poisson process => ISI ~ Exponential(rate), CV = 1.
# * Bursting: bursts begin after a long (exponential) inter-burst gap; each burst has
#   1 + Poisson(k-1) spikes separated by short (Gamma) intra-burst ISIs.
# * All neurons are stationary, and have an absolute refractory floor of 1 ms.
# * All three are tuned to a similar mean rate (~20 Hz) so rate alone is not a
#   fair discriminator -- this is the point of part B.

REFRACTORY = 0.001  # 1 ms floor on any ISI


def _finalize(isis, duration, t0=0.0):
    """Cumulative-sum ISIs into spike times, enforce validity, clip to [0, duration)."""
    isis = np.maximum(np.asarray(isis, dtype=float), REFRACTORY)
    times = t0 + np.cumsum(isis)
    return times[times < duration]


def simulate_regular(rate=20.0, jitter_cv=0.05, duration=DURATION, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    period = 1.0 / rate
    n = int(duration * rate * 2) + 10  # generous over-draw, then clip
    if jitter_cv == 0:
        isis = np.full(n, period)
    else:
        isis = rng.normal(period, jitter_cv * period, size=n)
    # random phase offset in [0, period) so the first spike is not always at t=period
    return _finalize(isis, duration, t0=rng.uniform(0, period) - period)


def simulate_irregular(rate=20.0, duration=DURATION, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    n = int(duration * rate * 3) + 20
    isis = rng.exponential(1.0 / rate, size=n)
    return _finalize(isis, duration)


def simulate_bursting(burst_rate=3.85, mean_spikes_per_burst=6.0,
                      intra_isi=0.008, intra_shape=8.0,
                      duration=DURATION, rng=None):
    """Bursts start at `burst_rate` per second (exponential gaps between bursts).
    Each burst has 1 + Poisson(k-1) spikes with Gamma-distributed short ISIs of
    mean `intra_isi`. Quiet gaps are measured from the END of the previous burst, so
    expected rate ~ k / (1/burst_rate + (k-1)*intra_isi) ~ 6/(0.26+0.04) = 20 Hz."""
    rng = np.random.default_rng() if rng is None else rng
    spikes = []
    t = rng.exponential(1.0 / burst_rate)  # first burst onset
    while t < duration:
        n_sp = 1 + rng.poisson(mean_spikes_per_burst - 1)
        gaps = rng.gamma(intra_shape, intra_isi / intra_shape, size=n_sp - 1)
        gaps = np.maximum(gaps, REFRACTORY)
        burst = t + np.concatenate([[0.0], np.cumsum(gaps)])
        spikes.append(burst)
        # next burst starts after this one ends + a quiet gap
        t = burst[-1] + rng.exponential(1.0 / burst_rate)
    if not spikes:
        return np.array([])
    s = np.concatenate(spikes)
    return s[s < duration]


def simulate_all(duration=DURATION, seed=SEED):
    rng = np.random.default_rng(seed)
    return {
        "Regular": simulate_regular(duration=duration, rng=rng),
        "Irregular": simulate_irregular(duration=duration, rng=rng),
        "Bursting": simulate_bursting(duration=duration, rng=rng),
    }


spikes = simulate_all()
for k, v in spikes.items():
    print(f"{k:10s}: {len(v)} spikes")

# %% [markdown]
# ## B. Investigating the firing patterns

# %%
COLORS = {"Regular": "tab:blue", "Irregular": "tab:green", "Bursting": "tab:red"}


def isi(times):
    return np.diff(times)


def summarize(times, duration=DURATION):
    d = isi(times)
    out = {
        "n_spikes": len(times),
        "mean_rate_Hz": len(times) / duration,
        "mean_ISI_ms": 1000 * d.mean() if len(d) else np.nan,
        "median_ISI_ms": 1000 * np.median(d) if len(d) else np.nan,
        "std_ISI_ms": 1000 * d.std(ddof=1) if len(d) > 1 else np.nan,
        "CV_ISI": d.std(ddof=1) / d.mean() if len(d) > 1 else np.nan,
        "ISI_skew": stats.skew(d) if len(d) > 2 else np.nan,
    }
    # CV2 (local variability): robust to slow rate drifts. Regular ~0, Poisson ~1.
    if len(d) > 1:
        out["CV2"] = np.mean(2 * np.abs(d[1:] - d[:-1]) / (d[1:] + d[:-1]))
    else:
        out["CV2"] = np.nan
    # Fano factor over 100 ms bins: variance/mean of spike counts
    counts, _ = np.histogram(times, bins=np.arange(0, duration + 1e-9, 0.1))
    out["Fano_100ms"] = counts.var(ddof=1) / counts.mean() if counts.mean() > 0 else np.nan
    # Fraction of ISIs shorter than 15 ms (burst signature; threshold is a choice)
    out["frac_ISI<15ms"] = np.mean(d < 0.015) if len(d) else np.nan
    return out


summary = pd.DataFrame({k: summarize(v) for k, v in spikes.items()}).T
print(summary.round(3).to_string())

# Raster + ISI histograms + rate over time
fig, axes = plt.subplots(3, 1, figsize=(11, 8))
ax = axes[0]
for i, (name, t) in enumerate(spikes.items()):
    ax.vlines(t, i + 0.1, i + 0.9, color=COLORS[name], lw=0.8)
ax.set_yticks([0.5, 1.5, 2.5]); ax.set_yticklabels(list(spikes))
ax.set_xlim(0, DURATION); ax.set_xlabel("Time (s)"); ax.set_title("Raster plot (5 s)")

ax = axes[1]
bins = np.linspace(0, 0.3, 61)
for name, t in spikes.items():
    ax.hist(isi(t), bins=bins, alpha=0.55, color=COLORS[name], label=name)
ax.set_xlabel("ISI (s)"); ax.set_ylabel("Count"); ax.legend(); ax.set_title("ISI distributions")

ax = axes[2]
edges = np.arange(0, DURATION + 0.1, 0.1)
for name, t in spikes.items():
    c, _ = np.histogram(t, bins=edges)
    ax.step(edges[:-1], c / 0.1, where="post", color=COLORS[name], label=name)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Rate (Hz), 100 ms bins"); ax.legend()
ax.set_title("Spike count over time")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/q1_overview.png", dpi=150); plt.close(fig)

# Log-scale ISI plot makes the bimodal bursting ISI distribution clearer
fig, ax = plt.subplots(figsize=(8, 4))
logbins = np.logspace(-3, 0, 50)
for name, t in spikes.items():
    ax.hist(isi(t), bins=logbins, alpha=0.55, color=COLORS[name], label=name)
ax.set_xscale("log"); ax.set_xlabel("ISI (s, log)"); ax.set_ylabel("Count")
ax.legend(); ax.set_title("ISI distributions (log axis): bursting is bimodal")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/q1_isi_log.png", dpi=150); plt.close(fig)

# %% [markdown]
# **Why these summaries?** Mean rate is nearly identical by design, so it cannot
# separate the neurons. The CV of the ISI (std/mean) captures overall variability;
# CV2 captures local variability; the Fano factor captures count variability across
# time; the fraction of very short ISIs and ISI skew capture burstiness. The raster
# shows temporal structure (clusters vs. even spacing), the ISI histogram shows the
# shape of the interval distribution (narrow peak vs. exponential vs. bimodal).

# %% [markdown]
# ## C. Testing assumptions

# %%
results = {}

# --- Check 1 (temporal): all ISIs positive, times sorted and within [0, T)
for name, t in spikes.items():
    assert np.all(np.diff(t) > 0), f"{name}: spike times not strictly increasing"
    assert t.min() >= 0 and t.max() < DURATION, f"{name}: spike outside recording"
results["temporal_validity"] = "pass"

# --- Check 2 (temporal): regular neuron really has near-constant ISIs
cv_reg = summarize(spikes["Regular"])["CV_ISI"]
assert cv_reg < 0.15, cv_reg
# With zero jitter, ISIs must be exactly constant
exact = simulate_regular(jitter_cv=0, rng=np.random.default_rng(0))
assert np.allclose(np.diff(exact), 1 / 20.0)
results["regular_constant_ISI"] = f"pass (CV={cv_reg:.3f}; exact when jitter=0)"

# --- Check 3 (statistical): irregular neuron ISIs are exponential with CV ~ 1.
# The 1 ms refractory floor clamps ~2% of ISIs, which slightly distorts a pure exponential.
# By memorylessness, (ISI - floor) among ISIs above the floor is exactly Exponential, so we
# KS-test that, plus check CV ~ 1 on the full ISI set.
long_irr = simulate_irregular(duration=500, rng=np.random.default_rng(1))
d = np.diff(long_irr)
d_above = d[d > REFRACTORY + 1e-9] - REFRACTORY
ks = stats.kstest(d_above, "expon", args=(0, d_above.mean()))
cv_irr = d.std(ddof=1) / d.mean()
assert abs(cv_irr - 1) < 0.1 and ks.pvalue > 0.01, (cv_irr, ks)
results["irregular_exponential"] = f"pass (CV={cv_irr:.3f}, KS p={ks.pvalue:.2f})"

# --- Check 4 (statistical): more jitter => larger CV, monotonically
jit_levels = [0.0, 0.05, 0.1, 0.2, 0.4]
cvs = []
for j in jit_levels:
    t = simulate_regular(jitter_cv=j, duration=200, rng=np.random.default_rng(2))
    dd = np.diff(t)
    cvs.append(dd.std(ddof=1) / dd.mean())
assert all(np.diff(cvs) > 0), cvs
results["jitter_vs_CV"] = "pass (" + ", ".join(f"{j}:{c:.2f}" for j, c in zip(jit_levels, cvs)) + ")"

# --- Check 5 (statistical): bursting has bimodal ISIs; intra << inter
long_b = simulate_bursting(duration=300, rng=np.random.default_rng(3))
db = np.diff(long_b)
short, long_ = db[db < 0.05], db[db >= 0.05]
assert len(short) > 0 and len(long_) > 0 and np.median(long_) > 5 * np.median(short)
# expected rate approx burst_rate*k adjusted for the quiet-gap rule -> sanity check only
results["bursting_bimodal"] = (f"pass (median short ISI={1000*np.median(short):.1f} ms, "
                               f"median long ISI={1000*np.median(long_):.0f} ms)")

# --- Check 6 (reproducibility): same seed => identical spike trains; different seed => differ
a, b = simulate_all(seed=7), simulate_all(seed=7)
c = simulate_all(seed=8)
assert all(np.array_equal(a[k], b[k]) for k in a)
assert not np.array_equal(a["Irregular"], c["Irregular"])
results["seed_reproducibility"] = "pass"

# --- Check 7 (edge cases): tiny / zero duration, rate extremes
assert len(simulate_regular(duration=0.001, rng=np.random.default_rng(0))) <= 1
assert len(simulate_irregular(duration=0.0, rng=np.random.default_rng(0))) == 0
assert len(simulate_bursting(duration=0.0, rng=np.random.default_rng(0))) == 0
# Very high rate: refractory floor must still keep ISIs >= 1 ms
hi = simulate_irregular(rate=2000, duration=2, rng=np.random.default_rng(0))
assert np.diff(hi).min() >= REFRACTORY - 1e-12
# Very low rate: may produce zero spikes without crashing
_ = simulate_irregular(rate=0.1, duration=1, rng=np.random.default_rng(0))
results["edge_cases"] = "pass (zero/short duration, 2 kHz rate, 0.1 Hz rate)"

# --- Check 8: changing duration scales spike count proportionally
counts = {T: len(simulate_irregular(duration=T, rng=np.random.default_rng(4))) for T in [1, 5, 25, 125]}
rates = {T: n / T for T, n in counts.items()}
results["duration_scaling"] = "rates by T: " + ", ".join(f"{T}s:{r:.1f}Hz" for T, r in rates.items())

for k, v in results.items():
    print(f"[check] {k}: {v}")

# %% [markdown]
# ## D. Many realizations: what varies and what is stable?

# %%
N_REAL = 200
rows = []
for r in range(N_REAL):
    sp = simulate_all(seed=1000 + r)
    for name, t in sp.items():
        s = summarize(t)
        s["neuron"] = name
        rows.append(s)
real = pd.DataFrame(rows)

agg = real.groupby("neuron")[["mean_rate_Hz", "CV_ISI", "CV2", "Fano_100ms", "frac_ISI<15ms"]] \
          .agg(["mean", "std"]).round(3)
print(agg.to_string())

# Figure: three realizations of each neuron as stacked rasters
fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
for ax, name in zip(axes, spikes):
    for i in range(5):
        t = simulate_all(seed=2000 + i)[name]
        ax.vlines(t, i + 0.1, i + 0.9, color=COLORS[name], lw=0.7)
    ax.set_ylabel(name); ax.set_yticks([])
axes[-1].set_xlabel("Time (s)")
axes[0].set_title("Five independent realizations of each model (5 s)")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/q1_realizations.png", dpi=150); plt.close(fig)

# Figure: distribution of statistics across realizations
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, col in zip(axes, ["mean_rate_Hz", "CV_ISI", "Fano_100ms"]):
    data = [real.loc[real.neuron == n, col].dropna() for n in spikes]
    ax.boxplot(data, showfliers=True)
    ax.set_xticklabels(list(spikes))
    ax.set_title(col)
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/q1_stats_across_realizations.png", dpi=150); plt.close(fig)

# Simple observation-only classifier using CV_ISI and fraction of short ISIs,
# with thresholds picked from the realizations.
def classify(times):
    s = summarize(times)
    if s["CV_ISI"] < 0.3:
        return "Regular"
    # bursting: strongly over-dispersed ISIs (CV > ~1.3) and many short ISIs
    if s["CV_ISI"] > 1.3 and s["frac_ISI<15ms"] > 0.5:
        return "Bursting"
    return "Irregular"

correct = 0; total = 0
for r in range(N_REAL):
    sp = simulate_all(seed=5000 + r)
    for name, t in sp.items():
        correct += classify(t) == name; total += 1
print(f"Observation-only classifier accuracy on {total} fresh trains: {correct/total:.1%}")

# %% [markdown]
# ## Interpretation
# * All three neurons fire at ~20 Hz, so mean rate alone cannot separate them.
# * Regular: raster evenly spaced, ISI histogram is a narrow peak, CV ~ 0.05, CV2 ~ 0.06.
# * Irregular (Poisson): ISI histogram is exponential, CV ~ 1, Fano factor ~ 1.
# * Bursting: ISIs are bimodal (short intra-burst, long inter-burst), CV > 1, Fano factor > 1,
#   a large fraction of ISIs < 15 ms yet the raster shows quiet gaps.
# * Two realizations of the same stochastic model can look quite different in raster
#   (especially bursting, where the number of bursts in 5 s is small, ~15), and the
#   spike count fluctuates ~ +/- sqrt(N). What stays stable are the *distributional*
#   statistics: CV_ISI, CV2, Fano factor, ISI shape.
# * From real observations you would compute these statistics over as long a recording
#   as possible (short recordings give noisy estimates), and compare the ISI shape.
#   Caveat: a Poisson neuron with a time-varying rate can also have CV > 1, so one
#   should additionally check CV2 or stationarity before calling it "bursting".
