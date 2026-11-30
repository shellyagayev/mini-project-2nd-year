"""Q1: Modeling and analyzing neural spike patterns.
"""


import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)
DURATION = 5.0        #seconds
SEED = 42
REFRACTORY = 0.001    #1ms minimum ISI
COLORS = {"Regular": "tab:blue", "Irregular": "tab:green", "Bursting": "tab:red"}


#A. Models
def _validate(rate=None, duration=None):
    if rate is not None and rate <= 0:
        raise ValueError("rate must be positive")
    if duration is not None and duration < 0:
        raise ValueError("duration must be non-negative")


def _clip(times, duration):
    """Keep only spikes inside the recording window [0, duration)."""
    return times[(times >= 0) & (times < duration)]


def simulate_regular(rate=20.0, jitter_cv=0.05, duration=DURATION, rng=None):
    """Near-periodic: ISI ~ Normal(1/rate, (jitter_cv/rate)^2), floored at REFRACTORY.
    The first spike is placed at a uniform random phase in [0, period)."""
    _validate(rate, duration)
    rng = np.random.default_rng() if rng is None else rng
    period = 1.0 / rate
    n = int(duration * rate * 2) + 10
    isis = np.full(n, period) if jitter_cv == 0 else rng.normal(period, jitter_cv * period, n)
    isis = np.maximum(isis, REFRACTORY)
    first = rng.uniform(0, period)
    times = first + np.concatenate([[0.0], np.cumsum(isis)])
    return _clip(times, duration)


def simulate_irregular(rate=20.0, duration=DURATION, rng=None):
    """Homogeneous Poisson process: ISI ~ Exponential(rate), floored at REFRACTORY."""
    _validate(rate, duration)
    rng = np.random.default_rng() if rng is None else rng
    n = int(duration * rate * 3) + 20
    isis = np.maximum(rng.exponential(1.0 / rate, n), REFRACTORY)
    return _clip(np.cumsum(isis), duration)


def simulate_bursting(burst_rate=3.85, mean_spikes_per_burst=6.0,
                      intra_isi=0.008, intra_shape=8.0,
                      duration=DURATION, rng=None):
    """Bursts of 1 + Poisson(k-1) spikes with Gamma(shape, mean=intra_isi) ISIs inside the
    burst; quiet gaps ~ Exponential(burst_rate), measured from the END of the previous burst.
    Expected overall rate ~ k / (1/burst_rate + (k-1)*intra_isi) ~ 20 Hz."""
    _validate(burst_rate, duration)
    rng = np.random.default_rng() if rng is None else rng
    spikes = []
    t = max(rng.exponential(1.0 / burst_rate), 0.0)
    while t < duration:
        n_sp = 1 + rng.poisson(mean_spikes_per_burst - 1)
        gaps = np.maximum(rng.gamma(intra_shape, intra_isi / intra_shape, n_sp - 1), REFRACTORY)
        burst = t + np.concatenate([[0.0], np.cumsum(gaps)])
        spikes.append(burst)
        t = burst[-1] + max(rng.exponential(1.0 / burst_rate), REFRACTORY)
    if not spikes:
        return np.array([])
    return _clip(np.concatenate(spikes), duration)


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


#B. Investigation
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
        "CV2": np.mean(2 * np.abs(d[1:] - d[:-1]) / (d[1:] + d[:-1])) if len(d) > 1 else np.nan,
    }
    counts, _ = np.histogram(times, bins=np.arange(0, duration + 1e-9, 0.1))
    out["Fano_100ms"] = counts.var(ddof=1) / counts.mean() if counts.mean() > 0 else np.nan
    out["frac_ISI<15ms"] = np.mean(d < 0.015) if len(d) else np.nan
    return out


summary = pd.DataFrame({k: summarize(v) for k, v in spikes.items()}).T
print(summary.round(3).to_string())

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
ax.set_title("Spike rate over time")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/q1_overview.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
logbins = np.logspace(-3, 0, 50)
for name, t in spikes.items():
    ax.hist(isi(t), bins=logbins, alpha=0.55, color=COLORS[name], label=name)
ax.set_xscale("log"); ax.set_xlabel("ISI (s, log scale)"); ax.set_ylabel("Count")
ax.legend(); ax.set_title("ISI distributions on a log axis")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/q1_isi_log.png", dpi=150); plt.close(fig)

#C. Tests of assumptions
results = {}

#test 1 (temporal): spike times valid, strictly ordered, ISIs >= refractory, over 3000 seeds
n_trains = 0
for s in range(3000):
    for name, t in simulate_all(seed=s).items():
        n_trains += 1
        if len(t) == 0:
            continue
        assert t.min() >= 0 and t.max() < DURATION, f"{name} seed {s}: spike outside window"
        if len(t) > 1:
            assert np.diff(t).min() >= REFRACTORY - 1e-12, f"{name} seed {s}: ISI below refractory"
results["1_temporal_validity"] = f"pass ({n_trains} trains: sorted, in window, ISI >= 1 ms)"

#test 2 (temporal): regular neuron has near-constant ISIs; exactly constant at zero jitter
cv_reg = summarize(spikes["Regular"])["CV_ISI"]
assert cv_reg < 0.15, cv_reg
exact = simulate_regular(jitter_cv=0, rng=np.random.default_rng(0))
assert np.allclose(np.diff(exact), 1 / 20.0)
results["2_regular_constant_ISI"] = f"pass (CV={cv_reg:.3f}; exactly 50 ms when jitter=0)"

#test 3 (statistical): irregular ISIs are exponential. The 1 ms floor clamps ~2% of ISIs,
#so test (ISI - floor | ISI > floor), which is exactly exponential by memorylessness.
d = np.diff(simulate_irregular(duration=500, rng=np.random.default_rng(1)))
d_above = d[d > REFRACTORY + 1e-9] - REFRACTORY
ks = stats.kstest(d_above, "expon", args=(0, d_above.mean()))
cv_irr = d.std(ddof=1) / d.mean()
assert abs(cv_irr - 1) < 0.1 and ks.pvalue > 0.01, (cv_irr, ks)
results["3_irregular_exponential"] = f"pass (CV={cv_irr:.3f}, KS p={ks.pvalue:.2f})"

#test 4 (statistical): more jitter => larger CV, monotonically, and CV ~ jitter_cv
jit_levels = [0.0, 0.05, 0.1, 0.2, 0.4]
cvs = []
for j in jit_levels:
    dd = np.diff(simulate_regular(jitter_cv=j, duration=200, rng=np.random.default_rng(2)))
    cvs.append(dd.std(ddof=1) / dd.mean())
assert all(np.diff(cvs) > 0) and np.allclose(cvs, jit_levels, atol=0.02), cvs
results["4_jitter_vs_CV"] = "pass (" + ", ".join(f"{j}->{c:.2f}" for j, c in zip(jit_levels, cvs)) + ")"

#test 5 (statistical): bursting ISIs are bimodal and the long-run rate matches the design (~20 Hz)
long_b = simulate_bursting(duration=300, rng=np.random.default_rng(3))
db = np.diff(long_b)
short, long_ = db[db < 0.05], db[db >= 0.05]
rate_b = len(long_b) / 300
assert len(short) > 0 and len(long_) > 0 and np.median(long_) > 5 * np.median(short)
assert 18 < rate_b < 22, rate_b
results["5_bursting_bimodal_and_rate"] = (f"pass (median ISI in burst={1000*np.median(short):.1f} ms, "
                                          f"between bursts={1000*np.median(long_):.0f} ms, rate={rate_b:.1f} Hz)")

#test 6 (reproducibility): same seed -> identical; different seed -> different
a, b, c = simulate_all(seed=7), simulate_all(seed=7), simulate_all(seed=8)
assert all(np.array_equal(a[k], b[k]) for k in a)
assert all(not np.array_equal(a[k], c[k]) for k in a)
results["6_seed_reproducibility"] = "pass"

#test 7 (edge cases):
assert len(simulate_irregular(duration=0.0, rng=np.random.default_rng(0))) == 0
assert len(simulate_bursting(duration=0.0, rng=np.random.default_rng(0))) == 0
assert len(simulate_regular(duration=0.0, rng=np.random.default_rng(0))) == 0
hi = simulate_irregular(rate=2000, duration=2, rng=np.random.default_rng(0))
assert np.diff(hi).min() >= REFRACTORY - 1e-12          # floor holds at extreme rate
_ = simulate_irregular(rate=0.1, duration=1, rng=np.random.default_rng(0))  # may be empty, no crash
for bad_call in (lambda: simulate_irregular(rate=0), lambda: simulate_regular(duration=-1)):
    try:
        bad_call(); raise AssertionError("invalid parameters were accepted")
    except ValueError:
        pass
results["7_edge_cases"] = "pass (T=0, 2 kHz, 0.1 Hz, invalid parameters rejected)"

#test 8 (duration): rate estimates converge to the design rate as T grows
rates = {T: len(simulate_irregular(duration=T, rng=np.random.default_rng(4))) / T for T in [1, 5, 25, 125, 625]}
assert abs(rates[625] - 20) < 1.5, rates
results["8_duration_scaling"] = "pass (" + ", ".join(f"{T}s:{r:.1f}Hz" for T, r in rates.items()) + ")"

for k, v in results.items():
    print(f"[check {k}] {v}")

#Figure for the statistical checks (jitter -> CV, and bursting ISI shape on long recording)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(jit_levels, cvs, "o-", label="measured CV"); axes[0].plot(jit_levels, jit_levels, "k--", label="y = x")
axes[0].set_xlabel("jitter_cv (model parameter)"); axes[0].set_ylabel("ISI CV (measured)")
axes[0].set_title("Check 4: variability parameter works"); axes[0].legend()
axes[1].hist(db, bins=np.logspace(-3, 0.5, 60), color="tab:red", alpha=0.7)
axes[1].set_xscale("log"); axes[1].set_xlabel("ISI (s, log)"); axes[1].set_ylabel("Count")
axes[1].set_title("Check 5: bursting ISIs are bimodal (300 s)")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/q1_checks.png", dpi=150); plt.close(fig)

#D. Realizations
N_REAL = 200
rows = []
for r in range(N_REAL):
    for name, t in simulate_all(seed=1000 + r).items():
        s = summarize(t); s["neuron"] = name; rows.append(s)
real = pd.DataFrame(rows)

cols = ["mean_rate_Hz", "CV_ISI", "CV2", "Fano_100ms", "frac_ISI<15ms"]
print(real.groupby("neuron")[cols].agg(["mean", "std"]).round(3).to_string())
print(real.groupby("neuron")["n_spikes"].agg(["mean", "std", "min", "max"]).round(1).to_string())

fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
for ax, name in zip(axes, spikes):
    for i in range(5):
        ax.vlines(simulate_all(seed=2000 + i)[name], i + 0.1, i + 0.9, color=COLORS[name], lw=0.7)
    ax.set_ylabel(name); ax.set_yticks([])
axes[-1].set_xlabel("Time (s)")
axes[0].set_title("Five independent realizations of each model")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/q1_realizations.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, col in zip(axes, ["mean_rate_Hz", "CV_ISI", "Fano_100ms"]):
    ax.boxplot([real.loc[real.neuron == n, col].dropna() for n in spikes], showfliers=True)
    ax.set_xticklabels(list(spikes)); ax.set_title(f"{col} across {N_REAL} realizations")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/q1_stats_across_realizations.png", dpi=150); plt.close(fig)


def classify(times):
    """Observation-only rule: uses just the spike times, not the generating model."""
    s = summarize(times)
    if s["CV_ISI"] < 0.3:
        return "Regular"
    if s["CV_ISI"] > 1.5 and s["frac_ISI<15ms"] > 0.5:
        return "Bursting"
    return "Irregular"


conf = pd.DataFrame(0, index=list(spikes), columns=list(spikes))
for r in range(N_REAL):
    for name, t in simulate_all(seed=5000 + r).items():   #fresh seeds, not used to pick thresholds
        conf.loc[name, classify(t)] += 1
print("Confusion matrix (rows = true, cols = predicted):\n", conf.to_string())
print(f"Accuracy: {np.trace(conf.values) / conf.values.sum():.1%}")