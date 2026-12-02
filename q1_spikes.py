
#Q1 - Modeling and analyzing neural spike patterns

import os
import numpy as np
import matplotlib.pyplot as plt

DURATION = 5.0        #seconds 
RATE = 20.0           #target mean firing rate (Hz) shared by all 3 neurons
MIN_ISI = 0.001       #1ms: no two spikes can be closer than this
REFRACTORY = 0.002    #2ms dead time (irregular neuron)
FIG_DIR = "figures"

NAMES = ["Regular", "Irregular", "Bursting"]
COLORS = {"Regular": "tab:blue", "Irregular": "tab:orange", "Bursting": "tab:green"}


#A. Models
def build_train(first_spike, draw_isis, duration):
    """Build a spike train from a first spike time and a function draw_isis(n)
    that returns n random inter-spike intervals.
    Spike times are a cumulative sum of positive intervals, so they are
    automatically ordered. Spikes after `duration` are discarded."""
    if duration <= 0 or first_spike >= duration:
        return np.array([])
    spikes = np.array([first_spike])
    while spikes[-1] < duration:
        new = spikes[-1] + np.cumsum(draw_isis(100))
        spikes = np.concatenate((spikes, new))
    return spikes[spikes < duration]


def regular_neuron(duration=DURATION, rate=RATE, jitter=0.001, rng=None):
    """Regular neuron: ISI = 1/rate + tiny Gaussian noise (jitter, in seconds).
    jitter=0 gives a perfectly periodic neuron.
    Stochastic parts: the phase of the first spike and the small jitter."""
    if rng is None:
        rng = np.random.default_rng()
    period = 1.0 / rate
    first = rng.uniform(0, period)                      # random phase
    draw = lambda n: np.maximum(period + rng.normal(0, jitter, n), MIN_ISI)
    return build_train(first, draw, duration)


def irregular_neuron(duration=DURATION, rate=RATE, rng=None):
    """Irregular neuron: Poisson-like process with a 2 ms dead time.
    ISI = REFRACTORY + Exponential(mean = 1/rate - REFRACTORY),
    so the mean ISI is still 1/rate. Everything except the parameters is random."""
    if rng is None:
        rng = np.random.default_rng()
    mean_isi = 1.0 / rate
    first = rng.exponential(mean_isi)
    draw = lambda n: REFRACTORY + rng.exponential(mean_isi - REFRACTORY, n)
    return build_train(first, draw, duration)


def bursting_neuron(duration=DURATION, n_min=3, n_max=7, intra_isi=0.005,
                    intra_jitter=0.001, gap_min=0.1, gap_extra=0.13, rng=None):
    """Bursting neuron: clusters of spikes separated by quiet gaps.
    - spikes per burst: random integer in [n_min, n_max] (mean 5)
    - ISI inside a burst: Normal(5 ms, 1 ms), clipped at MIN_ISI
    - gap between last spike of a burst and first of the next:
      gap_min + Exponential(gap_extra) -> mean 230 ms
    With the default values the mean rate is about 20 Hz (like the others)."""
    if rng is None:
        rng = np.random.default_rng()
    spikes = []
    t = rng.uniform(0, 0.25)                            # start of first burst
    while t < duration:
        n = rng.integers(n_min, n_max + 1)
        isis = np.maximum(rng.normal(intra_isi, intra_jitter, n - 1), MIN_ISI)
        burst = t + np.concatenate(([0.0], np.cumsum(isis)))
        spikes.extend(burst)
        t = burst[-1] + gap_min + rng.exponential(gap_extra)
    spikes = np.array(spikes)
    return spikes[spikes < duration]


def simulate_all(duration=DURATION, seed=42):
    """Simulate the three neurons (each gets its own independent random stream)."""
    seeds = np.random.SeedSequence(seed).spawn(3)
    rngs = [np.random.default_rng(s) for s in seeds]
    return {
        "Regular": regular_neuron(duration, rng=rngs[0]),
        "Irregular": irregular_neuron(duration, rng=rngs[1]),
        "Bursting": bursting_neuron(duration, rng=rngs[2]),
    }


#B. Analysis tools
def spike_stats(spikes, duration=DURATION, bin_size=0.1, short_isi=0.01):
    """Numerical summary of one spike train."""
    n = len(spikes)
    stats = {"n_spikes": n, "rate": n / duration}
    if n < 3:
        for key in ["mean_isi", "cv", "cv2", "fano", "frac_short"]:
            stats[key] = np.nan
        return stats
    isi = np.diff(spikes)
    stats["mean_isi"] = isi.mean()
    stats["cv"] = isi.std() / isi.mean()            #global ISI variability
    #CV2: variability between consecutive intervals (local irregularity)
    stats["cv2"] = np.mean(2 * np.abs(isi[1:] - isi[:-1]) / (isi[1:] + isi[:-1]))
    #Fano factor: variance/mean of spike counts in bins (1 for Poisson)
    counts, _ = np.histogram(spikes, bins=np.arange(0, duration + 1e-9, bin_size))
    stats["fano"] = counts.var() / counts.mean() if counts.mean() > 0 else np.nan
    stats["frac_short"] = np.mean(isi < short_isi)   # fraction of ISIs < 10 ms
    return stats


def print_stats_table(trains, duration=DURATION):
    cols = ["n_spikes", "rate", "mean_isi", "cv", "cv2", "fano", "frac_short"]
    print(f"{'neuron':<10}" + "".join(f"{c:>12}" for c in cols))
    for name in NAMES:
        s = spike_stats(trains[name], duration)
        print(f"{name:<10}" + "".join(f"{s[c]:>12.3f}" for c in cols))


def save_fig(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches="tight")


def plot_raster(trains, duration=DURATION):
    fig, ax = plt.subplots(figsize=(10, 3))
    for i, name in enumerate(NAMES):
        ax.vlines(trains[name], i + 0.6, i + 1.4, color=COLORS[name], lw=0.8)
    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels(NAMES)
    ax.set_xlim(0, duration)
    ax.set_xlabel("Time (s)")
    ax.set_title("Raster plot of the three neurons")
    save_fig(fig, "q1_raster.png")
    return fig


def plot_binned_counts(trains, duration=DURATION, bin_size=0.05):
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True, sharey=True)
    bins = np.arange(0, duration + 1e-9, bin_size)
    for ax, name in zip(axes, NAMES):
        counts, _ = np.histogram(trains[name], bins=bins)
        ax.bar(bins[:-1], counts / bin_size, width=bin_size, align="edge",
               color=COLORS[name])
        ax.set_ylabel(f"{name}\nrate (Hz)")
    axes[-1].set_xlabel("Time (s)")
    axes[0].set_title(f"Firing rate in {int(bin_size * 1000)} ms bins")
    save_fig(fig, "q1_binned_rate.png")
    return fig


def plot_isi_hist(trains, max_isi=0.4, bin_size=0.005):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    bins = np.arange(0, max_isi + bin_size, bin_size)
    for ax, name in zip(axes, NAMES):
        isi = np.diff(trains[name])
        ax.hist(isi, bins=bins, color=COLORS[name])
        ax.set_title(f"{name} (n={len(isi)} ISIs)")
        ax.set_xlabel("ISI (s)")
    axes[0].set_ylabel("Count")
    fig.suptitle("ISI distributions (5 ms bins)")
    save_fig(fig, "q1_isi_hist.png")
    return fig


def plot_return_map(trains, max_isi=0.4):
    """ISI(n) vs ISI(n+1): shows whether short ISIs follow short ISIs (bursts)."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    for ax, name in zip(axes, NAMES):
        isi = np.diff(trains[name])
        ax.scatter(isi[:-1], isi[1:], s=10, color=COLORS[name])
        ax.set_title(name)
        ax.set_xlabel("ISI n (s)")
        ax.set_xlim(0, max_isi)
        ax.set_ylim(0, max_isi)
    axes[0].set_ylabel("ISI n+1 (s)")
    save_fig(fig, "q1_return_map.png")
    return fig


#C. Tests of the assumptions
def report(name, passed, detail):
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    return passed


def test_temporal_validity(n_seeds=200):
    """Temporal check: spike times sorted, ISIs positive and >= MIN_ISI,
    all spikes inside [0, duration)."""
    ok = True
    for seed in range(n_seeds):
        trains = simulate_all(DURATION, seed)
        for name, sp in trains.items():
            isi = np.diff(sp)
            if not (np.all(isi >= MIN_ISI - 1e-12) and sp[0] >= 0 and sp[-1] < DURATION):
                ok = False
    return report("temporal validity", ok,
                  f"{n_seeds} seeds x 3 neurons: ISIs >= {MIN_ISI*1000:.0f} ms, sorted, inside [0, {DURATION}) s")


def test_regular_is_constant():
    """Statistical check 1: with jitter = 0 all ISIs must equal 1/rate."""
    sp = regular_neuron(DURATION, jitter=0, rng=np.random.default_rng(0))
    isi = np.diff(sp)
    ok = np.allclose(isi, 1 / RATE) and isi.std() < 1e-9
    return report("regular neuron constant", ok,
                  f"jitter=0 -> ISI mean={isi.mean():.4f} s, std={isi.std():.2e}, n={len(sp)}")


def test_poisson_statistics():
    """Statistical check 2: for a long recording the irregular neuron should have
    mean ISI = 1/rate and CV = (1/rate - REFRACTORY)/(1/rate) = 0.96
    (exponential distribution: std == mean after removing the dead time)."""
    sp = irregular_neuron(2000.0, rng=np.random.default_rng(1))
    isi = np.diff(sp)
    expected_cv = (1 / RATE - REFRACTORY) / (1 / RATE)
    cv = isi.std() / isi.mean()
    ok = abs(isi.mean() - 1 / RATE) < 0.001 and abs(cv - expected_cv) < 0.02
    return report("irregular neuron statistics", ok,
                  f"mean ISI={isi.mean()*1000:.1f} ms (expected 50), CV={cv:.3f} (expected {expected_cv:.3f})")


def test_variability_increases():
    """Statistical check 3: more jitter -> larger CV, monotonically."""
    jitters = [0, 0.002, 0.005, 0.01, 0.02]
    cvs = []
    for j in jitters:
        isi = np.diff(regular_neuron(500.0, jitter=j, rng=np.random.default_rng(2)))
        cvs.append(isi.std() / isi.mean())
    ok = all(np.diff(cvs) > 0)
    return report("variability grows with jitter", ok,
                  "CV for jitter " + ", ".join(f"{j*1000:g}ms" for j in jitters)
                  + " = " + ", ".join(f"{c:.3f}" for c in cvs))


def test_burst_structure():
    """Statistical check 4: ISIs inside bursts are short, between bursts long,
    and nothing falls in between (bimodal). Mean rate should be ~20 Hz."""
    sp = bursting_neuron(1000.0, rng=np.random.default_rng(3))
    isi = np.diff(sp)
    in_gap = np.sum((isi > 0.02) & (isi < 0.1))
    frac_short = np.mean(isi < 0.02)
    rate = len(sp) / 1000.0
    ok = in_gap == 0 and abs(frac_short - 0.8) < 0.02 and abs(rate - RATE) < 1.0
    return report("bursting structure", ok,
                  f"ISIs in the 20-100 ms gap: {in_gap}; fraction short={frac_short:.3f} (expected 0.80); rate={rate:.1f} Hz")


def test_reproducibility():
    """Same seed -> identical spikes, different seed -> different spikes."""
    a, b, c = simulate_all(DURATION, 7), simulate_all(DURATION, 7), simulate_all(DURATION, 8)
    same = all(np.array_equal(a[n], b[n]) for n in NAMES)
    diff = all(not np.array_equal(a[n], c[n]) for n in NAMES)
    return report("reproducibility", same and diff,
                  f"same seed identical: {same}; different seed different: {diff}")


def test_edge_cases():
    """Edge case: zero / negative / extremely short durations must not crash and
    must give empty (or near-empty) trains; also spike counts must grow with duration."""
    ok = True
    for d in [0, -1, 0.001, 0.01]:
        for name, f in [("Regular", regular_neuron), ("Irregular", irregular_neuron),
                        ("Bursting", bursting_neuron)]:
            sp = f(d, rng=np.random.default_rng(0))
            if len(sp) > 0 and sp[-1] >= d:
                ok = False
            if d <= 0 and len(sp) != 0:
                ok = False
    return report("edge cases (duration <= 0.01 s)", ok,
                  "empty/short recordings handled; no spike outside the recording")


def test_duration_scaling():
    """Edge case: the estimated rate should converge to 20 Hz as duration grows."""
    print("   duration -> mean rate (Hz) over 50 seeds [mean +- sd]")
    ok = True
    last_sd = {n: np.inf for n in NAMES}
    for d in [0.5, 5, 50, 500]:
        row = f"   {d:>6} s: "
        for name, f in [("Regular", regular_neuron), ("Irregular", irregular_neuron),
                        ("Bursting", bursting_neuron)]:
            rates = np.array([len(f(d, rng=np.random.default_rng(s))) / d for s in range(50)])
            row += f"{name} {rates.mean():5.1f}+-{rates.std():4.2f}   "
            if d == 500 and abs(rates.mean() - RATE) > 1.0:
                ok = False
        print(row)
    return report("duration scaling", ok, "mean rate approaches 20 Hz for long recordings")


def run_part_C():
    results = [
        test_temporal_validity(),
        test_regular_is_constant(),
        test_poisson_statistics(),
        test_variability_increases(),
        test_burst_structure(),
        test_reproducibility(),
        test_edge_cases(),
        test_duration_scaling(),
    ]
    print(f"\n{sum(results)}/{len(results)} tests passed")
    return results


#D. Realizations
def realizations(n=100):
    """Simulate n independent recordings; return dict name -> dict stat -> array."""
    out = {name: {k: [] for k in ["rate", "cv", "cv2", "fano", "frac_short"]} for name in NAMES}
    for seed in range(1000, 1000 + n):
        trains = simulate_all(DURATION, seed)
        for name in NAMES:
            s = spike_stats(trains[name])
            for k in out[name]:
                out[name][k].append(s[k])
    for name in NAMES:
        for k in out[name]:
            out[name][k] = np.array(out[name][k])
    return out


def print_realization_table(res):
    cols = ["rate", "cv", "cv2", "fano", "frac_short"]
    print(f"{'neuron':<10}" + "".join(f"{c:>20}" for c in cols))
    for name in NAMES:
        row = f"{name:<10}"
        for c in cols:
            row += f"{res[name][c].mean():>12.2f} +-{res[name][c].std():5.2f}"
        print(row)


def plot_realizations_raster(n=4, seed0=100):
    """Raster of n different realizations for each neuron type."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for ax, name in zip(axes, NAMES):
        for r in range(n):
            trains = simulate_all(DURATION, seed0 + r)
            ax.vlines(trains[name], r + 0.6, r + 1.4, color=COLORS[name], lw=0.8)
        ax.set_ylabel(name)
        ax.set_yticks(range(1, n + 1))
    axes[-1].set_xlabel("Time (s)")
    axes[0].set_title(f"{n} different realizations of each model (one per row)")
    save_fig(fig, "q1_realizations_raster.png")
    return fig


def plot_realization_spread(res):
    """Scatter of rate vs CV, and rate vs Fano, one dot per realization."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    pairs = [("rate", "cv"), ("rate", "fano"), ("cv", "frac_short")]
    labels = {"rate": "Mean rate (Hz)", "cv": "ISI CV", "fano": "Fano factor (100 ms)",
              "frac_short": "Fraction ISI < 10 ms"}
    for ax, (x, y) in zip(axes, pairs):
        for name in NAMES:
            ax.scatter(res[name][x], res[name][y], s=12, alpha=0.7,
                       color=COLORS[name], label=name)
        ax.set_xlabel(labels[x])
        ax.set_ylabel(labels[y])
    axes[0].legend()
    fig.suptitle("100 realizations of each model")
    save_fig(fig, "q1_realization_spread.png")
    return fig


#Run everything
def main():
    trains = simulate_all(DURATION, seed=42)

    print("=== B. Statistics of the main recording ===")
    print_stats_table(trains)
    plot_raster(trains)
    plot_binned_counts(trains)
    plot_isi_hist(trains)
    plot_return_map(trains)

    print("\n=== C. Checks ===")
    run_part_C()

    print("\n=== D. 100 realizations (mean +- sd) ===")
    res = realizations(100)
    print_realization_table(res)
    plot_realizations_raster()
    plot_realization_spread(res)

    plt.show()


if __name__ == "__main__":
    main()
