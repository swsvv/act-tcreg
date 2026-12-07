"""Further analyses of the 300-trial evaluation (report, Section 5).

Reads results/results_unblinded.csv and prints:
  1. exact McNemar on trials paired by round and slot (same start position, close in time)
  2. block-level overdispersion of first-grasp counts against a binomial (simulation)
  3. a design-effect-adjusted z test for the model differences
  4. round-level tests (10 independent units): exact round permutation, sign test, cluster bootstrap CI
  5. paired t and Wilcoxon on round differences, and GEE logistic regression clustered by block or round
     (needs scipy and statsmodels; skipped without them)
  6. descriptive tables: by day, by start position, success given first grasp
  7. GEE with identity link clustered by block: model differences in percentage points with a
     small-sample (Mancl-DeRouen) correction (needs statsmodels)
  8. randomized-block analysis: block success rates (30 points) with model and round as factors,
     models compared within rounds; the analysis reported in the write-up (needs statsmodels)

    python eval300/extra_stats.py
    # with sections 5, 7 and 8:
    uv run --no-project --with scipy --with statsmodels --with pandas python eval300/extra_stats.py
"""

import csv
import math
import random
from math import comb, erf, sqrt
from pathlib import Path

RESULTS = Path(__file__).parent / "results" / "results_unblinded.csv"
PAIRS = [("C", "R"), ("C", "A"), ("R", "A")]
COLS = ("first_grasp", "success")
ROUNDS = range(1, 11)
DAY2_LAST_ROUND = 6  # rounds 1-6 ran on 12/2, 7-10 on 12/3


def load() -> list[dict]:
    with RESULTS.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["round"], r["slot"] = int(r["round"]), int(r["slot"])
        r["success"], r["first_grasp"] = int(r["success"]), int(r["first_grasp"])
    return rows


def mcnemar(rows: list[dict], x: str, y: str, col: str) -> tuple[int, int, float]:
    cell = {(r["round"], r["slot"], r["model"]): r[col] for r in rows}
    b = c = 0
    for (rnd, slot, m), v in cell.items():
        if m == x and (rnd, slot, y) in cell:
            b += v > cell[(rnd, slot, y)]
            c += cell[(rnd, slot, y)] > v
    n = b + c
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)
    return b, c, p


def block_counts(rows: list[dict], model: str, col: str) -> list[int]:
    blocks: dict[str, int] = {}
    for r in rows:
        if r["model"] == model:
            blocks[r["block"]] = blocks.get(r["block"], 0) + r[col]
    return [blocks[b] for b in sorted(blocks)]


def dispersion(counts: list[int], n: int = 10) -> float:
    p = sum(counts) / (n * len(counts))
    return sum((k - n * p) ** 2 / (n * p * (1 - p)) for k in counts)


def round_diffs(rows: list[dict], x: str, y: str, col: str) -> list[int]:
    tot: dict[tuple[str, int], int] = {}
    for r in rows:
        tot[(r["model"], r["round"])] = tot.get((r["model"], r["round"]), 0) + r[col]
    return [tot[(x, i)] - tot[(y, i)] for i in ROUNDS]


def round_level(rows: list[dict]) -> None:
    print("\n4. round-level tests on per-round differences (10 units, each = 10 trials per model)")
    rng, draws = random.Random(0), 20000
    for col in COLS:
        for x, y in PAIRS:
            d = round_diffs(rows, x, y, col)
            obs = abs(sum(d))
            n = len(d)
            # exact sign-flip permutation: swap the two models' labels within each round
            hits = sum(
                abs(sum(v if (s >> j) & 1 else -v for j, v in enumerate(d))) >= obs for s in range(2**n)
            )
            wins, losses = sum(v > 0 for v in d), sum(v < 0 for v in d)
            k = wins + losses
            sign_p = min(1.0, 2 * sum(comb(k, i) for i in range(min(wins, losses) + 1)) / 2**k)
            boot = sorted(sum(rng.choice(d) for _ in range(n)) / (10 * n) for _ in range(draws))
            lo, hi = boot[int(0.025 * draws)], boot[int(0.975 * draws) - 1]
            print(
                f"  {col:<12}{x}-{y}: diffs {d} | exact perm p={hits / 2**n:.4f} | "
                f"rounds won {wins}/{losses}, sign p={sign_p:.3f} | cluster bootstrap 95% {lo:+.2f}..{hi:+.2f}"
            )


def optional_models(rows: list[dict]) -> None:
    print("\n5. paired t / Wilcoxon on round differences, GEE logistic (reference R)")
    try:
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        from scipy import stats
    except ImportError as e:
        print(f"  skipped ({e.name} not installed; see the docstring for the uv command)")
        return
    for col in COLS:
        for x, y in PAIRS:
            d = round_diffs(rows, x, y, col)
            t = stats.ttest_1samp(d, 0)
            ci = t.confidence_interval()
            w = stats.wilcoxon(d)
            print(
                f"  {col:<12}{x}-{y}: paired t p={t.pvalue:.4f} 95% {ci.low / 10:+.2f}..{ci.high / 10:+.2f} | "
                f"Wilcoxon p={w.pvalue:.4f}"
            )
    df = pd.DataFrame(rows)
    df["model"] = pd.Categorical(df["model"], categories=["R", "A", "C"])
    for group in ("block", "round"):
        for col in COLS:
            fit = smf.gee(
                f"{col} ~ model",
                groups=group,
                data=df,
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable(),
            ).fit()
            lo, hi = fit.conf_int().loc["model[T.C]"]
            print(
                f"  GEE cluster={group:<5} {col:<12}C vs R OR {math.exp(fit.params['model[T.C]']):.2f} "
                f"(95% {math.exp(lo):.2f}-{math.exp(hi):.2f}) p={fit.pvalues['model[T.C]']:.4f} | "
                f"A vs R p={fit.pvalues['model[T.A]']:.4f} | within-cluster corr {fit.cov_struct.dep_params:.3f}"
            )


def descriptives(rows: list[dict]) -> None:
    print("\n6. descriptive tables")
    for col in COLS:
        for m in "ARC":
            d2 = [r[col] for r in rows if r["model"] == m and r["round"] <= DAY2_LAST_ROUND]
            d3 = [r[col] for r in rows if r["model"] == m and r["round"] > DAY2_LAST_ROUND]
            pos = [
                sum(r[col] for r in rows if r["model"] == m and r["position"] == f"P{i}") for i in range(1, 6)
            ]
            print(
                f"  {col:<12}{m}: 12/2 {sum(d2)}/{len(d2)}, 12/3 {sum(d3)}/{len(d3)} | P1..P5 (of 20) {pos}"
            )
    for m in "ARC":
        hit = [r["success"] for r in rows if r["model"] == m and r["first_grasp"]]
        miss = [r["success"] for r in rows if r["model"] == m and not r["first_grasp"]]
        print(f"  success given first grasp {m}: hit {sum(hit)}/{len(hit)}, miss {sum(miss)}/{len(miss)}")


def block_gee(rows: list[dict]) -> None:
    print("\n7. GEE on the 0/1 outcome, identity link, clustered by block (30 clusters)")
    print("   difference in percentage points, Mancl-DeRouen bias-reduced SE, t with 27 df")
    try:
        import pandas as pd
        import statsmodels.api as sm
        from scipy import stats
    except ImportError as e:
        print(f"  skipped ({e.name} not installed; see the docstring for the uv command)")
        return
    df = pd.DataFrame(rows)
    tq = stats.t.ppf(0.975, 27)
    for col in ("success", "first_grasp"):
        for x, y in PAIRS:
            sub = df[df["model"].isin([x, y])]
            exog = sm.add_constant((sub["model"] == x).astype(float).rename("diff"))
            fit = sm.GEE(
                sub[col].astype(float), exog, groups=sub["block"], family=sm.families.Gaussian()
            ).fit(cov_type="bias_reduced")
            b, se = fit.params["diff"], fit.bse["diff"]
            p = 2 * stats.t.sf(abs(b / se), 27)
            lo, hi = 100 * (b - tq * se), 100 * (b + tq * se)
            print(f"  {col:<12}{x}-{y}: {100 * b:+.1f} (95% {lo:+.1f}..{hi:+.1f}) p={p:.4f}")


def model_round(rows: list[dict]) -> None:
    print(
        "\n8. block success rates (30 points) ~ model + round; contrasts in percentage points, t with 18 df"
    )
    try:
        import numpy as np
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except ImportError as e:
        print(f"  skipped ({e.name} not installed; see the docstring for the uv command)")
        return
    df = pd.DataFrame(rows)
    for col in ("success", "first_grasp"):
        blocks = df.groupby(["round", "block", "model"])[col].mean().reset_index()
        fit = smf.ols(f'{col} ~ C(model, Treatment("A")) + C(round)', data=blocks).fit()
        p_round = sm.stats.anova_lm(fit).loc["C(round)", "PR(>F)"]
        print(f"  {col:<12}round effect F-test p={p_round:.4f}, residual df {fit.df_resid:.0f}")
        names = list(fit.params.index)
        for x, y in PAIRS:
            contrast = np.zeros(len(names))
            for m, sign in ((x, 1), (y, -1)):
                if m != "A":
                    contrast[names.index(f'C(model, Treatment("A"))[T.{m}]')] += sign
            t = fit.t_test(contrast)
            lo, hi = 100 * t.conf_int()[0]
            diff, p = 100 * float(t.effect[0]), float(t.pvalue)
            print(f"  {col:<12}{x}-{y}: {diff:+.1f} (95% {lo:+.1f}..{hi:+.1f}) p={p:.4f}")


def main() -> None:
    rows = load()
    print("1. exact McNemar, trials paired by round and slot")
    for col in ("first_grasp", "success"):
        for x, y in PAIRS:
            b, c, p = mcnemar(rows, x, y, col)
            print(f"  {col:<12}{x} vs {y}: only {x} {b}, only {y} {c}, p={p:.4f}")

    print("\n2. block overdispersion of first_grasp (binomial simulation, 20000 draws)")
    counts = {m: block_counts(rows, m, "first_grasp") for m in "ARC"}
    obs = {m: dispersion(v) for m, v in counts.items()}
    obs["all"] = sum(obs.values())
    hits = dict.fromkeys(obs, 0)
    rng, draws = random.Random(0), 20000
    for _ in range(draws):
        sim = {}
        for m, v in counts.items():
            p = sum(v) / (10 * len(v))
            y = [sum(rng.random() < p for _ in range(10)) for _ in v]
            sim[m] = dispersion(y) if 0 < sum(y) < 10 * len(v) else 0.0
        sim["all"] = sum(sim.values())
        for k in obs:
            hits[k] += sim[k] >= obs[k]
    for k in obs:
        extra = f" blocks {counts[k]}" if k in counts else ""
        print(f"  {k:<4}X2={obs[k]:.1f} p={hits[k] / draws:.4f}{extra}")
    deff = obs["all"] / (3 * 9)
    print(f"  design effect (X2/df) = {deff:.2f}")
    s_counts = {m: block_counts(rows, m, "success") for m in "ARC"}
    s_x2 = sum(dispersion(v) for v in s_counts.values())
    print(f"  success (no simulation): X2={s_x2:.1f}, design effect = {s_x2 / (3 * 9):.2f}")

    print("\n3. design-effect-adjusted z test, first_grasp")
    for x, y in PAIRS:
        px = sum(counts[x]) / 100
        py = sum(counts[y]) / 100
        z = (px - py) / sqrt((px * (1 - px) + py * (1 - py)) / 100 * deff)
        p = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
        print(f"  {x}-{y}: diff {px - py:+.2f}, z={z:.2f}, p={p:.4f}")

    round_level(rows)
    optional_models(rows)
    descriptives(rows)
    block_gee(rows)
    model_round(rows)


if __name__ == "__main__":
    main()
