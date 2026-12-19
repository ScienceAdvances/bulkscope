"""Group-comparison statistics behind box plots and activity comparisons.

Wilcoxon rank-sum (unpaired) or signed-rank (paired) is the default test,
matching ggpubr's default. Student/Welch t tests are opt-in. No multiple-testing
correction is applied unless explicitly requested.

For fewer than 50 observations per group, Wilcoxon p-values are exact: the
standard distribution when ranks are unique, or the exact conditional
permutation distribution given the observed tie/zero pattern otherwise. This
matches R >= 4.6 ``wilcox.test`` defaults. Larger samples use the normal
approximation with continuity and tie corrections. The signed-rank statistic
is the sum of positive ranks, as reported by R.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sstats

_STAR_LEVELS = ((0.0001, "****"), (0.001, "***"), (0.01, "**"), (0.05, "*"))
_METHOD_ALIASES = {
    "wilcoxon": "wilcoxon",
    "wilcox": "wilcoxon",
    "mannwhitney": "wilcoxon",
    "mann-whitney": "wilcoxon",
    "mwu": "wilcoxon",
    "t": "t",
    "ttest": "t",
    "t-test": "t",
    "welch": "t",
}
_CORRECTIONS = {"none", "holm", "bonferroni", "bh", "fdr", "fdr_bh"}
_COLUMNS = [
    "group1",
    "group2",
    "n1",
    "n2",
    "statistic",
    "p_value",
    "p_adj",
    "method",
    "paired",
    "correction",
    "effect_size",
    "effect_size_type",
    "stars",
]


def normalize_method(method):
    key = str(method).strip().lower()
    if key not in _METHOD_ALIASES:
        raise ValueError("method must be 'wilcoxon' or 't'.")
    return _METHOD_ALIASES[key]


def normalize_correction(correction):
    key = "none" if correction is None else str(correction).strip().lower()
    if key not in _CORRECTIONS:
        raise ValueError("correction must be none, holm, bonferroni, or bh.")
    if key in {"fdr", "fdr_bh"}:
        key = "bh"
    return key


def normalize_label_format(label_format):
    if label_format not in {"p_star", "p", "star"}:
        raise ValueError("label_format must be 'p_star', 'p', or 'star'.")
    return label_format


def significance_stars(p):
    """Map a p-value to ggpubr-style significance stars."""
    value = float(p)
    if not np.isfinite(value):
        return "NA"
    for threshold, label in _STAR_LEVELS:
        if value < threshold:
            return label
    return "ns"


def format_p_value(p, style="p_star"):
    """Format an adjusted p-value for bracket labels: p value, stars, or both."""
    style = normalize_label_format(style)
    value = float(p)
    stars = significance_stars(value)
    if not np.isfinite(value):
        return "NA" if style == "star" else "p = NA"
    if value >= 0.001:
        text = f"p = {value:.3g}"
    else:
        text = f"p = {value:.2e}"
    if style == "p":
        return text
    if style == "star":
        return stars
    return f"{text} {stars}" if stars != "ns" else f"{text} ns"


def adjust_pvalues(p_values, method="none"):
    """Adjust finite p-values while preserving missing entries."""
    method = normalize_correction(method)
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    finite = np.isfinite(p)
    if method == "none":
        out[finite] = p[finite]
        return out
    values = np.clip(p[finite], 0.0, 1.0)
    m = values.size
    if not m:
        return out
    if method == "bonferroni":
        adjusted = np.minimum(values * m, 1.0)
    elif method == "bh":
        adjusted = sstats.false_discovery_control(values, method="bh")
    else:
        order = np.argsort(values, kind="mergesort")
        ranked = values[order]
        scaled = np.minimum(ranked * (m - np.arange(m)), 1.0)
        adjusted = np.empty(m)
        adjusted[order] = np.maximum.accumulate(scaled)
    out[finite] = adjusted
    return out


def resolve_levels(groups, order=None):
    """Resolve observed group levels, optionally forced into a requested order."""
    observed = list(pd.unique(groups))
    if any(pd.isna(level) for level in observed):
        raise ValueError("Group labels must not be missing.")
    if order is None:
        return observed
    requested = list(order)
    if len(requested) != len(set(requested)):
        raise ValueError("order contains duplicate group labels.")
    missing = [level for level in observed if level not in requested]
    unknown = [level for level in requested if level not in observed]
    if missing or unknown:
        raise ValueError(
            f"order must list every observed group exactly once; missing={missing}, unknown={unknown}."
        )
    return requested


def _numeric(values, label):
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{label} is empty.")
    return array


def _unpaired(x, y):
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    return x, y


def _paired(x, y):
    if x.size != y.size:
        raise ValueError(
            "Paired tests require equal numbers of observations in both groups, matched in input order."
        )
    keep = np.isfinite(x) & np.isfinite(y)
    return x[keep], y[keep]


def _cliffs_delta(x, y, statistic):
    return float(2.0 * statistic / (len(x) * len(y)) - 1.0)


def _rank_biserial(differences):
    nonzero = differences[differences != 0]
    if not nonzero.size:
        return 0.0
    ranks = sstats.rankdata(np.abs(nonzero))
    positive = ranks[nonzero > 0].sum()
    negative = ranks[nonzero < 0].sum()
    total = positive + negative
    return float((positive - negative) / total) if total else 0.0


def _cohens_d(x, y):
    n1, n2 = len(x), len(y)
    pooled = ((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2)
    if pooled <= 0:
        return float("nan")
    return float((x.mean() - y.mean()) / np.sqrt(pooled))


def _two_sample_exact_p(ranks, n1, observed_statistic, alternative):
    """Exact conditional permutation p-value for tied rank-sum statistics."""
    scaled = np.rint(2.0 * np.asarray(ranks, dtype=float)).astype(np.int64)
    total = int(scaled.sum())
    m = int(n1)
    counts = np.zeros((m + 1, total + 1), dtype=np.float64)
    counts[0, 0] = 1.0
    for used, rank in enumerate(scaled, start=1):
        for chosen in range(min(m, used), 0, -1):
            counts[chosen, rank:] += counts[chosen - 1, : total + 1 - rank]
    row = counts[m]
    ways = float(row.sum())
    observed = int(round(2.0 * observed_statistic)) + m * (m + 1)
    lower = float(row[: observed + 1].sum()) / ways
    upper = float(row[observed:].sum()) / ways
    if alternative == "less":
        return min(lower, 1.0)
    if alternative == "greater":
        return min(upper, 1.0)
    return min(1.0, 2.0 * lower, 2.0 * upper)


def _signed_rank_exact_p(ranks, observed_statistic, alternative):
    """Exact conditional permutation p-value for tied/zero signed ranks."""
    scaled = [int(round(2.0 * rank)) for rank in ranks]
    distribution = {0: 1}
    for rank in scaled:
        updated = dict(distribution)
        for total, count in distribution.items():
            updated[total + rank] = updated.get(total + rank, 0) + count
        distribution = updated
    ways = float(2 ** len(scaled))
    observed = int(round(2.0 * observed_statistic))
    lower = sum(count for total, count in distribution.items() if total <= observed) / ways
    upper = sum(count for total, count in distribution.items() if total >= observed) / ways
    if alternative == "less":
        return min(lower, 1.0)
    if alternative == "greater":
        return min(upper, 1.0)
    tail = upper if 2 * observed > sum(scaled) else lower
    return min(1.0, 2.0 * tail)


def test_two_groups(
    x, y, *, method="wilcoxon", paired=False, alternative="two-sided", equal_var=False
):
    """Compare two numeric groups; returns statistic, p-value, and effect size.

    ``alternative`` follows the usual x-versus-y convention: ``'less'`` tests
    whether x is smaller than y and ``'greater'`` whether x is larger.
    ``paired=True`` matches observations by position after dropping missing
    pairs. ``equal_var`` only affects the unpaired t test (default Welch).
    """
    method = normalize_method(method)
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError("alternative must be two-sided, less, or greater.")
    x = _numeric(x, "x")
    y = _numeric(y, "y")
    x, y = _paired(x, y) if paired else _unpaired(x, y)
    if len(x) < 2 or len(y) < 2:
        raise ValueError("Each group requires at least two finite observations.")
    if method == "wilcoxon":
        if paired:
            differences = x - y
            if np.all(differences == 0):
                statistic, p_value = 0.0, 1.0
            else:
                ranks = sstats.rankdata(np.abs(differences))
                zeros = bool(np.any(differences == 0))
                nonzero_ranks = ranks[differences != 0]
                ties = len(np.unique(nonzero_ranks)) != len(nonzero_ranks)
                if len(differences) < 50:
                    statistic = float(ranks[differences > 0].sum())
                    if ties or zeros:
                        p_value = _signed_rank_exact_p(
                            nonzero_ranks, statistic, alternative
                        )
                    else:
                        result = sstats.wilcoxon(
                            differences,
                            alternative=alternative,
                            zero_method="wilcox",
                            method="exact",
                        )
                        p_value = float(result.pvalue)
                else:
                    result = sstats.wilcoxon(
                        differences,
                        alternative=alternative,
                        zero_method="wilcox",
                        method="approx",
                        correction=True,
                    )
                    statistic, p_value = float(result.statistic), float(result.pvalue)
            effect, effect_type = _rank_biserial(differences), "matched_rank_biserial"
        else:
            combined = np.concatenate([x, y])
            ranks = sstats.rankdata(combined)
            ties = len(np.unique(combined)) != len(combined)
            if len(x) < 50 and len(y) < 50:
                if ties:
                    statistic = float(
                        ranks[: len(x)].sum() - len(x) * (len(x) + 1) / 2.0
                    )
                    p_value = _two_sample_exact_p(ranks, len(x), statistic, alternative)
                else:
                    result = sstats.mannwhitneyu(
                        x, y, alternative=alternative, method="exact"
                    )
                    statistic, p_value = float(result.statistic), float(result.pvalue)
            else:
                result = sstats.mannwhitneyu(
                    x, y, alternative=alternative, method="asymptotic", use_continuity=True
                )
                statistic, p_value = float(result.statistic), float(result.pvalue)
            effect, effect_type = _cliffs_delta(x, y, statistic), "cliffs_delta"
    else:
        if not paired and x.var(ddof=1) == 0 and y.var(ddof=1) == 0:
            raise ValueError(
                "The t test is undefined when both groups have zero variance; use method='wilcoxon'."
            )
        if paired:
            differences = x - y
            spread = differences.std(ddof=1)
            if spread == 0:
                if np.all(differences == 0):
                    statistic, p_value, effect = 0.0, 1.0, 0.0
                else:
                    raise ValueError(
                        "The paired t test is undefined when all differences are identical and nonzero."
                    )
            else:
                result = sstats.ttest_rel(x, y, alternative=alternative)
                statistic, p_value = float(result.statistic), float(result.pvalue)
                effect = float(differences.mean() / spread)
            effect_type = "cohens_dz"
        else:
            result = sstats.ttest_ind(x, y, equal_var=equal_var, alternative=alternative)
            statistic, p_value = float(result.statistic), float(result.pvalue)
            effect = _cohens_d(x, y)
            effect_type = "cohens_d"
    return {
        "n1": int(len(x)),
        "n2": int(len(y)),
        "statistic": float(statistic),
        "p_value": float(p_value),
        "method": method,
        "paired": bool(paired),
        "effect_size": float(effect),
        "effect_size_type": effect_type,
    }


def _resolve_comparisons(levels, comparisons):
    if comparisons is None:
        return list(combinations(levels, 2))
    pairs = []
    seen = set()
    for pair in comparisons:
        items = list(pair)
        if len(items) != 2:
            raise ValueError("Each comparison must be a pair of group labels.")
        first, second = items
        if first == second:
            raise ValueError("A comparison requires two different groups.")
        if first not in levels or second not in levels:
            raise ValueError(f"Comparison {tuple(items)!r} contains an unknown group label.")
        key = (first, second)
        if key in seen:
            raise ValueError(f"Duplicate comparison {tuple(items)!r}.")
        seen.add(key)
        pairs.append((first, second))
    if not pairs:
        raise ValueError("comparisons must contain at least one group pair.")
    return pairs


def pairwise_groups(
    values,
    groups,
    *,
    method="wilcoxon",
    paired=False,
    correction="none",
    comparisons=None,
    order=None,
    alternative="two-sided",
    equal_var=False,
):
    """Run two-group tests for every requested pair and return a tidy table.

    With ``comparisons=None`` all pairs of observed groups are tested in the
    level order. Passing explicit ``(group1, group2)`` pairs restricts testing
    and preserves the supplied order. ``correction`` defaults to ``'none'``;
    supported values are ``'holm'``, ``'bonferroni'``, and ``'bh'``.
    """
    method = normalize_method(method)
    correction = normalize_correction(correction)
    values = _numeric(values, "values")
    groups = np.asarray(groups).reshape(-1)
    if groups.size != values.size:
        raise ValueError("values and groups must have the same length.")
    finite = np.isfinite(values)
    values, groups = values[finite], groups[finite]
    if not values.size:
        raise ValueError("No finite values remain after dropping missing observations.")
    levels = resolve_levels(groups, order)
    if len(levels) < 2:
        raise ValueError("At least two groups are required for pairwise comparisons.")
    pairs = _resolve_comparisons(levels, comparisons)
    by_level = {level: values[groups == level] for level in levels}
    rows = []
    for first, second in pairs:
        first_values, second_values = by_level[first], by_level[second]
        if paired and len(first_values) != len(second_values):
            raise ValueError(
                "Paired tests require equal numbers of observations in both groups, "
                "matched in input order."
            )
        result = test_two_groups(
            first_values,
            second_values,
            method=method,
            paired=paired,
            alternative=alternative,
            equal_var=equal_var,
        )
        rows.append(
            {
                "group1": first,
                "group2": second,
                "n1": result["n1"],
                "n2": result["n2"],
                "statistic": result["statistic"],
                "p_value": result["p_value"],
                "method": result["method"],
                "paired": result["paired"],
                "correction": correction,
                "effect_size": result["effect_size"],
                "effect_size_type": result["effect_size_type"],
            }
        )
    table = pd.DataFrame(rows)
    table["p_adj"] = adjust_pvalues(table["p_value"].to_numpy(), correction)
    table["stars"] = table["p_adj"].map(significance_stars)
    return table[_COLUMNS]
