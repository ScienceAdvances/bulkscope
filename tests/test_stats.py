from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import bulkscope as bs

FIXTURES = Path(__file__).parent / "fixtures"


def _reference():
    return pd.read_csv(FIXTURES / "pairwise_reference.csv")


def _inputs():
    unpaired = pd.read_csv(FIXTURES / "pairwise_input.csv")
    paired = pd.read_csv(FIXTURES / "pairwise_paired_input.csv")
    return unpaired, paired


@pytest.mark.parametrize(
    "row",
    [row for _, row in _reference().iterrows()],
    ids=lambda row: f"{row.dataset}-{row.group1}-{row.group2}-{row.method}",
)
def test_python_matches_r_reference(row):
    unpaired, paired = _inputs()
    data = paired if row.dataset == "paired" else unpaired
    group1 = data.loc[data.group.eq(row.group1), "value"].to_numpy()
    group2 = data.loc[data.group.eq(row.group2), "value"].to_numpy()
    alternative = row.alternative.replace("two.sided", "two-sided")
    result = bs.tl.test_two_groups(
        group1, group2, method=row.method, paired=bool(row.paired), alternative=alternative
    )
    assert result["n1"] == row.n1 and result["n2"] == row.n2
    assert result["statistic"] == pytest.approx(row.statistic, abs=1e-9)
    assert result["p_value"] == pytest.approx(row.p_value, abs=1e-12)


@pytest.mark.parametrize("method", ["wilcoxon", "t"])
@pytest.mark.parametrize("correction", ["holm", "bh"])
def test_pairwise_adjustment_matches_r(method, correction):
    unpaired, _ = _inputs()
    table = bs.tl.pairwise_groups(
        unpaired.value, unpaired.group, method=method, correction=correction
    )
    reference = _reference()
    reference = reference.loc[reference.dataset.eq("unpaired") & reference.method.eq(method)]
    assert [tuple(pair) for pair in zip(table.group1, table.group2)] == [
        tuple(pair) for pair in zip(reference.group1, reference.group2)
    ]
    np.testing.assert_allclose(table.p_adj, reference[f"p_adj_{correction}"], rtol=1e-10)


def test_defaults_are_wilcoxon_all_pairs_without_correction():
    unpaired, _ = _inputs()
    table = bs.tl.pairwise_groups(unpaired.value, unpaired.group)
    assert len(table) == 6
    assert table.method.eq("wilcoxon").all()
    assert not table.paired.any()
    assert table.correction.eq("none").all()
    np.testing.assert_array_equal(table.p_adj, table.p_value)
    assert list(table.columns) == [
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
    expected_pairs = [
        ("ctrl", "low"),
        ("ctrl", "mid"),
        ("ctrl", "high"),
        ("low", "mid"),
        ("low", "high"),
        ("mid", "high"),
    ]
    assert [tuple(pair) for pair in zip(table.group1, table.group2)] == expected_pairs


def test_order_and_explicit_comparisons_preserve_requested_sequence():
    unpaired, _ = _inputs()
    order = ["high", "ctrl", "mid", "low"]
    selected = [("high", "ctrl"), ("low", "mid"), ("ctrl", "mid")]
    table = bs.tl.pairwise_groups(
        unpaired.value, unpaired.group, comparisons=selected, order=order, method="t"
    )
    assert [tuple(pair) for pair in zip(table.group1, table.group2)] == selected
    full = bs.tl.pairwise_groups(unpaired.value, unpaired.group, order=order, method="t")
    assert [tuple(pair) for pair in zip(full.group1, full.group2)] == [
        ("high", "ctrl"),
        ("high", "mid"),
        ("high", "low"),
        ("ctrl", "mid"),
        ("ctrl", "low"),
        ("mid", "low"),
    ]
    lookup = {}
    for row in full.itertuples():
        lookup[(row.group1, row.group2)] = row.p_value
        lookup[(row.group2, row.group1)] = row.p_value
    np.testing.assert_allclose(
        table.p_value, [lookup[(first, second)] for first, second in selected]
    )


def test_comparison_and_order_validation():
    values = [1, 2, 3, 4, 5, 6]
    groups = ["a", "a", "b", "b", "c", "c"]
    with pytest.raises(ValueError, match="Duplicate comparison"):
        bs.tl.pairwise_groups(values, groups, comparisons=[("a", "b"), ("a", "b")])
    with pytest.raises(ValueError, match="different groups"):
        bs.tl.pairwise_groups(values, groups, comparisons=[("a", "a")])
    with pytest.raises(ValueError, match="unknown group"):
        bs.tl.pairwise_groups(values, groups, comparisons=[("a", "z")])
    with pytest.raises(ValueError, match="duplicate group"):
        bs.tl.pairwise_groups(values, groups, order=["a", "b", "b", "c"])
    with pytest.raises(ValueError, match="every observed group"):
        bs.tl.pairwise_groups(values, groups, order=["a", "b"])
    with pytest.raises(ValueError, match="At least two groups"):
        bs.tl.pairwise_groups([1, 2, 3], ["a", "a", "a"])


def test_test_two_groups_validation_and_paired_alignment():
    with pytest.raises(ValueError, match="at least two finite"):
        bs.tl.test_two_groups([1, np.nan], [2, 3])
    with pytest.raises(ValueError, match="equal numbers"):
        bs.tl.test_two_groups([1, 2, 3], [4, 5], paired=True)
    with pytest.raises(ValueError, match="zero variance"):
        bs.tl.test_two_groups([1, 1], [1, 1], method="t")
    with pytest.raises(ValueError, match="identical and nonzero"):
        bs.tl.test_two_groups([2, 3, 4], [1, 2, 3], method="t", paired=True)
    with pytest.raises(ValueError, match="method"):
        bs.tl.test_two_groups([1, 2], [3, 4], method="anova")
    with pytest.raises(ValueError, match="alternative"):
        bs.tl.test_two_groups([1, 2], [3, 4], alternative="two.sided")
    all_zero = bs.tl.test_two_groups([1, 2, 3], [1, 2, 3], paired=True)
    assert all_zero["statistic"] == 0 and all_zero["p_value"] == 1
    assert all_zero["effect_size"] == 0


def test_effect_sizes_follow_direction():
    large = bs.tl.test_two_groups([10, 11, 12, 13], [1, 2, 3, 4])
    assert large["p_value"] < 0.05
    assert large["effect_size"] == pytest.approx(1.0)
    assert large["effect_size_type"] == "cliffs_delta"
    reversed_result = bs.tl.test_two_groups([1, 2, 3, 4], [10, 11, 12, 13])
    assert reversed_result["effect_size"] == pytest.approx(-1.0)
    paired = bs.tl.test_two_groups([5, 6, 7, 8, 9, 10], [4, 4, 6, 7, 8, 9], paired=True)
    assert paired["effect_size_type"] == "matched_rank_biserial"
    assert paired["p_value"] < 0.05
    cohen = bs.tl.test_two_groups([10, 11, 12, 13], [1, 2, 3, 4], method="t")
    assert cohen["effect_size_type"] == "cohens_d"
    cohen_dz = bs.tl.test_two_groups(
        [5, 6, 7, 8, 9, 10], [4, 4, 6, 7, 8, 9], method="t", paired=True
    )
    assert cohen_dz["effect_size_type"] == "cohens_dz"


def test_stars_and_label_formatting():
    assert bs.tl.significance_stars(0.00001) == "****"
    assert bs.tl.significance_stars(0.0005) == "***"
    assert bs.tl.significance_stars(0.005) == "**"
    assert bs.tl.significance_stars(0.04) == "*"
    assert bs.tl.significance_stars(0.05) == "ns"
    assert bs.tl.significance_stars(np.nan) == "NA"
    assert bs.tl.format_p_value(0.0324) == "p = 0.0324 *"
    assert bs.tl.format_p_value(0.0324, style="p") == "p = 0.0324"
    assert bs.tl.format_p_value(0.0324, style="star") == "*"
    assert bs.tl.format_p_value(0.452, style="p_star") == "p = 0.452 ns"
    assert bs.tl.format_p_value(1.2e-5) == "p = 1.20e-05 ****"
    assert bs.tl.format_p_value(np.nan, style="star") == "NA"


def test_adjust_pvalues_preserves_missing_entries():
    adjusted = bs.tl.adjust_pvalues([0.01, np.nan, 0.04], "holm")
    assert adjusted[1] != adjusted[1]
    np.testing.assert_allclose(adjusted[[0, 2]], [0.02, 0.04])
    np.testing.assert_allclose(bs.tl.adjust_pvalues([0.01, 0.04], "bonferroni"), [0.02, 0.08])
    with pytest.raises(ValueError, match="correction"):
        bs.tl.adjust_pvalues([0.1], "tukey")


def test_pairwise_tests_records_table_and_roundtrip(tmp_path):
    a = bs.datasets.toy_microarray()
    table = bs.tl.pairwise_tests(a, gene=a.var_names[0], groupby="condition", layer=None)
    entry = a.uns["bulkscope"][f"pairwise_{a.var_names[0]}"]
    assert entry["parameters"]["method"] == "wilcoxon"
    assert entry["parameters"]["correction"] == "none"
    assert entry["parameters"]["comparisons"] == [["control", "treated"]]
    pd.testing.assert_frame_equal(bs.get.result(a, f"pairwise_{a.var_names[0]}"), table)
    bs.io.write(a, tmp_path / "stats.h5ad")
    assert len(table) == 1 and table.paired.eq(False).all()


def test_boxplot_draws_all_pairs_and_labels_both_p_and_stars():
    plt = pytest.importorskip("matplotlib.pyplot")
    unpaired, _ = _inputs()
    ax = bs.pl.boxplot(unpaired.value, unpaired.group)
    table = bs.tl.pairwise_groups(unpaired.value, unpaired.group)
    assert len(ax.texts) == 6
    assert [text.get_text() for text in ax.texts] == [bs.tl.format_p_value(p) for p in table.p_adj]
    assert all("p = " in text.get_text() for text in ax.texts)
    labels = [tick.get_text() for tick in ax.get_xticklabels()]
    assert labels == ["ctrl", "low", "mid", "high"]
    import io

    ax.figure.savefig(io.BytesIO(), format="png")
    plt.close(ax.figure)


def test_boxplot_selected_comparisons_order_and_single_bracket():
    plt = pytest.importorskip("matplotlib.pyplot")
    unpaired, _ = _inputs()
    comparisons = [("high", "ctrl"), ("low", "mid")]
    order = ["ctrl", "low", "mid", "high"]
    ax = bs.pl.boxplot(
        unpaired.value,
        unpaired.group,
        comparisons=comparisons,
        order=order,
        correction="holm",
        label_format="star",
    )
    table = bs.tl.pairwise_groups(
        unpaired.value, unpaired.group, comparisons=comparisons, order=order, correction="holm"
    )
    assert [text.get_text() for text in ax.texts] == table.stars.tolist()
    assert [tick.get_text() for tick in ax.get_xticklabels()] == order

    paired_only = bs.pl.boxplot(
        [1, 2, 3, 10, 11, 12], ["a", "a", "a", "b", "b", "b"], test="t", label_format="p"
    )
    assert len(paired_only.texts) == 1
    assert paired_only.texts[0].get_text().startswith("p = ")
    no_stats = bs.pl.boxplot([1, 2, 3, 10, 11, 12], ["a", "a", "a", "b", "b", "b"], test=None)
    assert not no_stats.texts
    plt.close(ax.figure)
    plt.close(paired_only.figure)
    plt.close(no_stats.figure)


def test_gene_expression_annotates_two_and_multi_group(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    a = bs.datasets.toy_microarray()
    gene = a.var_names[0]
    ax = bs.pl.gene_expression(a, gene=gene, groupby="condition", layer=None)
    values = bs.get.expression(a, layer=None)[gene]
    expected = bs.tl.test_two_groups(
        values[a.obs.condition.eq("control")], values[a.obs.condition.eq("treated")]
    )
    assert len(ax.texts) == 1
    assert ax.texts[0].get_text() == bs.tl.format_p_value(expected["p_value"])
    assert ax.get_title() == str(gene)

    a.obs["stage"] = np.tile(["early", "mid", "late"], 4)
    multi = bs.pl.gene_expression(
        a,
        gene=gene,
        groupby="stage",
        layer=None,
        order=["late", "early", "mid"],
        paired=True,
        correction="bh",
        comparisons=[("late", "early"), ("early", "mid")],
    )
    assert len(multi.texts) == 2
    assert [tick.get_text() for tick in multi.get_xticklabels()] == ["late", "early", "mid"]
    assert all(text.get_text().startswith("p = ") for text in multi.texts)
    multi.figure.savefig(tmp_path / "multi.png")
    assert (tmp_path / "multi.png").stat().st_size > 1000
    plt.close(ax.figure)
    plt.close(multi.figure)
    with pytest.raises(KeyError, match="var_names"):
        bs.pl.gene_expression(a, gene="not_a_gene", groupby="condition", layer=None)
    with pytest.raises(KeyError, match="obs"):
        bs.pl.gene_expression(a, gene=gene, groupby="missing", layer=None)
