import numpy as np
import pandas as pd
import pytest

import bulkscope as bs


@pytest.fixture
def dataset():
    rng = np.random.default_rng(7)
    genes = [f"G{i:03d}" for i in range(120)]
    samples = [f"S{i:02d}" for i in range(12)]
    obs = pd.DataFrame(
        {
            "group": ["ctrl"] * 4 + ["low"] * 4 + ["high"] * 4,
            "batch": ["b1", "b2", "b1", "b2"] * 3,
        },
        index=samples,
    )
    x = rng.normal(size=(12, 120))
    x[4:8, :15] += 1.5
    x[8:12, :15] += 3.0
    a = bs.io.from_frames(
        pd.DataFrame(x, index=samples, columns=genes), obs, input_type="log_expression"
    )
    scores = rng.normal(size=120)
    scores[:15] += 5.0
    p_value = np.where(np.arange(120) < 15, 1e-4, 0.4)
    table = pd.DataFrame(
        {
            "gene": genes,
            "log2_fold_change": scores / 2,
            "statistic": scores,
            "p_value": p_value,
            "adj_p_value": p_value,
            "status": "tested",
            "method": "fixture",
            "contrast": "high vs ctrl",
            "mean_expression": rng.uniform(1.0, 10.0, 120),
            "mean_expression_type": "log_expression",
        }
    )
    a.uns["bulkscope"]["de"] = {
        "parameters": {"method": "fixture"},
        "backend": "fixture",
        "backend_version": "0",
        "schema_version": "1",
        "table": table,
    }
    bs.tl.pca(a, layer=None, input_type="log_expression", n_components=3)
    bs.tl.sample_correlation(a, layer=None, input_type="log_expression")
    bs.pp.qc(a, layer=None, input_type="log_expression")
    return a, genes


def test_theme_api_switches_and_restores(dataset):
    pytest.importorskip("matplotlib.pyplot")
    a, _ = dataset
    original = bs.pl.get_theme()
    assert original["palette"][0] == "#0072B2"
    try:
        updated = bs.pl.set_theme(up_color="#123456", tick_size=8.0)
        assert updated["up_color"] == "#123456"
        ax = bs.pl.volcano(a)
        up_colors = {
            tuple(np.round(collection.get_facecolor()[0][:3], 4))
            for collection in ax.collections
            if collection.get_label().startswith("Up")
        }
        import matplotlib.colors as mcolors

        assert tuple(np.round(mcolors.to_rgba("#123456")[:3], 4)) in up_colors
        with bs.pl.use_theme(sequential=("#FFFFFF", "#000000")):
            cmap = bs.pl.sequential_cmap()
            np.testing.assert_allclose(cmap(1.0)[:3], [0, 0, 0])
        assert bs.pl.sequential_cmap()(1.0)[:3] != (0, 0, 0)
        with pytest.raises(KeyError, match="Unknown theme"):
            bs.pl.set_theme(unknown_option=1)
        with pytest.raises(ValueError, match="palette"):
            bs.pl.set_theme(palette=[])
        assert bs.pl.color_cycle(2) == ["#0072B2", "#D55E00"]
        assert bs.pl.color_cycle(2, palette=["#111111"]) == ["#111111", "#111111"]
    finally:
        restored = bs.pl.reset_theme()
    assert restored == original


def test_volcano_and_ma_style_counts_and_labels(dataset, tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    a, _ = dataset
    ax = bs.pl.volcano(a, lfc_threshold=0.5, label_top=3)
    labels = [text.get_text() for text in ax.texts]
    assert len(labels) == 3
    legend_labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert any(label.startswith("Up (") for label in legend_labels)
    assert any(label.startswith("NS (") for label in legend_labels)
    assert ax.get_xlabel() == "Log2 fold change"
    ax.figure.savefig(tmp_path / "volcano.png")
    plt.close(ax.figure)

    ma = bs.pl.ma(a, lfc_threshold=0.5)
    assert len(ma.collections) == 3
    legend_labels = [text.get_text() for text in ma.get_legend().get_texts()]
    assert any(label.startswith("Up (") for label in legend_labels)
    assert any(label.startswith("Down (") for label in legend_labels)
    ma.figure.savefig(tmp_path / "ma.png")
    plt.close(ma.figure)
    assert (tmp_path / "volcano.png").stat().st_size > 1000
    assert (tmp_path / "ma.png").stat().st_size > 1000


def test_embedding_heatmap_correlation_qc_are_styled(dataset, tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    a, genes = dataset
    categorical = bs.pl.embedding(a, color="group")
    assert categorical.get_legend().get_title().get_text() == "group"
    assert len(categorical.collections) == 3
    numeric = bs.pl.embedding(a, color="expression_median")
    assert len(numeric.figure.axes) == 2
    heat = bs.pl.heatmap(a, genes=genes[:6], layer=None, zscore=True, cluster_samples=True)
    assert len(heat.get_xticklabels()) == 12
    assert min(heat.images[0].get_clim()) == -2.5 and max(heat.images[0].get_clim()) == 2.5
    corr = bs.pl.correlation(a)
    assert corr.get_ylabel() == ""
    assert len(corr.figure.axes) == 2
    qc_fig = bs.pl.qc(a)
    assert len(qc_fig.axes) == 2
    for name, obj in [
        ("embedding", categorical),
        ("heatmap", heat),
        ("correlation", corr),
    ]:
        obj.figure.savefig(tmp_path / f"{name}.png")
        assert (tmp_path / f"{name}.png").stat().st_size > 1000
    qc_fig.savefig(tmp_path / "qc.png")
    assert (tmp_path / "qc.png").stat().st_size > 1000
    for figure in (categorical.figure, numeric.figure, heat.figure, corr.figure, qc_fig):
        plt.close(figure)


def test_enrichment_dot_and_bar_from_dataframe_and_anndata(dataset, tmp_path):
    pytest.importorskip("gseapy")
    plt = pytest.importorskip("matplotlib.pyplot")
    a, genes = dataset
    sets = {"alpha": genes[:10], "beta": genes[5:20], "gamma": genes[15:30]}
    bs.tl.ora(a, gene_sets=sets, resource_version="fixture-v1", direction="up")
    dot = bs.pl.enrichment(a, top_n=3, wrap_width=6)
    points = dot.collections[0]
    table = a.uns["bulkscope"]["ora"]["table"].sort_values("Adjusted P-value").head(3).iloc[::-1]
    np.testing.assert_allclose(points.get_offsets()[:, 0], table.GeneRatio.to_numpy())
    expected_order = np.argsort(np.argsort(table.Count.to_numpy()))
    sizes = points.get_sizes()
    assert np.all(np.diff(sizes[expected_order]) >= 0)
    labels = [tick.get_text() for tick in dot.get_yticklabels()]
    assert all(len(label.split("\n")) <= 2 for label in labels)
    assert dot.get_xlabel() == "GeneRatio"
    assert len(dot.figure.axes) == 2
    assert dot.get_legend() is not None
    dot.figure.savefig(tmp_path / "enrich_dot.png")
    plt.close(dot.figure)

    frame = bs.tl.ora(genes[:12], universe=genes, gene_sets=sets, resource_version="fixture-v1")
    bar = bs.pl.enrichment(frame, kind="bar", top_n=2)
    assert len(bar.patches) == 2
    assert len(bar.texts) == 2
    assert bar.get_xlabel() == "−log10 adjusted p-value"
    bar.figure.savefig(tmp_path / "enrich_bar.png")
    plt.close(bar.figure)

    legacy = pd.DataFrame({"Term": ["T1", "T2"], "Adjusted P-value": [0.01, 0.04]})
    legacy_ax = bs.pl.enrichment(legacy, top_n=2)
    assert legacy_ax.get_xlabel() == "−log10 adjusted p-value"
    assert len(legacy_ax.collections) == 1
    legacy_ax.figure.savefig(tmp_path / "legacy.png")
    plt.close(legacy_ax.figure)

    empty = bs.pl.enrichment(
        bs.tl.ora(["missing"], universe=genes, gene_sets=sets, resource_version="v1")
    )
    assert any("No enrichment results" in text.get_text() for text in empty.texts)
    plt.close(empty.figure)


def test_gsea_plots_ridge_and_running_score_details(dataset, tmp_path):
    pytest.importorskip("gseapy")
    plt = pytest.importorskip("matplotlib.pyplot")
    a, genes = dataset
    sets = {"alpha": genes[:10], "beta": genes[5:20], "gamma": genes[15:30]}
    bs.tl.gsea(
        a,
        gene_sets=sets,
        resource_version="fixture-v1",
        seed=42,
        min_size=5,
        max_size=50,
        backend_options={"permutation_num": 50},
    )
    dot = bs.pl.gsea_dotplot(a, top_n=3, wrap_width=5)
    assert dot.get_xlabel() == "NES"
    assert len(dot.get_yticklabels()) == 3

    running = bs.pl.gsea(a, term="alpha")
    assert any("NES = " in text.get_text() for text in running.texts)
    assert running.figure.axes[1].get_xlabel() == "Gene rank"
    running.figure.savefig(tmp_path / "running.png")
    plt.close(running.figure)

    ridge = bs.pl.gsea_ridge(a, top_n=3, wrap_width=6)
    assert len(ridge.collections) == 3
    assert len(ridge.get_yticklabels()) == 3
    assert ridge.get_xlabel() == "Running enrichment score"
    assert ridge.get_legend() is not None
    ridge.figure.savefig(tmp_path / "ridge.png")
    plt.close(ridge.figure)

    profiles = a.uns["bulkscope"]["gsea"]["profiles"]
    ax_explicit = bs.pl.gsea_ridge(profiles, terms=["beta", "alpha"], wrap_width=None)
    labels = [tick.get_text() for tick in ax_explicit.get_yticklabels()]
    assert set(labels) == {"beta", "alpha"}
    plt.close(ax_explicit.figure)
    with pytest.raises(KeyError, match="No enrichment profile"):
        bs.pl.gsea_ridge(profiles, terms=["missing"])
    plt.close(dot.figure)


def test_activity_heatmap_samples_groups_and_annotation(dataset, tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    a, _ = dataset
    rng = np.random.default_rng(3)
    terms = ["NFKB", "HIF1A", "STAT3", "TP53", "MYC"]
    values = pd.DataFrame(rng.normal(size=(12, 5)), index=a.obs_names, columns=terms)
    values.loc[a.obs.group.eq("high"), "NFKB"] += 3.0
    a.obsm["activity_ulm"] = values
    raw = bs.pl.activity_heatmap(a, key="activity_ulm", standardize=False)
    assert raw.get_yticks().size == 12
    assert len(raw.texts) == 60
    raw.figure.savefig(tmp_path / "activity_raw.png")
    plt.close(raw.figure)

    grouped = bs.pl.activity_heatmap(
        a, key="activity_ulm", groupby="group", order=["ctrl", "low", "high"], standardize=True
    )
    assert [tick.get_text() for tick in grouped.get_yticklabels()] == ["ctrl", "low", "high"]
    assert len(grouped.texts) == 15
    cells = grouped.images[0].get_array()
    np.testing.assert_allclose(cells.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(cells.std(axis=0), 1.0, atol=1e-10)
    grouped.figure.savefig(tmp_path / "activity_grouped.png")
    plt.close(grouped.figure)
    with pytest.raises(KeyError, match="obsm"):
        bs.pl.activity_heatmap(a, key="missing")
