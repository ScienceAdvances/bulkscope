import numpy as np
import pandas as pd
import pytest
from scipy.stats import hypergeom

import bulkscope as bs


@pytest.fixture
def functional():
    pytest.importorskip("rpy2")
    pytest.importorskip("gseapy")
    a = bs.datasets.toy_microarray()
    m = bs.tl.fit(a, design="~condition", method="limma", input_type="log_expression", layer=None)
    bs.tl.contrast(m, contrast=("condition", "treated", "control"))
    return a


@pytest.mark.integration
def test_ora_uses_tested_background(functional, tmp_path):
    a = functional
    table = bs.get.result(a)
    table.loc[100:, "status"] = "prefiltered"
    a.uns["bulkscope"]["de"]["table"] = table
    sets = {"up": list(a.var_names[:15]), "outside": list(a.var_names[180:])}
    result = bs.tl.ora(a, gene_sets=sets, resource_version="fixture-v1", direction="up")
    params = a.uns["bulkscope"]["ora"]["parameters"]
    assert len(params["background"]) == 100
    selected = set(params["selected_genes"])
    expected = hypergeom.sf(len(selected & set(sets["up"])) - 1, 100, 15, len(selected))
    np.testing.assert_allclose(result.loc[result.Term.eq("up"), "P-value"], expected, rtol=1e-12)
    bs.io.write(a, tmp_path / "ora.h5ad")


@pytest.mark.integration
def test_gsea_direction_full_ranks_profiles_and_reproducibility(functional, tmp_path):
    a = functional
    sets = {"up": list(a.var_names[:15]), "down": list(a.var_names[15:30])}
    options = {"min_size": 5, "permutation_num": 50}
    first = bs.tl.gsea(
        a, gene_sets=sets, resource_version="fixture", seed=42, backend_options=options
    )
    second = bs.tl.gsea(
        a,
        gene_sets=sets,
        resource_version="fixture",
        seed=42,
        key_added="gsea2",
        backend_options=options,
    )
    pd.testing.assert_frame_equal(first, second)
    assert first.set_index("Term").loc["up", "NES"] > 0
    assert first.set_index("Term").loc["down", "NES"] < 0
    assert len(a.uns["bulkscope"]["gsea"]["parameters"]["ranked_gene_ids"]) == 200
    assert (first.Lead_genes.str.len() > 0).all()
    loaded = bs.io.read_h5ad(bs.io.write(a, tmp_path / "gsea.h5ad"))
    assert len(loaded.uns["bulkscope"]["gsea"]["profiles"]) == 2


@pytest.mark.integration
@pytest.mark.parametrize("method", ["ssgsea", "gsva"])
def test_sample_scores_and_h5ad(functional, method, tmp_path):
    a = functional
    sets = {"up": list(a.var_names[:15]), "down": list(a.var_names[15:30])}
    original = a.X.copy()
    bs.tl.score_gene_sets(
        a,
        gene_sets=sets,
        resource_version="fixture",
        method=method,
        layer=None,
        input_type="log_expression",
        backend_options={"min_size": 5},
    )
    scores = a.obsm[f"score_{method}"]
    assert scores.shape == (12, 2)
    assert (
        scores.loc[a.obs.condition.eq("treated"), "up"].mean()
        > scores.loc[a.obs.condition.eq("control"), "up"].mean()
    )
    np.testing.assert_array_equal(a.X, original)
    bs.io.write(a, tmp_path / f"{method}.h5ad")


@pytest.mark.integration
def test_activity_signed_targets_and_source_preservation(functional, tmp_path):
    pytest.importorskip("decoupler")
    a = functional
    net = pd.DataFrame(
        {
            "source": ["positive"] * 15 + ["negative"] * 15,
            "target": list(a.var_names[:15]) * 2,
            "weight": [1.0] * 15 + [-1.0] * 15,
        }
    )
    shape = a.shape
    bs.tl.activity(a, net, resource_version="fixture", layer=None, input_type="log_expression")
    scores = a.obsm["activity_ulm"]
    np.testing.assert_allclose(scores.positive, -scores.negative, atol=1e-6)
    assert a.shape == shape
    bs.io.write(a, tmp_path / "activity.h5ad")


@pytest.mark.integration
def test_plots_report_and_mapping_validation(functional, tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    a = functional
    sets = {"up": list(a.var_names[:15])}
    bs.tl.ora(a, gene_sets=sets, resource_version="fixture", direction="up")
    bs.tl.gsea(
        a,
        gene_sets=sets,
        resource_version="fixture",
        backend_options={"min_size": 5, "permutation_num": 30},
    )
    bs.pp.qc(a, layer=None, input_type="log_expression")
    bs.tl.pca(a, layer=None, input_type="log_expression", n_components=2)
    bs.tl.sample_correlation(a, layer=None, input_type="log_expression")
    classic = bs.pl.gsea(a, term="up")
    profile = a.uns["bulkscope"]["gsea"]["profiles"]["set_0"]
    strip = classic.figure.axes[1]
    np.testing.assert_allclose(classic.lines[1].get_ydata(), profile["running_score"])
    np.testing.assert_array_equal(
        [segment[0, 0] for segment in strip.collections[0].get_segments()], profile["hits"] + 1
    )
    assert strip.get_xlabel() == "Gene rank"
    axes = [
        bs.pl.volcano(a),
        bs.pl.ma(a),
        bs.pl.embedding(a, color="condition"),
        bs.pl.heatmap(
            a, genes=list(a.var_names[:5]), layer=None, zscore=True, cluster_samples=True
        ),
        bs.pl.correlation(a),
        bs.pl.gene_expression(a, gene=a.var_names[0], groupby="condition", layer=None),
        bs.pl.enrichment(a),
        classic,
        bs.pl.gsea_bubbleplot(a),
    ]
    for i, ax in enumerate(axes):
        ax.figure.savefig(tmp_path / f"plot_{i}.png")
        assert (tmp_path / f"plot_{i}.png").stat().st_size > 1000
        plt.close(ax.figure)
    fig = bs.pl.qc(a)
    fig.savefig(tmp_path / "qc.png")
    plt.close(fig)
    path = bs.io.report(a, tmp_path / "report.html", title="<escaped title>")
    assert "&lt;escaped title&gt;" in path.read_text()
    assert (tmp_path / "report_tables" / "provenance.json").is_file()
    a.var["symbol"] = ["duplicate"] * a.n_vars
    with pytest.raises(ValueError, match="duplicate"):
        bs.tl.gsea(a, gene_sets=sets, resource_version="fixture", gene_id_col="symbol")


def test_gsea_dotplot_maps_nes_and_fdr_and_wraps_labels():
    plt = pytest.importorskip("matplotlib.pyplot")
    adata = bs.datasets.toy_microarray()
    adata.uns["bulkscope"]["hallmark"] = {
        "table": pd.DataFrame(
            {
                "Term": ["HALLMARK_LONG_PATHWAY_NAME", "Short", "Another", "Excluded"],
                "NES": [-2.1, 1.7, 1.1, -3.0],
                "FDR q-val": [0.0, 0.01, 0.1, 0.2],
            }
        )
    }
    ax = bs.pl.gsea_dotplot(adata, key="hallmark", top_n=3, wrap_width=10)
    points = ax.collections[0]
    np.testing.assert_allclose(points.get_offsets()[:, 0], [1.1, 1.7, -2.1])
    np.testing.assert_allclose(points.get_array(), [1, 2, 3])
    assert np.all(np.diff(points.get_sizes()) > 0)
    assert [tick.get_text() for tick in ax.get_yticklabels()] == [
        "Another",
        "Short",
        "HALLMARK_\nLONG_PATHWAY_NAME",
    ]
    assert ax.get_xlabel() == "NES"
    ax.figure.canvas.draw()
    plt.close(ax.figure)


def test_gsea_bubbleplot_maps_p_value_and_leading_edge_count():
    plt = pytest.importorskip("matplotlib.pyplot")
    adata = bs.datasets.toy_microarray()
    adata.uns["bulkscope"]["gsea"] = {
        "table": pd.DataFrame(
            {
                "Term": ["Negative", "Positive", "Larger p", "Zero hits", "Invalid NES"],
                "NES": ["-2.5", "1.7", "1.9", "2.9", None],
                "NOM p-val": ["0", "0", "0.02", "0", "0"],
                "FDR q-val": [0.9, 0.8, 0.01, 0, 0],
                "Tag %": ["4/100", "1/10", None, "0/10", "3/10"],
                "Lead_genes": [None, "a", "a;b; c;", "", None],
            }
        )
    }
    ax = bs.pl.gsea_bubbleplot(adata, top_n=3)
    points = ax.collections[0]
    np.testing.assert_allclose(points.get_offsets()[:, 0], [-2.5, 1.7, 1.9])
    np.testing.assert_allclose(points.get_array(), [0, 0, 0.02])
    assert points.get_sizes()[0] > points.get_sizes()[2] > points.get_sizes()[1]
    assert [label.get_text() for label in ax.get_legend().get_texts()] == ["1", "3", "4"]
    assert ax.yaxis_inverted()
    ax.figure.canvas.draw()
    plt.close(ax.figure)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("method", "kwargs", "key"),
    [
        ("ora", {}, "ora"),
        ("gsea", {"backend_options": {"min_size": 5, "permutation_num": 15}}, "gsea"),
        (
            "score_gene_sets",
            {"layer": None, "input_type": "log_expression", "backend_options": {"min_size": 5}},
            "score_ssgsea",
        ),
    ],
)
def test_named_enrichr_library(functional, monkeypatch, method, kwargs, key):
    import gseapy

    sets = {"up": list(functional.var_names[:15])}
    calls = []

    def get_library(*, name, organism, max_size):
        calls.append((name, organism, max_size))
        return sets

    monkeypatch.setattr(gseapy, "get_library", get_library)
    name = "KEGG_2019_Mouse"
    run = getattr(bs.tl, method)
    run(functional, gene_sets=name, organism="Mouse", **kwargs)
    assert len(calls) == 1
    assert calls[0][:2] == (name, "Mouse")
    assert calls[0][2] > 2000

    online = functional.uns["bulkscope"][key]["parameters"]
    assert online["resource_version"] == f"Enrichr:Mouse:{name}"
    assert online["enrichr_library"] == name
    assert online["enrichr_organism"] == "Mouse"

    run(functional, gene_sets=sets, resource_version="fixture", **kwargs)
    local = functional.uns["bulkscope"][key]["parameters"]
    assert local["resource_sha256"] == online["resource_sha256"]
    assert len(calls) == 1


def test_gene_set_input_validation():
    from bulkscope._enrichment import read_gene_sets

    with pytest.raises(TypeError, match="iterable"):
        read_gene_sets({"bad": "one-string"})
    with pytest.raises(ValueError, match="Nonempty"):
        read_gene_sets({"bad": []})


@pytest.mark.integration
def test_empty_ora_is_serializable(functional, tmp_path):
    table = bs.tl.ora(
        functional, gene_sets={"outside": ["not_in_expression"]}, resource_version="fixture"
    )
    assert table.empty
    bs.io.write(functional, tmp_path / "empty.h5ad")


def test_cluster_lineplot_preserves_saved_profiles_and_group_order(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    samples = ["s0", "s1", "s2", "s3", "s4", "s5"]
    expression = pd.DataFrame(
        [[6, 8, 1, 3], [1, 3, 6, 8], [3, 5, 3, 5], [8, 10, 3, 5], [3, 5, 8, 10], [5, 7, 5, 7]],
        index=samples,
        columns=["up1", "up2", "down1", "down2"],
    )
    obs = pd.DataFrame({"time": ["late", "early", "mid"] * 2}, index=samples)
    a = bs.io.from_frames(expression, obs, input_type="log_expression")
    order = ["early", "mid", "late"]
    assignments = bs.tl.cluster_genes(a, layer=None, groupby="time", order=order, n_clusters=2)
    assert {frozenset(group.gene) for _, group in assignments.groupby("cluster")} == {
        frozenset(["up1", "up2"]),
        frozenset(["down1", "down2"]),
    }
    with pytest.raises(ValueError, match="every observed"):
        bs.tl.cluster_genes(a, layer=None, groupby="time", order=["mid", "late"], n_clusters=2)
    a = bs.io.read_h5ad(bs.io.write(a, tmp_path / "clusters.h5ad"))
    lines = bs.pl.cluster(a, ncols=2)
    matrix = a.uns["bulkscope"]["gene_clusters"]["profiles"]
    means = expression.groupby(obs.time).mean().loc[order, assignments.gene].to_numpy().T
    np.testing.assert_allclose(
        matrix, (means - means.mean(axis=1, keepdims=True)) / means.std(axis=1, keepdims=True)
    )
    for ax, cluster in zip(lines.axes, assignments.cluster.unique(), strict=True):
        expected = matrix[assignments.cluster.eq(cluster)]
        np.testing.assert_allclose(ax.lines[0].get_ydata(), np.median(expected, axis=0))
        assert [label.get_text() for label in ax.get_xticklabels()] == order
    lines.canvas.draw()
    plt.close(lines)


@pytest.mark.integration
def test_complex_heatmap_keeps_clusters_and_aligns_median_panels():
    pytest.importorskip("PyComplexHeatmap")
    plt = pytest.importorskip("matplotlib.pyplot")
    expr = pd.DataFrame(
        {"early": [1, 1.2, 5], "mid": [2, 2.1, 3], "late": [4, 4.1, 1]},
        index=["up1", "up2", "down"],
    ).T
    a = bs.io.from_frames(expr, pd.DataFrame(index=expr.index), input_type="log_expression")
    assignments = bs.tl.cluster_genes(a, layer=None, n_clusters=2, zscore=False)
    fig = bs.pl.cluster_heatmap(a)
    fig.canvas.draw()

    # The connector panel carries one inset median and one connector per saved group.
    panel = next(ax for ax in fig.axes if len(ax.child_axes) == 2)
    assert len(panel.patches) == 2
    for trace, (_, group) in zip(
        panel.child_axes, assignments.groupby("cluster", sort=False), strict=True
    ):
        np.testing.assert_allclose(trace.lines[0].get_ydata(), expr[group.gene].median(axis=1))
    assert panel.child_axes[0].get_ylim() == panel.child_axes[1].get_ylim()
    stage_labels = {
        text.get_text() for ax in fig.axes for text in ax.texts if text.get_text() in expr.index
    }
    assert stage_labels == set(expr.index)
    standalone = bs.pl.cluster_heatmap(a, show_trend=False)
    standalone.canvas.draw()
    assert not any(len(ax.child_axes) == 2 for ax in standalone.axes)
    plt.close(fig)
    plt.close(standalone)


@pytest.mark.integration
@pytest.mark.parametrize("method", ["kmeans", "mfuzz"])
def test_r_gene_clustering_partitions_and_provenance(method, tmp_path):
    pytest.importorskip("rpy2")
    from rpy2 import robjects as ro

    if method == "mfuzz" and not ro.r["requireNamespace"]("Mfuzz", quietly=True)[0]:
        pytest.skip("Bioconductor Mfuzz is an optional dependency.")
    plt = pytest.importorskip("matplotlib.pyplot")
    expression = pd.DataFrame(
        {
            "up1": [1, 2, 4, 5],
            "up2": [1, 2, 3, 5],
            "up3": [1, 3, 4, 5],
            "down1": [6, 4, 2, 1],
            "down2": [5, 4, 2, 1],
            "down3": [5, 3, 2, 1],
        },
        index=["early", "mid1", "mid2", "late"],
    )
    a = bs.io.from_frames(
        expression, pd.DataFrame(index=expression.index), input_type="log_expression"
    )
    opts = {"m": 1.5} if method == "mfuzz" else {}
    ro.r["set.seed"](123)
    initial_rng = np.array(ro.globalenv[".Random.seed"], dtype=int)
    first = bs.tl.cluster_genes(a, layer=None, method=method, n_clusters=2, seed=42, **opts)
    np.testing.assert_array_equal(ro.globalenv[".Random.seed"], initial_rng)
    repeated = bs.tl.cluster_genes(a, layer=None, method=method, n_clusters=2, seed=42, **opts)
    pd.testing.assert_frame_equal(first, repeated)
    assert {frozenset(group.gene) for _, group in first.groupby("cluster")} == {
        frozenset(["up1", "up2", "up3"]),
        frozenset(["down1", "down2", "down3"]),
    }

    a = bs.io.read_h5ad(bs.io.write(a, tmp_path / f"{method}.h5ad"))
    result = bs.get.result(a, "gene_clusters")
    entry = a.uns["bulkscope"]["gene_clusters"]
    assert entry["backend"] == "rpy2"
    assert entry["parameters"]["method"] == method
    if method == "mfuzz":
        weights = entry["membership"]
        assert entry["parameters"]["m"] == 1.5
        assert weights.index.tolist() == result.gene.tolist()
        assert weights.columns.tolist() == ["C1", "C2"]
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        np.testing.assert_allclose(weights.max(axis=1), result.membership)
        np.testing.assert_array_equal(weights.to_numpy().argmax(axis=1) + 1, result.cluster)
        bs.tl.cluster_genes(a, layer=None, method="mfuzz", n_clusters=2, seed=42, key_added="auto")
        assert a.uns["bulkscope"]["auto"]["parameters"]["m"] > 1
        single = bs.tl.cluster_genes(
            a, layer=None, method="mfuzz", n_clusters=1, m=1.5, key_added="single"
        )
        assert single.cluster.eq(1).all()
        assert single.membership.eq(1).all()

    fig = bs.pl.cluster(a)
    fig.canvas.draw()
    plt.close(fig)
