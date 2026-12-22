import numpy as np
import pandas as pd
import pytest
from scipy.stats import hypergeom

import bulkscope as bs


@pytest.fixture
def de_adata():
    pytest.importorskip("gseapy")
    rng = np.random.default_rng(7)
    genes = [f"G{i:03d}" for i in range(120)]
    samples = [f"S{i:02d}" for i in range(8)]
    x = rng.normal(size=(8, 120))
    obs = pd.DataFrame({"group": ["ctrl"] * 4 + ["trt"] * 4}, index=samples)
    a = bs.io.from_frames(
        pd.DataFrame(x, index=samples, columns=genes), obs, input_type="log_expression"
    )
    scores = rng.normal(size=120)
    scores[:12] += 4.0
    p_value = np.where(np.arange(120) < 12, 0.0001, 0.5)
    table = pd.DataFrame(
        {
            "gene": genes,
            "log2_fold_change": scores / 2,
            "statistic": scores,
            "p_value": p_value,
            "adj_p_value": p_value,
            "status": "tested",
            "method": "fixture",
            "contrast": "trt vs ctrl",
        }
    )
    a.uns["bulkscope"]["de"] = {
        "parameters": {"method": "fixture"},
        "backend": "fixture",
        "backend_version": "0",
        "schema_version": "1",
        "table": table,
    }
    return a, genes


def test_enrich_ora_columns_match_hypergeometric(de_adata):
    _, genes = de_adata
    sets = {"top": genes[:10], "mixed": genes[5:20], "small": genes[:2]}
    table = bs.tl.ora(genes[:12], universe=genes, gene_sets=sets, resource_version="fixture-v1")
    assert set(table.Term) == {"top", "mixed", "small"}
    for column in ("Count", "SetSize", "GeneRatio", "BgRatio", "Genes"):
        assert column in table.columns
    top = table.set_index("Term").loc["top"]
    assert top["Count"] == 10 and top["SetSize"] == 10
    assert top["GeneRatio"] == pytest.approx(10 / 12)
    assert top["BgRatio"] == pytest.approx(1.0)
    expected = hypergeom.sf(9, 120, 10, 12)
    assert top["P-value"] == pytest.approx(expected, rel=1e-10)
    mixed = table.set_index("Term").loc["mixed"]
    assert mixed["Count"] == 7 and mixed["SetSize"] == 15
    assert mixed["GeneRatio"] == pytest.approx(7 / 12)
    metadata = table.attrs["bulkscope"]
    assert metadata["resource_version"] == "fixture-v1"
    assert len(metadata["background"]) == 120
    assert metadata["n_selected"] == 12
    assert len(metadata["resource_sha256"]) == 64
    assert table.index.tolist() == list(range(len(table)))


def test_enrich_ora_size_filter_universe_and_empty(de_adata):
    _, genes = de_adata
    sets = {"big": genes[:10], "mixed": genes[5:20], "small": genes[:2]}
    table = bs.tl.ora(
        genes[:12],
        universe=genes,
        gene_sets=sets,
        resource_version="fixture-v1",
        min_size=8,
        max_size=12,
    )
    assert table.Term.tolist() == ["big"]
    assert table.attrs["bulkscope"]["n_sets_tested"] == 1
    outside = bs.tl.ora(
        genes[:5] + ["not_in_universe"],
        universe=genes,
        gene_sets={"big": genes[:10]},
        resource_version="fixture-v1",
    )
    assert outside.attrs["bulkscope"]["genes_outside_universe"] == 1
    assert outside.attrs["bulkscope"]["selected_genes"] == genes[:5]
    empty = bs.tl.ora(["not_in_universe"], universe=genes, gene_sets=sets, resource_version="v1")
    assert empty.empty and "GeneRatio" in empty.columns
    with pytest.raises(TypeError, match="iterable"):
        bs.tl.ora("G000", universe=genes, gene_sets=sets, resource_version="v1")
    with pytest.raises(ValueError, match="universe"):
        bs.tl.ora(genes[:2], universe=[], gene_sets=sets, resource_version="v1")


def test_tl_ora_wrapper_records_core_parameters(de_adata, tmp_path):
    a, genes = de_adata
    sets = {"top": genes[:10], "mixed": genes[5:20]}
    table = bs.tl.ora(a, gene_sets=sets, resource_version="fixture-v1", direction="up")
    params = a.uns["bulkscope"]["ora"]["parameters"]
    assert params["n_sets_tested"] == 2
    assert params["background_size"] == 120
    assert params["direction"] == "up"
    assert params["n_selected"] == 12
    assert params["resource_version"] == "fixture-v1"
    assert "Count" in table.columns and "GeneRatio" in table.columns
    bs.io.write(a, tmp_path / "ora.h5ad")


def test_enrich_gsea_from_rank_series(de_adata):
    a, genes = de_adata
    rank = bs.get.rank_genes(a)
    sets = {"top": genes[:10], "mixed": genes[5:20], "small": genes[:2]}
    table, profiles = bs.tl.gsea(
        rank,
        gene_sets=sets,
        resource_version="fixture-v1",
        seed=42,
        min_size=5,
        max_size=50,
        backend_options={"permutation_num": 50},
        return_profiles=True,
    )
    assert set(table.Term) == {"top", "mixed"}
    assert table.set_index("Term").loc["top", "NES"] > 0
    assert table.attrs["bulkscope"]["seed"] == 42
    assert table.attrs["bulkscope"]["backend_options"]["min_size"] == 5
    assert table.attrs["bulkscope"]["ranked_gene_ids"][0] == genes[0]
    assert set(profiles) == {"set_0", "set_1"}
    assert len(next(iter(profiles.values()))["running_score"]) == 120
    with pytest.raises(ValueError, match="nonempty"):
        bs.tl.gsea(pd.Series(dtype=float), gene_sets=sets, resource_version="v1")


def test_tl_gsea_wrapper_and_score_roundtrip(de_adata, tmp_path):
    a, genes = de_adata
    sets = {"top": genes[:10], "mixed": genes[5:20]}
    table = bs.tl.gsea(
        a,
        gene_sets=sets,
        resource_version="fixture-v1",
        seed=42,
        min_size=5,
        max_size=50,
        backend_options={"permutation_num": 50},
    )
    assert a.uns["bulkscope"]["gsea"]["parameters"]["seed"] == 42
    assert len(a.uns["bulkscope"]["gsea"]["profiles"]) == 2
    assert table.set_index("Term").loc["top", "NES"] > 0
    expression = pd.DataFrame(a.X.T, index=a.var_names, columns=a.obs_names)
    scores = bs.tl.score_gene_sets(
        expression,
        gene_sets=sets,
        method="ssgsea",
        resource_version="fixture-v1",
        backend_options={"min_size": 5},
    )
    assert scores.shape == (8, 2)
    assert scores.attrs["bulkscope"]["method"] == "ssgsea"
    with pytest.raises(ValueError, match="unique"):
        bs.tl.score_gene_sets(
            expression.set_axis(["dup"] * 120), gene_sets=sets, resource_version="fixture-v1"
        )
    bs.tl.score_gene_sets(
        a,
        gene_sets=sets,
        resource_version="fixture-v1",
        method="ssgsea",
        layer=None,
        input_type="log_expression",
        backend_options={"min_size": 5},
    )
    np.testing.assert_allclose(a.obsm["score_ssgsea"].to_numpy(), scores.to_numpy(), atol=1e-8)
    bs.io.write(a, tmp_path / "gsea.h5ad")


def test_tl_ora_dispatches_between_adata_and_gene_tables(de_adata):
    a, genes = de_adata
    sets = {"top": genes[:10], "mixed": genes[5:20], "small": genes[:2]}
    legacy = bs.tl.ora(genes[:12], universe=genes, gene_sets=sets, resource_version="fixture-v1")
    from_list = bs.tl.ora(genes[:12], universe=genes, gene_sets=sets, resource_version="fixture-v1")
    from_series = bs.tl.ora(
        pd.Series(genes[:12]),
        universe=pd.Index(genes),
        gene_sets=sets,
        resource_version="fixture-v1",
    )
    from_frame = bs.tl.ora(
        pd.DataFrame({"gene": genes[:12]}),
        universe=genes,
        gene_sets=sets,
        resource_version="fixture-v1",
    )
    pd.testing.assert_frame_equal(from_list, legacy)
    pd.testing.assert_frame_equal(from_series, legacy)
    pd.testing.assert_frame_equal(from_frame, legacy)
    assert (
        from_list.attrs["bulkscope"]["selected_genes"]
        == legacy.attrs["bulkscope"]["selected_genes"]
    )

    adata_table = bs.tl.ora(a, gene_sets=sets, resource_version="fixture-v1", direction="up")
    assert "ora" in a.uns["bulkscope"]
    assert adata_table.set_index("Term").loc["top", "Count"] == 10

    with pytest.raises(ValueError, match="universe is required"):
        bs.tl.ora(genes[:12], gene_sets=sets, resource_version="fixture-v1")
    with pytest.raises(TypeError, match="unexpected keyword argument 'direction'"):
        bs.tl.ora(
            genes[:12],
            universe=genes,
            gene_sets=sets,
            resource_version="fixture-v1",
            direction="up",
        )
    with pytest.raises(TypeError, match="unexpected keyword argument 'universe'"):
        bs.tl.ora(a, universe=genes, gene_sets=sets, resource_version="fixture-v1")


def test_tl_gsea_dispatches_between_adata_and_ranked_table(de_adata):
    a, genes = de_adata
    sets = {"top": genes[:10], "mixed": genes[5:20]}
    rank = bs.get.rank_genes(a)
    legacy = bs.tl.gsea(rank, gene_sets=sets, resource_version="fixture-v1", seed=0, min_size=5)
    from_series = bs.tl.gsea(
        rank, gene_sets=sets, resource_version="fixture-v1", seed=0, min_size=5
    )
    from_frame = bs.tl.gsea(
        rank.to_frame("statistic"),
        gene_sets=sets,
        resource_version="fixture-v1",
        seed=0,
        min_size=5,
    )
    pd.testing.assert_frame_equal(from_series, legacy)
    pd.testing.assert_frame_equal(from_frame, legacy)
    table, profiles = bs.tl.gsea(
        rank,
        gene_sets=sets,
        resource_version="fixture-v1",
        seed=0,
        min_size=5,
        return_profiles=True,
    )
    assert table.set_index("Term").loc["top", "NES"] > 0
    assert set(profiles) == {"set_0", "set_1"}

    adata_table = bs.tl.gsea(
        a,
        gene_sets=sets,
        resource_version="fixture-v1",
        seed=42,
        min_size=5,
        max_size=50,
        backend_options={"permutation_num": 50},
    )
    assert a.uns["bulkscope"]["gsea"]["parameters"]["seed"] == 42
    assert adata_table.set_index("Term").loc["top", "NES"] > 0

    with pytest.raises(TypeError, match="unexpected keyword argument 'return_profiles'"):
        bs.tl.gsea(a, gene_sets=sets, resource_version="fixture-v1", return_profiles=True)
    with pytest.raises(TypeError, match="unexpected keyword argument 'de_key'"):
        bs.tl.gsea(rank, gene_sets=sets, resource_version="fixture-v1", de_key="other")


def test_tl_score_gene_sets_dispatches_between_adata_and_expression_table(de_adata):
    a, genes = de_adata
    sets = {"top": genes[:10], "mixed": genes[5:20]}
    expression = pd.DataFrame(a.X.T, index=a.var_names, columns=a.obs_names)
    legacy = bs.tl.score_gene_sets(
        expression,
        gene_sets=sets,
        method="ssgsea",
        resource_version="fixture-v1",
        backend_options={"min_size": 5},
    )
    scores = bs.tl.score_gene_sets(
        expression,
        gene_sets=sets,
        method="ssgsea",
        resource_version="fixture-v1",
        backend_options={"min_size": 5},
    )
    pd.testing.assert_frame_equal(scores, legacy)
    assert scores.attrs["bulkscope"]["method"] == "ssgsea"

    out = bs.tl.score_gene_sets(
        a,
        gene_sets=sets,
        resource_version="fixture-v1",
        method="ssgsea",
        layer=None,
        input_type="log_expression",
        backend_options={"min_size": 5},
    )
    assert out is a and "score_ssgsea" in a.obsm
    np.testing.assert_allclose(a.obsm["score_ssgsea"].to_numpy(), scores.to_numpy(), atol=1e-8)

    with pytest.raises(TypeError, match="layer and input_type are required"):
        bs.tl.score_gene_sets(a, gene_sets=sets, method="ssgsea", resource_version="fixture-v1")
    with pytest.raises(TypeError, match="unexpected keyword argument 'key_added'"):
        bs.tl.score_gene_sets(
            expression, gene_sets=sets, resource_version="fixture-v1", key_added="x"
        )


def test_bulkscope_enrich_namespace_removed():
    import importlib

    assert not hasattr(bs, "enrich")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("bulkscope.enrich")
    from anndata import AnnData

    for function in (bs.tl.ora, bs.tl.gsea, bs.tl.score_gene_sets):
        assert object in function.registry and AnnData in function.registry
