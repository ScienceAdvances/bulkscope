import numpy as np
import pandas as pd
import pytest

import bulkscope as bs


@pytest.mark.integration
@pytest.mark.parametrize(
    "method,package", [("deseq2", "pydeseq2"), ("edgepython", "edgepython"), ("limma", "rpy2")]
)
def test_real_count_backends_direction_reuse_and_h5ad(method, package, tmp_path):
    pytest.importorskip(package)
    a = bs.datasets.toy_counts()
    a.X[:, -1] = 0
    a.layers["counts"][:, -1] = 0
    original = a.layers["counts"].copy()
    model = bs.tl.fit(a, design="~batch+condition", method=method)
    first = bs.tl.contrast(model, contrast=("condition", "treated", "control"), key_added="forward")
    second = bs.tl.contrast(
        model, contrast=("condition", "control", "treated"), key_added="reverse"
    )
    np.testing.assert_allclose(
        first.log2_fold_change, -second.log2_fold_change, rtol=1e-7, atol=1e-9, equal_nan=True
    )
    np.testing.assert_allclose(first.p_value, second.p_value, rtol=1e-7, atol=1e-9, equal_nan=True)
    assert first.loc[first.gene.isin(a.var_names[:15]), "log2_fold_change"].median() > 1.5
    assert first.loc[first.gene.isin(a.var_names[15:30]), "log2_fold_change"].median() < -1.5
    assert first.iloc[-1].status == "prefiltered"
    assert first.iloc[-1].reason == "expression_filter"
    assert pd.isna(first.iloc[-1].adj_p_value)
    np.testing.assert_array_equal(a.layers["counts"], original)
    bs.tl.compare_results(a, keys=["forward", "reverse"])
    loaded = bs.io.read_h5ad(bs.io.write(a, tmp_path / f"{method}.h5ad"))
    assert len(bs.get.result(loaded, "forward")) == a.n_vars
    if method == "limma":
        entry = loaded.uns["bulkscope"]["forward"]
        assert entry["backend"] == "rpy2"
        assert set(entry["parameters"]["r_packages"]) == {"limma", "edgeR"}
        assert {"logFC", "P.Value", "adj.P.Val"}.issubset(first.columns)


@pytest.mark.integration
@pytest.mark.parametrize("single_gene", [False, True])
def test_limma_matches_independent_model_and_paired_design(single_gene):
    pytest.importorskip("rpy2")
    a = bs.datasets.toy_microarray()
    if single_gene:
        a = a[:, :1].copy()
    a.obs["donor"] = [f"d{i}" for i in range(6)] * 2
    model = bs.tl.fit(
        a, design="~donor+condition", method="limma", input_type="log_expression", layer=None
    )
    t = bs.tl.contrast(model, contrast=("condition", "treated", "control"))
    paired_mean = a.X[6:].mean(axis=0) - a.X[:6].mean(axis=0)
    np.testing.assert_allclose(t.log2_fold_change, paired_mean, atol=1e-12)
    assert np.isfinite(t.adj_p_value).all()


@pytest.mark.integration
def test_explicit_vector_interaction_and_replicate_validation():
    pytest.importorskip("rpy2")
    a = bs.datasets.toy_microarray()
    model = bs.tl.fit(
        a, design="~batch*condition", method="limma", input_type="log_expression", layer=None
    )
    named = bs.tl.contrast(model, contrast=("condition", "treated", "control"))
    vector = np.zeros(model.design.shape[1])
    vector[model.design.columns.get_loc("condition[T.treated]")] = 1
    vector[-1] = 0.5
    numeric = bs.tl.contrast(model, contrast=vector)
    np.testing.assert_allclose(named.log2_fold_change, numeric.log2_fold_change, atol=1e-12)
    with pytest.raises(ValueError, match="nonzero"):
        bs.tl.contrast(model, contrast=np.zeros(len(vector)))
    with pytest.raises(ValueError, match="biological samples"):
        bs.tl.contrast(model, contrast=("condition", "missing", "control"))


@pytest.mark.integration
@pytest.mark.parametrize("test", ["ql", "lrt"])
def test_edge_treat(test):
    pytest.importorskip("edgepython")
    a = bs.datasets.toy_counts()
    model = bs.tl.fit(a, design="~condition", method="edgepython", backend_options={"test": test})
    ordinary = bs.tl.contrast(model, contrast=("condition", "treated", "control"))
    treat = bs.tl.contrast(
        model, contrast=("condition", "treated", "control"), backend_options={"lfc": 1.0}
    )
    assert (treat.p_value >= ordinary.p_value - 1e-12).all()
    assert treat.statistic_type.str.contains("TREAT").all()


@pytest.mark.integration
def test_deseq_shrink_keeps_original_statistics():
    pytest.importorskip("pydeseq2")
    a = bs.datasets.toy_counts()
    model = bs.tl.fit(a, design="~condition", method="deseq2")
    original = bs.tl.contrast(model, contrast=("condition", "treated", "control"))
    shrunk = bs.tl.contrast(
        model,
        contrast=("condition", "treated", "control"),
        shrink_coefficient="condition[T.treated]",
    )
    np.testing.assert_allclose(shrunk.log2_fold_change, original.log2_fold_change)
    np.testing.assert_allclose(shrunk.p_value, original.p_value)
    assert "log2_fold_change_shrunken" in shrunk
    assert np.isfinite(shrunk.log2_fold_change_shrunken).all()


@pytest.mark.integration
@pytest.mark.parametrize("method", ["tmm", "deseq2"])
def test_statistical_normalization(method):
    pytest.importorskip("edgepython" if method == "tmm" else "pydeseq2")
    a = bs.datasets.toy_counts()
    original = a.layers["counts"].copy()
    bs.pp.normalize(a, method=method)
    assert np.isfinite(a.layers["normalized_counts"]).all()
    np.testing.assert_array_equal(a.layers["counts"], original)
    with pytest.raises(ValueError, match="conflicts"):
        bs.tl.fit(a, design="~condition", method="deseq2", layer="normalized_counts")
