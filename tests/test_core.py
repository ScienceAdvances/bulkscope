import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import bulkscope as bs


@pytest.fixture
def small():
    counts = pd.DataFrame(
        [[10, 20, 0], [30, 10, 10]], index=["s1", "s2"], columns=["g1", "g2", "g3"]
    )
    var = pd.DataFrame({"Length": [1000, 2000, 500]}, index=counts.columns)
    obs = pd.DataFrame({"condition": ["A", "B"]}, index=counts.index)
    return bs.io.from_frames(counts, obs, var, input_type="counts")


@pytest.mark.parametrize("sparse_input", [False, True])
def test_units_preserve_counts_and_gene_universe(small, sparse_input):
    if sparse_input:
        small.X = sparse.csr_matrix(small.X)
        small.layers["counts"] = sparse.csr_matrix(small.layers["counts"])
    original = bs.get.expression(small, layer="counts")
    bs.pp.cpm(small)
    np.testing.assert_allclose(bs.get.expression(small, layer="cpm").sum(axis=1), 1e6)
    np.testing.assert_allclose(bs.get.expression(small, layer="cpm").loc["s1", "g1"], 1e6 / 3)
    bs.pp.tpm(small, length_definition="fixture exonic lengths")
    np.testing.assert_allclose(bs.get.expression(small, layer="tpm").loc["s1"], [500000, 500000, 0])
    bs.pp.fpkm(small, length_definition="fixture exonic lengths")
    np.testing.assert_allclose(
        bs.get.expression(small, layer="fpkm").loc["s1", "g1"], 10 * 1e9 / (30 * 1000)
    )
    bs.pp.rpkm(small, length_definition="fixture exonic lengths")
    np.testing.assert_allclose(
        bs.get.expression(small, layer="rpkm"), bs.get.expression(small, layer="fpkm")
    )
    pd.testing.assert_frame_equal(bs.get.expression(small, layer="counts"), original)
    assert list(small.var_names) == ["g1", "g2", "g3"]


def test_original_library_denominator_after_filter(small):
    sizes = pd.Series([30, 50], index=small.obs_names)
    selected = small[:, :2].copy()
    bs.pp.cpm(selected, library_sizes=sizes)
    assert selected.layers["cpm"][1, 1] == 200000
    assert selected.layers["cpm"].sum(axis=1)[1] == 800000


def test_sparse_filter_with_zero_detection_threshold(small):
    small.layers["counts"] = sparse.csr_matrix(small.layers["counts"])
    out = bs.pp.filter_genes(small, min_count=0, min_samples=2, min_total_count=10)
    assert out.var_names.tolist() == ["g1", "g2", "g3"]
    assert small.n_vars == 3


@pytest.mark.parametrize("lengths", [[1000, 0, 500], [1000, np.nan, 500], [1000, 2000]])
def test_length_validation(small, lengths):
    with pytest.raises(ValueError, match="length"):
        bs.pp.tpm(small, lengths=lengths, length_definition="fixture")


@pytest.mark.parametrize(("column", "lengths"), [("length", "Length"), ("Length", "length")])
def test_length_column_compatibility(small, column, lengths):
    small.var = small.var.rename(columns={"Length": column})
    bs.pp.tpm(small, lengths=lengths, length_definition="fixture")
    np.testing.assert_allclose(small.layers["tpm"][0], [500000, 500000, 0])


def test_metadata_alignment_and_no_mutation():
    counts = pd.DataFrame([[5, 8], [10, 20]], index=["s1", "s2"], columns=["g1", "g2"])
    metadata = pd.DataFrame({"condition": ["B", "A"]}, index=["s2", "s1"])
    backup = metadata.copy()
    a = bs.io.from_frames(counts, metadata, input_type="counts")
    assert a.obs.condition.tolist() == ["A", "B"]
    pd.testing.assert_frame_equal(metadata, backup)
    with pytest.raises(ValueError, match="exactly"):
        bs.io.from_frames(counts, metadata.iloc[:1], input_type="counts")


@pytest.mark.parametrize("value", [-1, 0.2, np.nan, np.inf])
def test_invalid_counts_rejected(value):
    frame = pd.DataFrame([[5, value]], index=["s1"], columns=["g1", "g2"])
    with pytest.raises(ValueError):
        bs.io.from_frames(frame, input_type="counts")


def test_copy_qc_log_and_persistence(small, tmp_path):
    transformed = bs.pp.qc(small, copy=True)
    assert "total_counts" not in small.obs
    assert transformed.obs.total_counts.tolist() == [30, 50]
    bs.pp.cpm(transformed)
    bs.pp.log_transform(transformed, layer="cpm", input_type="cpm", key_added="logcpm", set_X=True)
    np.testing.assert_allclose(transformed.X, np.log2(transformed.layers["cpm"] + 1))
    target = bs.io.write(transformed, tmp_path / "test.h5ad")
    loaded = bs.io.read_h5ad(target)
    np.testing.assert_array_equal(loaded.layers["counts"], small.layers["counts"])
    assert loaded.uns["bulkscope"]["representations"]["X"] == "logcpm"
    with pytest.raises(ValueError, match="conflicts"):
        bs.pp.qc(loaded, layer=None, input_type="counts")
    with pytest.raises(ValueError, match="overwrite"):
        bs.pp.cpm(small, key_added="counts")
    with pytest.raises(ValueError, match="linear-scale"):
        bs.pp.log_transform(loaded, layer="logcpm", input_type="logcpm", key_added="double_log")


def test_views_and_empty_libraries(small):
    with pytest.raises(ValueError, match="views"):
        bs.pp.qc(small[:, :2])
    with pytest.raises(ValueError, match="empty libraries"):
        bs.io.from_frames(pd.DataFrame([[0, 0]]), input_type="counts")


def test_annotation_is_lossless(small):
    ref = pd.DataFrame({"ensembl": ["g1", "g2", "g2"], "symbol": ["A", "B", "C"]})
    bs.annotation.annotate(small, ref)
    assert small.var.symbol.tolist() == ["A", "", ""]
    assert small.var.symbol_mapping_status.tolist() == ["mapped", "ambiguous", "unmapped"]
    assert list(small.var_names) == ["g1", "g2", "g3"]
    assert small.shape == (2, 3)


def test_version_stripping_both_sides():
    ref = pd.DataFrame({"ensembl": ["ENSG000001.12"], "symbol": ["A"]})
    result = bs.annotation.map_ids(["ENSG000001.9", "ENSG999999.1"], ref)
    assert result.mapped_id.tolist() == ["A", ""]
    assert result.input_id.tolist() == ["ENSG000001.9", "ENSG999999.1"]


@pytest.mark.parametrize(
    ("species", "release", "ensembl", "symbol", "length"),
    [
        ("human", "v50", "ENSG00000000003", "TSPAN6", 6175),
        ("mouse", "v39", "ENSMUSG00000000001", "Gnai3", 3415),
    ],
)
def test_bundled_reference(small, species, release, ensembl, symbol, length):
    ref = bs.annotation.reference(species, release=release)
    assert ref.attrs["provenance"]["release"] == release
    assert ref.attrs["provenance"]["length_definition"] == "undocumented"
    assert "Length" in ref and "length" not in ref
    small.var_names = [f"{ensembl}.99", "g2", "g3"]
    annotated = bs.annotation.annotate(small, species=species, copy=True)
    assert annotated.var.symbol.tolist() == [symbol, "", ""]
    np.testing.assert_allclose(annotated.var["Length"], [length, np.nan, np.nan])
    assert "symbol" not in small.var
    assert small.var["Length"].tolist() == [1000, 2000, 500]
    matched = annotated[:, :1].copy()
    bs.pp.tpm(matched, length_definition=f"bundled {release}")
    np.testing.assert_allclose(matched.layers["tpm"], [[1e6], [1e6]])


def test_custom_gene_info_accepts_csv_headers(small):
    ref = pd.DataFrame({"Ensembl": ["ENSG000001.12"], "Symbol": ["Custom"]})
    small.var_names = ["ENSG000001.9", "g2", "g3"]
    bs.annotation.annotate(small, gene_info=ref, key_added="custom")
    assert small.var.custom.tolist() == ["Custom", "", ""]
    assert small.var["Length"].tolist() == [1000, 2000, 500]
    assert ref.columns.tolist() == ["Ensembl", "Symbol"]
    result = bs.annotation.map_ids(["ENSG000001.9"], ref, from_id="Ensembl")
    assert result.mapped_id.tolist() == ["Custom"]
    with pytest.raises(ValueError, match="exactly one"):
        bs.annotation.annotate(small, gene_info=ref, species="human")


@pytest.mark.parametrize("length_column", ["Length", "length"])
def test_custom_gene_lengths_align_and_handle_conflicts(small, length_column):
    ref = pd.DataFrame(
        {
            "Ensembl": ["g2", "ENSG000001.12", "g2", "ENSG000001.13"],
            "Symbol": ["B", "A", "B", "A"],
            length_column: ["200", "900", "600", "900.0"],
        }
    )
    small.var_names = ["ENSG000001.9", "g2", "g3"]
    bs.annotation.annotate(small, gene_info=ref)
    assert small.var.symbol.tolist() == ["A", "B", ""]
    assert "length" not in small.var
    np.testing.assert_allclose(small.var["Length"], [900, np.nan, np.nan])


def test_transcript_aggregation(small):
    mapping = pd.DataFrame({"transcript": ["g1", "g2", "g3"], "gene": ["A", "A", "B"]})
    summed = bs.annotation.aggregate_transcripts(small, mapping)
    np.testing.assert_array_equal(summed.X, [[30, 0], [40, 10]])
    with pytest.raises(ValueError, match="cover every"):
        bs.annotation.aggregate_transcripts(small, mapping.iloc[:2])


def test_featurecounts_and_fractional_quantifier(tmp_path):
    counts_file = tmp_path / "counts.tsv"
    counts_file.write_text(
        "# generated fixture\nGeneid\tChr\tStart\tEnd\tStrand\tLength\ts1\ts2\ng1\t1\t1\t100\t+\t100\t10\t20\n"
    )
    a = bs.io.read_featurecounts(counts_file)
    assert a.var["Length"].iloc[0] == 100
    assert a.obs_names.tolist() == ["s1", "s2"]
    quant = tmp_path / "quant.sf"
    quant.write_text(
        "Name\tLength\tEffectiveLength\tTPM\tNumReads\nt1\t1000\t850\t600000\t20.5\nt2\t1200\t1000\t400000\t10.25\n"
    )
    a = bs.io.read_quantifications({"s1": quant})
    np.testing.assert_allclose(a.X, [[20.5, 10.25]])
    assert "counts" not in a.layers
    assert a.layers["effective_length"][0, 0] == 850
    with pytest.raises(KeyError):
        bs.pp.cpm(a)


def test_significance_relabeling_and_missing_padj():
    table = pd.DataFrame(
        {
            "log2_fold_change": [2, -2, 3],
            "adj_p_value": [0.001, 0.5, np.nan],
            "change": ["Down", "Up", "Up"],
        }
    )
    assert bs.tl.label_significance(table).change.tolist() == ["Up", "NS", "NS"]
    assert table.change.tolist() == ["Down", "Up", "Up"]


def test_pca_mds_and_batch_contract():
    a = bs.datasets.toy_microarray()
    original = a.X.copy()
    bs.tl.pca(a, layer=None, input_type="log_expression", n_components=3)
    bs.tl.mds(a, layer=None, input_type="log_expression")
    assert a.obsm["X_pca"].shape == (12, 3)
    assert a.obsm["X_mds"].shape == (12, 2)
    corr = bs.tl.sample_correlation(a, layer=None, input_type="log_expression")
    np.testing.assert_allclose(np.diag(corr), 1)
    bs.pp.remove_batch_effect(
        a, layer=None, input_type="log_expression", batch_col="batch", protect_design="~condition"
    )
    np.testing.assert_array_equal(a.X, original)
    with pytest.raises(ValueError, match="exploratory"):
        bs.tl.fit(
            a,
            design="~condition",
            method="limma",
            input_type="log_expression",
            layer="batch_corrected",
        )


def test_design_confounding_and_saturation():
    a = bs.datasets.toy_microarray()
    a.obs["confounded"] = a.obs.condition
    with pytest.raises(ValueError, match="rank deficient"):
        bs.tl.fit(
            a,
            method="limma",
            design="~condition+confounded",
            input_type="log_expression",
            layer=None,
        )
    a.obs["sample_factor"] = a.obs_names
    with pytest.raises(ValueError, match="degrees of freedom"):
        bs.tl.fit(
            a, method="limma", design="~sample_factor", input_type="log_expression", layer=None
        )
