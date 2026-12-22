import numpy as np
import pandas as pd
import pytest
from scipy import stats

import bulkscope as bs
from bulkscope.io import read_h5ad


def view(modality, scale="counts"):
    sample = [f"s{i}" for i in range(6)]
    obs = pd.DataFrame(
        dict(donor_id=["a", "b", "c"] * 2, condition=["pre"] * 3 + ["post"] * 3), index=sample
    )
    x = pd.DataFrame({"f": [1, 3, 5, 3, 6, 10], "g": [5, 6, 7, 5, 9, 8]}, index=sample)
    return bs.multi.assay(
        x, obs.iloc[::-1], modality=modality, scale=scale, feature_id_type="test", assay_id=modality
    )


def test_imports_and_alignment(tmp_path):
    assert read_h5ad is bs.io.read_h5ad
    r = view("rna")
    sm = view("small_rna")
    p = view("protein", "intensity")
    m = view("metabolite", "log2_intensity")
    views = dict(rna=r, small=sm[::-1].copy(), prot=p, met=m)
    table, coverage = bs.multi.sample_table(views, {k: ["f"] for k in views})
    assert coverage.to_numpy().all()
    assert table.shape == (6, 4) and (table.iloc[0] == 1).all()
    views["prot"] = p[1:].copy()
    with pytest.raises(ValueError, match="differ"):
        bs.multi.align(views)
    aligned, coverage = bs.multi.align(views, join="inner")
    assert aligned["rna"].n_obs == 5 and not coverage.loc["s0", "prot"]
    assert r.n_obs == 6
    views["prot"].obs["donor_id"] = "other"
    with pytest.raises(ValueError, match="donor_id"):
        bs.multi.align(views, join="inner")
    old = bs.datasets.toy_counts()
    loaded = bs.io.read_h5ad(bs.io.write(old, tmp_path / "old.h5ad"))
    bs.pp.cpm(loaded)
    assert "cpm" in loaded.layers


def test_missing_and_pairing(tmp_path):
    x = view("protein", "log2_intensity")
    x.X[0, 0] = np.nan
    x.X[:2, 1] = np.nan
    contrast = ("condition", "post", "pre")
    with pytest.raises(ValueError, match="Repeated"):
        bs.multi.compare_abundance(x, contrast=contrast)
    df = bs.multi.compare_abundance(x[::-1].copy(), contrast=contrast, pair_by="donor_id")
    assert df.n_case.tolist() == [2, 1] and df.n_reference.tolist() == [2, 1]
    assert df.log2_difference.iloc[0] == 4
    assert df.p_value.iloc[0] == pytest.approx(stats.ttest_rel([6, 10], [3, 5]).pvalue)
    assert df.status.iloc[1] == "untested" and np.isnan(df.adj_p_value.iloc[1])
    bs.multi.compare_abundance(x, contrast=contrast, pair_by="donor_id")
    loaded = bs.io.read_h5ad(bs.io.write(x, tmp_path / "protein.h5ad"))
    assert loaded.uns["bulkscope"]["modality"] == "protein"
    assert np.isnan(loaded.X[0, 0])
    assert bs.get.result(loaded, "abundance_de").n_case.tolist() == [2, 1]
    with pytest.raises(ValueError, match="unique"):
        x.obs["donor_id"] = "a"
        bs.multi.compare_abundance(x, contrast=contrast, pair_by="donor_id")


def test_scale_and_feature_safety():
    with pytest.raises(ValueError, match="modality"):
        view("protein")
    a = view("metabolite", "intensity")
    with pytest.raises(ValueError, match="offset"):
        bs.multi.compare_abundance(a, contrast=("condition", "post", "pre"), pair_by="donor_id")
    with pytest.raises(ValueError, match="continuous"):
        bs.pp.cpm(a, layer=None)
    with pytest.raises(ValueError, match="gene_id_col"):
        bs.tl.score_gene_sets(view("small_rna", "cpm"), layer=None, input_type="cpm", gene_sets={})


def test_pair_direction_and_missing_donor():
    a = view("rna")
    table = a.to_df().iloc[[3, 0, 1, 4, 2]]
    changes, pairs = bs.multi.paired_changes(table, a.obs, contrast=("condition", "post", "pre"))
    assert changes.f.tolist() == [2, 3]
    assert pairs.loc["b"].tolist() == ["s4", "s1"]
    with pytest.raises(ValueError, match="single sample"):
        bs.multi.paired_changes(
            table, a.obs.assign(donor_id="x"), contrast=("condition", "post", "pre")
        )


def test_unpaired_intensity():
    a = view("metabolite", "intensity")
    a.obs["donor_id"] = a.obs_names
    df = bs.multi.compare_abundance(a, contrast=("condition", "post", "pre"), offset=0)
    expected = stats.ttest_ind(np.log2([3, 6, 10]), np.log2([1, 3, 5]), equal_var=False)
    assert df.loc[0, "p_value"] == pytest.approx(expected.pvalue)


def test_duplicate_and_missing_ids():
    with pytest.raises(ValueError, match="unique"):
        x = pd.DataFrame({"f": [1, 2]}, index=[1, "1"])
        bs.multi.assay(x, x, modality="rna", scale="counts", assay_id="a", feature_id_type="symbol")
