import hashlib

import numpy as np
import pandas as pd
import pytest

import bulkscope as bs


@pytest.fixture
def activity_data():
    pytest.importorskip("decoupler")
    a = bs.datasets.toy_microarray()
    genes = list(a.var_names)
    network = pd.DataFrame(
        {
            "source": ["TF1"] * 15 + ["TF2"] * 15,
            "target": genes[:15] + genes[15:30],
            "weight": [1.0] * 15 + [-1.0] * 15,
        }
    )
    return a, network


@pytest.mark.parametrize("method", ["ulm", "mlm", "viper", "aucell", "gsva", "zscore"])
def test_activity_supports_all_decoupler_methods(activity_data, method):
    a, network = activity_data
    shape = a.shape
    bs.tl.activity(
        a,
        network,
        method=method,
        resource_version="fixture",
        layer=None,
        input_type="log_expression",
    )
    scores = a.obsm[f"activity_{method}"]
    assert isinstance(scores, pd.DataFrame)
    assert scores.shape == (a.n_obs, 2)
    assert list(scores.columns) == ["TF1", "TF2"]
    assert np.isfinite(scores.to_numpy()).all()
    entry = a.uns["bulkscope"][f"activity_{method}"]
    assert entry["parameters"]["method"] == method
    assert entry["backend"] == "decoupler"
    assert a.shape == shape


def test_activity_rejects_counts_and_unknown_method(activity_data):
    a, network = activity_data
    with pytest.raises(ValueError, match="Normalize expression"):
        bs.tl.activity(a, network, layer=None, input_type="counts", resource_version="fixture")
    with pytest.raises(ValueError, match="Supported activity methods"):
        bs.tl.activity(a, network, method="magic", layer=None, input_type="log_expression")
    bad_network = pd.DataFrame({"source": ["a"], "gene": ["b"]})
    with pytest.raises(ValueError, match="source and target"):
        bs.tl.activity(
            a, bad_network, layer=None, input_type="log_expression", resource_version="x"
        )


def test_consensus_activity_matches_decoupler_and_records(activity_data, tmp_path):
    dc = pytest.importorskip("decoupler")
    a, network = activity_data
    bs.tl.consensus_activity(
        a,
        network,
        methods=("ulm", "viper", "zscore"),
        layer=None,
        input_type="log_expression",
        resource_version="fixture",
        backend_options={"ulm": {"tmin": 5}, "viper": {"tmin": 5}},
    )
    scores = a.obsm["activity_consensus"]
    assert scores.shape == (a.n_obs, 2)
    assert list(scores.columns) == ["TF1", "TF2"]
    assert np.isfinite(scores.to_numpy()).all()
    padj = a.obsm["activity_consensus_padj"]
    assert ((padj >= 0) & (padj <= 1)).all().all()
    entry = a.uns["bulkscope"]["activity_consensus"]
    assert entry["backend"] == "decoupler"
    assert entry["parameters"]["methods"] == ["ulm", "viper", "zscore"]
    assert entry["parameters"]["backend_options"]["ulm"] == {"tmin": 5}
    assert (
        entry["parameters"]["network_sha256"]
        == hashlib.sha256(network.to_csv(index=False).encode()).hexdigest()
    )

    from anndata import AnnData

    reference = AnnData(X=a.X.copy(), obs=a.obs.copy(), var=a.var.copy())
    for method in ("ulm", "viper", "zscore"):
        getattr(dc.mt, method)(reference, network.copy(), raw=False, tmin=5)
    dc.mt.consensus(reference)
    pd.testing.assert_frame_equal(scores, reference.obsm["score_consensus"])
    bs.io.write(a, tmp_path / "consensus.h5ad")


def test_consensus_activity_validation(activity_data):
    a, network = activity_data
    with pytest.raises(ValueError, match="at least two distinct"):
        bs.tl.consensus_activity(
            a, network, methods=("ulm",), layer=None, input_type="log_expression"
        )
    with pytest.raises(ValueError, match="at least two distinct"):
        bs.tl.consensus_activity(
            a, network, methods=("ulm", "ulm"), layer=None, input_type="log_expression"
        )
    with pytest.raises(ValueError, match="Unsupported activity methods"):
        bs.tl.consensus_activity(
            a, network, methods=("ulm", "magic"), layer=None, input_type="log_expression"
        )
    with pytest.raises(ValueError, match="Normalize expression"):
        bs.tl.consensus_activity(a, network, layer=None, input_type="counts")
    with pytest.raises(ValueError, match="unused methods"):
        bs.tl.consensus_activity(
            a,
            network,
            methods=("ulm", "viper"),
            layer=None,
            input_type="log_expression",
            backend_options={"zscore": {"tmin": 5}},
        )


def test_network_fetch_metadata_caching_and_validation(monkeypatch):
    dc = pytest.importorskip("decoupler")
    calls = []

    def fake_collectri(organism="human", **options):
        calls.append((organism, options))
        return pd.DataFrame(
            {
                "source": ["A", "A", "B", "B"],
                "target": ["g1", "g2", "g2", "g3"],
            }
        )

    monkeypatch.setattr(dc.op, "collectri", fake_collectri)
    bs.tl.clear_network_cache()
    frame = bs.tl.network("collectri", organism="human", remove_complexes=True)
    assert list(frame.columns) == ["source", "target", "weight"]
    assert frame["weight"].eq(1.0).all()
    meta = frame.attrs["bulkscope"]
    assert meta["network"] == "collectri"
    assert meta["n_edges"] == 4 and meta["n_sources"] == 2 and meta["n_targets"] == 3
    assert (
        "decoupler:" in meta["resource_version"]
        and "remove_complexes=True" in meta["resource_version"]
    )
    assert len(meta["network_sha256"]) == 64
    assert calls == [("human", {"remove_complexes": True})]

    again = bs.tl.network("collectri", organism="human", remove_complexes=True)
    assert len(calls) == 1
    again.loc[0, "target"] = "mutated"
    fresh = bs.tl.network("collectri", organism="human", remove_complexes=True)
    assert fresh.loc[0, "target"] == "g1"
    assert fresh.attrs["bulkscope"]["network_sha256"] == meta["network_sha256"]

    uncached = bs.tl.network("collectri", organism="human", remove_complexes=True, use_cache=False)
    assert len(calls) == 2
    pd.testing.assert_frame_equal(uncached, frame)

    with pytest.raises(ValueError, match="name must be"):
        bs.tl.network("unknown")
    with pytest.raises(ValueError, match="resource_name"):
        bs.tl.network("resource")


def test_activity_de_matches_pairwise_contract_and_records(activity_data, tmp_path):
    a, network = activity_data
    bs.tl.activity(
        a,
        network,
        method="ulm",
        resource_version="fixture",
        layer=None,
        input_type="log_expression",
    )
    table = bs.tl.activity_de(a, groupby="condition", activity_key="activity_ulm")
    assert list(table.columns)[0] == "feature"
    assert list(table.columns) == [
        "feature",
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
        "mean1",
        "mean2",
        "difference",
    ]
    assert len(table) == 2
    assert set(table.feature) == {"TF1", "TF2"}
    scores = a.obsm["activity_ulm"]
    for feature in ("TF1", "TF2"):
        expected = bs.tl.pairwise_groups(scores[feature].to_numpy(), a.obs.condition.to_numpy())
        row = table[table.feature.eq(feature)].iloc[0]
        assert row["p_value"] == pytest.approx(expected.p_value.iloc[0])
        assert row["method"] == "wilcoxon" and row["correction"] == "none"
        np.testing.assert_allclose(
            [row["mean1"], row["mean2"]],
            [
                scores.loc[a.obs.condition.eq("control"), feature].mean(),
                scores.loc[a.obs.condition.eq("treated"), feature].mean(),
            ],
        )
        assert row["difference"] == pytest.approx(row["mean1"] - row["mean2"])
    saved = bs.get.result(a, "activity_ulm_de")
    pd.testing.assert_frame_equal(saved, table)

    a.obs["stage"] = ["early", "mid", "late"] * 4
    multi = bs.tl.activity_de(
        a,
        groupby="stage",
        activity_key="activity_ulm",
        order=["late", "early", "mid"],
        comparisons=[("late", "early"), ("early", "mid")],
        correction="holm",
        key_added="activity_stage_de",
    )
    assert len(multi) == 4
    assert [
        tuple(pair)
        for pair in zip(
            multi.loc[multi.feature.eq("TF1"), "group1"],
            multi.loc[multi.feature.eq("TF1"), "group2"],
        )
    ] == [
        ("late", "early"),
        ("early", "mid"),
    ]
    assert multi.correction.eq("holm").all()
    params = a.uns["bulkscope"]["activity_stage_de"]["parameters"]
    assert params["comparisons"] == [["late", "early"], ["early", "mid"]]
    bs.io.write(a, tmp_path / "activity_de.h5ad")
    with pytest.raises(KeyError, match="obsm"):
        bs.tl.activity_de(a, groupby="condition", activity_key="missing")
    with pytest.raises(KeyError, match="obs"):
        bs.tl.activity_de(a, groupby="missing", activity_key="activity_ulm")
