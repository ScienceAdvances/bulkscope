import bulkscope as bs


def test_sample_outlier_flags_do_not_drop_samples():
    a = bs.datasets.toy_counts()
    a.layers["counts"][-1] *= 100
    bs.pp.qc(a)
    bs.pp.mad_outliers(a)
    assert a.obs.qc_outlier.iloc[-1]
    assert a.n_obs == 12


def test_microarray_qc_has_expression_metrics():
    a = bs.datasets.toy_microarray()
    bs.pp.qc(a, layer=None, input_type="log_expression")
    assert "expression_median" in a.obs
    assert "expression_std" in a.obs
    assert "total_counts" not in a.obs
