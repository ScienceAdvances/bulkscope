"""Run this integration test when all six checkouts are on the import path."""

import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest


@pytest.mark.integration
def test_six_package_roundtrip(tmp_path):
    for name in (
        "atopos",
        "cellscope",
        "immune",
        "spatialscope",
        "perturbation",
        "scirpy",
        "decoupler",
        "mudata",
        "matplotlib",
    ):
        pytest.importorskip(name)
    import cellscope as cs
    import spatialscope as ss

    import bulkscope as bs

    example = Path(__file__).parents[1] / "examples" / "six_packages.py"
    out = tmp_path / "six"
    metrics = run_path(str(example))["run"](out)
    assert metrics.shape == (4, 7)
    assert metrics.index.is_unique and metrics.index.name == "sample_id"
    assert metrics.clone_call_fraction.eq(23 / 24).all()
    assert metrics.effector_rna_share.between(0, 1).all()
    assert cs.io.read_h5mu(out / "paired.h5mu").mod["airr"].n_obs == 92
    pb = bs.io.read_h5ad(out / "view_T.h5ad")
    assert pb.uns["bulkscope"]["population"] == "T"
    assert np.allclose(pb.layers["cpm"].sum(axis=1), 1e6)
    spatial = ss.io.read_h5ad(out / "spatial.h5ad")
    i, j = spatial.obsp["spatial_connectivities"].nonzero()
    assert (spatial.obs.section_id.to_numpy()[i] == spatial.obs.section_id.to_numpy()[j]).all()
    assert pd.read_csv(out / "predicted_effects.csv").evidence.eq("prediction").all()
    manifest = json.loads((out / "manifest.json").read_text())
    assert len(manifest["versions"]) == 6
    measurements = pd.read_csv(out / manifest["measurements"])
    assert measurements.measurement_id.is_unique and len(measurements) == 32
    for filename, inputs in manifest["inputs"].items():
        assert (out / filename).is_file() and all((out / f).is_file() for f in inputs)
    assert pd.read_csv(out / "metabolite.csv").status.eq("untested").sum() == 1
    pairs = pd.read_csv(out / "pairs.csv")
    assert pairs[["post", "pre"]].values.tolist() == [["s1", "s0"], ["s3", "s2"]]
    assert (out / "overview.pdf").read_bytes().startswith(b"%PDF")
    assert (out / "overview.png").stat().st_size > 1000
