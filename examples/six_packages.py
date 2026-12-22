"""Offline, synthetic six-package integration. Pass a fresh output directory."""

import argparse
import json
from pathlib import Path

import atopos as ap
import cellscope as cs
import immune as iu
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import perturbation as pt
import spatialscope as ss
from anndata import AnnData

import bulkscope as bs


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    data = iu.datasets.toy_multimodal()
    cs.pp.normalize(data)
    iu.tl.define_clonotypes(data, scope="donor_id")
    clones = iu.tl.phenotype_composition(data, phenotype_col="cell_state")
    tags = iu.get.receptor_labels(data)
    tags.to_csv(out / "receptors.csv", index_label="cell_id")
    gex = data.mod["gex"]
    cs.tl.pca(gex, n_comps=5)
    cs.io.write(gex, out / "rna.h5ad")
    cs.io.write(data, out / "paired.h5mu")
    profiles = cs.tl.pseudobulk(gex, metadata_cols=["donor_id", "condition", "timepoint"])
    pb = cs.io.to_bulkscope(profiles, group="T", assay_id="T", feature_id_type="symbol")
    obs = pb.obs[["sample_id", "donor_id", "condition", "timepoint"]].copy()
    contrast = ("condition", "post", "pre")
    views = {"T": pb}
    for name, scale, prefix in [
        ("rna", "counts", "G"),
        ("small_rna", "counts", "miR-"),
        ("protein", "log2_intensity", "P"),
        ("metabolite", "log2_intensity", "M"),
    ]:
        values = rng.poisson(60, (4, 20)) if scale == "counts" else rng.normal(6, 1, (4, 20))
        frame = pd.DataFrame(values, index=obs.index, columns=[f"{prefix}{i}" for i in range(20)])
        if name == "metabolite":
            frame.iloc[0, 3] = np.nan
        a = bs.multi.assay(
            frame.iloc[::-1],
            obs,
            modality=name,
            scale=scale,
            feature_id_type="synthetic_" + prefix,
            assay_id=name,
        )
        if scale != "counts":
            result = bs.multi.compare_abundance(a, contrast=contrast, pair_by="donor_id")
            result.to_csv(out / f"{name}.csv", index=False)
        views[name] = a
    layers = {k: "cpm" for k in ("T", "rna", "small_rna")}
    for k in layers:
        bs.pp.cpm(views[k])
    for name, a in views.items():
        bs.io.write(a, out / f"view_{name}.h5ad")
    values, coverage = bs.multi.sample_table(
        views,
        {
            "T": ["G1"],
            "rna": ["G1"],
            "small_rna": ["miR-1"],
            "protein": ["P1"],
            "metabolite": ["M1"],
        },
        layers=layers,
    )
    coverage.to_csv(out / "coverage.csv")
    values.columns = ["T_G1_cpm", "bulk_G1_cpm", "miR1_cpm", "P1_log2", "M1_log2"]

    # Distinct spot IDs and cell IDs. Four simulated sections, one per sample.
    reference = ss.io.read_h5ad(out / "rna.h5ad")
    spot_counts = rng.poisson(6, (64, 40))
    spot_counts[np.arange(64) % 4 >= 2, 1:5] += 12
    spots = AnnData(spot_counts, var=reference.var.copy())
    spots.obs["sample_id"] = np.repeat(obs.index, 16)
    spots.obs["section_id"] = "slide_" + spots.obs.sample_id.astype(str)
    spots.obs_names = [f"{section}:{i % 16}" for i, section in enumerate(spots.obs.section_id)]
    spots.obsm["spatial"] = np.array([(i % 4, (i // 4) % 4) for i in range(64)], dtype=float)
    ref = ss.external.prepare_reference(reference, groupby="cell_state", spatial=spots)
    ss.tl.deconvolve(spots, ref, groupby="cell_state")
    ss.tl.map_reference(spots, ref, groupby="cell_state")
    ss.pp.spatial_neighbors(spots, library_key="section_id", radius=1.1)
    ss.io.write_h5ad(spots, out / "spatial.h5ad")
    by_section = ss.external.section_summary(spots)
    by_section.to_csv(out / "sections.csv", index=False)
    rel = by_section.loc[by_section.label == "effector"].set_index("sample_id")
    measured = tags["airr:clone_id"].notna().groupby(gex.obs.sample_id).mean()
    values = values.join(measured.rename("clone_call_fraction"), validate="1:1").join(
        rel.mean_rna_contribution.rename("effector_rna_share"), validate="1:1"
    )
    values.index.name = "sample_id"
    values.to_csv(out / "sample_metrics.csv")
    changes, pairs = bs.multi.paired_changes(values, obs, contrast=contrast)
    changes.to_csv(out / "paired_changes.csv")
    pairs.to_csv(out / "pairs.csv")

    # Independent mock experimental labels, never overwrite patient condition.
    mock = gex.copy()
    mock.obs["mock_guide"] = rng.permutation(np.tile(["ctrl", "A", "B"], mock.n_obs // 3))
    mock.obs[["sample_id", "mock_guide"]].to_csv(out / "mock_guides.csv", index_label="cell_id")
    model = pt.tl.fit(
        mock,
        method="additive",
        condition_key="mock_guide",
        control="ctrl",
        perturbations={"A": ["G1"], "B": ["G2"]},
        perturbation_type="crispri",
        scale="log1p",
        sample_key="sample_id",
    )
    pred = pt.tl.predict(model, ["G1", "G2"], retain_prediction=False)
    pt.io.write_result(pred, out / "prediction")
    pred = pt.io.read_result(out / "prediction")
    pred.effect_table(result_id="mock_AB", population="T").to_csv(
        out / "predicted_effects.csv", index=False
    )

    colors = ap.category_colors(["naive", "effector"])
    with ap.theme(fontsize=9):
        fig = plt.figure(figsize=(10, 9), layout="constrained")
        grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.9])
        axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(2)] for i in range(2)])
        cs.pl.embedding(
            gex,
            basis="pca",
            color="cell_state",
            palette=colors,
            ax=axes[0, 0],
            title="A   RNA states",
            size=22,
        )
        iu.pl.phenotype_composition(clones, sample_id="s0", palette=colors, ax=axes[0, 1])
        axes[0, 1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
        axes[0, 1].tick_params(axis="x", labelrotation=0)
        axes[0, 1].set(title="B   State per clone / s0", xlabel="Sample, clone", ylabel="Fraction")
        ss.pl.spatial(
            spots,
            color="mapping",
            library_key="section_id",
            library_id="slide_s0",
            palette=colors,
            ax=axes[1, 0],
            size=80,
        )
        axes[1, 0].legend(loc="center left", bbox_to_anchor=(1, 0.5))
        axes[1, 0].set_title("C   Reference mapping / s0")
        pt.pl.gene_effects(pred, n=6, ax=axes[1, 1])
        axes[1, 1].set_title("D   Predicted effects / mock A + B")
        ax = fig.add_subplot(grid[2, :])
        bulk = values.iloc[:, :5]
        z = (bulk - bulk.mean()) / bulk.std()
        heat = ax.imshow(z.T, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
        ax.set_yticks(
            range(5),
            [
                "T pseudobulk / G1",
                "Bulk RNA / G1",
                "Small RNA / miR-1",
                "Protein / P1",
                "Metabolite / M1",
            ],
        )
        ax.set_xticks(range(len(obs)), [f"{r.donor_id} / {r.condition}" for r in obs.itertuples()])
        ax.set_title("E   Matched sample profiles")
        fig.colorbar(heat, ax=ax, label="Within-feature z-score")
        fig.suptitle("Synthetic multi-omics example", fontweight="bold")
        ap.save(fig, "overview", outdir=out, formats=("pdf", "png"), dpi=180, close=True)
    obs.to_csv(out / "samples.csv", index=False)
    measurements = []
    for sample in obs.index:
        for assay, filename in [
            ("gex", "paired.h5mu"),
            ("airr", "paired.h5mu"),
            ("spatial", "spatial.h5ad"),
            *((k, f"view_{k}.h5ad") for k in views),
        ]:
            measurements.append(
                dict(
                    measurement_id=f"{assay}:{sample}",
                    sample_id=sample,
                    assay_id=assay,
                    section_id=f"slide_{sample}" if assay == "spatial" else None,
                    path=filename,
                    derived=assay == "T",
                )
            )
    pd.DataFrame(measurements).to_csv(out / "measurements.csv", index=False)
    manifest = dict(
        schema_version=1,
        samples="samples.csv",
        measurements="measurements.csv",
        layers={k: layers.get(k, "X") for k in views},
        synthetic=True,
        seed=42,
        contrast=contrast,
        pair_by="donor_id",
        colors=colors,
        versions={m.__name__: m.__version__ for m in (bs, cs, ss, iu, pt, ap)},
        coverage=tags.attrs["coverage"],
        # Fitted result tables stay in h5ad. Index only assay descriptors here.
        assays={
            k: {
                field: v.uns["bulkscope"][field]
                for field in (
                    "assay_id",
                    "modality",
                    "scale",
                    "feature_id_type",
                    "unit",
                    "source",
                    "schema_version",
                    "population",
                    "aggregation",
                )
                if field in v.uns["bulkscope"]
            }
            for k, v in views.items()
        },
        inputs={
            "receptors.csv": ["paired.h5mu"],
            "sections.csv": ["spatial.h5ad"],
            "spatial.h5ad": ["rna.h5ad"],
            "view_T.h5ad": ["rna.h5ad"],
            "prediction/result.json": ["rna.h5ad", "mock_guides.csv"],
            "predicted_effects.csv": ["prediction/result.json", "prediction/effects.csv"],
            "protein.csv": ["view_protein.h5ad"],
            "metabolite.csv": ["view_metabolite.h5ad"],
            "paired_changes.csv": ["sample_metrics.csv", "pairs.csv"],
            "sample_metrics.csv": [
                *[f"view_{k}.h5ad" for k in views],
                "receptors.csv",
                "sections.csv",
            ],
            "overview.pdf": [
                "paired.h5mu",
                "spatial.h5ad",
                "prediction/result.json",
                "sample_metrics.csv",
            ],
        },
    )
    manifest["inputs"]["overview.png"] = manifest["inputs"]["overview.pdf"]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir", type=Path)
    print(run(parser.parse_args().outdir))
