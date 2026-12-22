"""Sample-level integration. Views retain their own features, missing values and units."""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import stats

from . import io
from ._core import record, require_adata

SCALES = {
    "rna": {"counts", "estimated_counts", "tpm", "fpkm", "log_expression", "logtpm"},
    "small_rna": {"counts", "cpm", "logcpm", "log_expression"},
    "protein": {"intensity", "log2_intensity"},
    "metabolite": {"intensity", "log2_intensity"},
}


def _ids(index):
    if isinstance(index, pd.MultiIndex) or index.isna().any():
        raise ValueError("Supply one nonmissing identifier per row or column")
    labels = index.astype(str)
    if not labels.is_unique or (labels.str.strip() == "").any():
        raise ValueError("Identifiers must be unique and nonempty after string conversion")
    return labels


def assay(frame, metadata, *, modality, scale, feature_id_type, assay_id, source=None):
    """Import a sample x feature DataFrame. Continuous NA is retained, never zero-filled."""
    if modality not in SCALES or scale not in SCALES[modality]:
        raise ValueError(f"Unsupported modality/scale: {modality}/{scale}")
    if not all(isinstance(x, str) and x.strip() for x in (feature_id_type, assay_id)):
        raise ValueError("Declare feature_id_type and assay_id")
    values = frame.copy()
    values.index, values.columns = _ids(frame.index), _ids(frame.columns)
    obs = metadata.copy()
    obs.index = _ids(obs.index)
    if set(obs.index) != set(values.index):
        raise ValueError("Sample IDs in metadata must match the assay")
    obs = obs.loc[values.index]
    if "sample_id" in obs and (
        obs.sample_id.isna().any() or not obs.sample_id.astype(str).eq(values.index).all()
    ):
        raise ValueError("sample_id conflicts with sample index")
    obs["sample_id"] = values.index.to_numpy()
    obs.index.name = None
    if modality in {"rna", "small_rna"}:
        data = io.from_frames(values, obs, input_type=scale)
    else:
        x = values.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(x).any() or (scale == "intensity" and (x < 0).any()):
            raise ValueError("Invalid intensity: check scale, negative values or infinities")
        data = AnnData(x, obs=obs, var=pd.DataFrame(index=values.columns))
        require_adata(data)
        data.var["n_missing"] = np.isnan(x).sum(axis=0)
        data.obs["n_missing"] = np.isnan(x).sum(axis=1)
        data.uns["bulkscope"] = {"representations": {"X": scale}}
    data.uns["bulkscope"].update(
        assay_id=assay_id,
        modality=modality,
        scale=scale,
        feature_id_type=feature_id_type,
        unit="sample",
        source=source or "provided",
        schema_version="1",
    )
    return data


def align(views: Mapping, *, join="exact", check=("donor_id", "condition", "timepoint", "tissue")):
    """Return sample-aligned copies and a union coverage table. Never pad assay matrices."""
    if not views or join not in {"exact", "inner"}:
        raise ValueError("Supply views and join='exact' or 'inner'")
    masks, shared = {}, {}
    for name, a in views.items():
        require_adata(a)
        ids = _ids(a.obs_names)
        if (
            "sample_id" not in a.obs
            or a.obs.sample_id.isna().any()
            or not a.obs.sample_id.astype(str).eq(ids).all()
        ):
            raise ValueError(f"{name}: sample_id must equal the sample index")
        masks[name] = pd.Series(True, index=ids)
        for key in check:
            if key in a.obs:
                shared.setdefault(key, []).append(a.obs[key].astype("string"))
    for key, cols in shared.items():
        if pd.concat(cols, axis=1).nunique(axis=1, dropna=True).gt(1).any():
            raise ValueError(f"Conflicting {key} for the same sample")
    coverage = pd.concat(masks, axis=1, sort=False).eq(True)
    coverage.index.name = "sample_id"
    common = coverage.index[coverage.all(axis=1)]
    if not len(common) or (join == "exact" and len(common) != len(coverage)):
        raise ValueError(
            "Sample sets differ or are disjoint. Use join='inner' for partial overlap."
        )
    return {name: a[common].copy() for name, a in views.items()}, coverage


def compare_abundance(data, *, contrast, pair_by=None, offset=None, key_added="abundance_de"):
    """Welch or paired t test of normalized log2 abundances, complete cases per feature.

    Linear intensity requires an explicit nonnegative log2 offset. No normalization,
    imputation or missing-at-random assumption is silently supplied by an RNA model.
    """
    require_adata(data)
    info = {k: v for k, v in data.uns["bulkscope"].items() if k != "representations"}
    scale = data.uns["bulkscope"]["representations"]["X"]
    if info["modality"] not in {"protein", "metabolite"} or scale != info["scale"]:
        raise ValueError("Expected unchanged protein or metabolite intensities")
    group, case, control = contrast
    obs = data.obs
    if case == control or obs[group].isna().any():
        raise ValueError("Supply two different, nonmissing conditions")
    x = np.asarray(data.X, dtype=float)
    if np.isinf(x).any():
        raise ValueError("Infinite intensities")
    if scale == "intensity":
        if (
            offset is None
            or not np.isfinite(offset)
            or offset < 0
            or (x < 0).any()
            or (x + offset <= 0).any()
        ):
            raise ValueError("Select an explicit offset with positive intensities after addition")
        x = np.log2(x + offset)
    elif offset is not None or scale != "log2_intensity":
        raise ValueError("Use log2_intensity without offset")
    a, b = (obs.index[obs[group].eq(level)] for level in (case, control))
    if pair_by is not None:

        def donors(idx):
            labels = obs.loc[idx, pair_by]
            if labels.isna().any() or labels.duplicated().any():
                raise ValueError("Require a unique nonmissing pairing ID per condition")
            return pd.Series(idx, index=labels)

        left, right = donors(a), donors(b)
        pairs = left.index.intersection(right.index, sort=False)
        a, b = left.loc[pairs].values, right.loc[pairs].values
    elif "donor_id" in obs and obs.loc[list(a) + list(b), "donor_id"].dropna().duplicated().any():
        raise ValueError(
            "Repeated donors require pair_by or an appropriate repeated-measures model"
        )
    if min(len(a), len(b)) < 2:
        raise ValueError("Need at least two independent samples per group or two pairs")
    u, v = x[obs.index.get_indexer(a)], x[obs.index.get_indexer(b)]
    if pair_by is not None:
        valid = np.isfinite(u) & np.isfinite(v)
        u, v = np.where(valid, u, np.nan), np.where(valid, v, np.nan)
    n1, n0 = np.isfinite(u).sum(0), np.isfinite(v).sum(0)
    keep = (n1 >= 2) & (n0 >= 2)
    effect, t, p, q = np.full((4, data.n_vars), np.nan)
    if keep.any():
        first, second = u[:, keep], v[:, keep]
        effect[keep] = np.nanmean(first, 0) - np.nanmean(second, 0)
        test = (
            stats.ttest_rel(first, second, axis=0, nan_policy="omit")
            if pair_by is not None
            else stats.ttest_ind(first, second, axis=0, equal_var=False, nan_policy="omit")
        )
        t[keep], p[keep] = test.statistic, test.pvalue
        p[~np.isfinite(t)] = np.nan
        tested = np.isfinite(p)
        if tested.any():
            q[tested] = stats.false_discovery_control(p[tested])
    result = pd.DataFrame(
        dict(
            feature_id=data.var_names,
            log2_difference=effect,
            statistic=t,
            p_value=p,
            adj_p_value=q,
            n_case=n1,
            n_reference=n0,
            status=np.where(np.isfinite(p), "tested", "untested"),
        )
    )
    record(
        data,
        key_added,
        {
            **info,
            "method": "paired_t" if pair_by is not None else "welch",
            "contrast": list(contrast),
            "pair_by": pair_by,
            "offset": offset,
            "case_samples": list(a),
            "reference_samples": list(b),
            "adjustment": "BH within assay",
        },
        backend="scipy",
        table=result,
    )
    return result.copy()


def sample_table(views, features, *, layers=None, join="exact"):
    """Join features with a coverage audit. Explicit layers override X per assay."""
    layers = {} if layers is None else layers
    if set(layers) - set(features):
        raise ValueError("Unknown view in layers")
    if not features or any(
        isinstance(columns, str) or len(columns) == 0 for columns in features.values()
    ):
        raise ValueError("Specify a nonempty list of features for each requested view")
    aligned, coverage = align({k: views[k] for k in features}, join=join)
    tables = {
        name: a[:, _ids(pd.Index(features[name]))].to_df(layer=layers.get(name))
        for name, a in aligned.items()
    }
    return pd.concat(tables, axis=1, names=["assay", "feature"]), coverage


def paired_changes(table, metadata, *, contrast, pair_by="donor_id"):
    """Return case minus reference on each input scale and the explicit sample pairs."""
    factor, case, control = contrast
    if (
        not table.index.is_unique
        or not metadata.index.is_unique
        or table.index.hasnans
        or metadata.index.hasnans
        or case == control
    ):
        raise ValueError("Unique sample IDs and distinct contrast levels are required")
    obs = metadata.loc[table.index, [pair_by, factor]].copy()
    if obs.isna().any().any() or obs.duplicated().any():
        raise ValueError("Each donor and condition must identify a single sample")
    obs["_id"] = table.index
    pairs = (
        obs.pivot(index=pair_by, columns=factor, values="_id")
        .reindex(columns=[case, control])
        .dropna()
    )
    if pairs.empty:
        raise ValueError("No complete pairs")
    left, right = table.loc[pairs[case]].copy(), table.loc[pairs[control]].copy()
    left.index = right.index = pairs.index
    return left - right, pairs
