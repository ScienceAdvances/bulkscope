"""Decoupler network resources, consensus activity, and differential activity."""

import hashlib

import numpy as np
import pandas as pd

from ._core import dependency, matrix, record, working
from ._stats import pairwise_groups

_ACTIVITY_METHODS = ("ulm", "mlm", "viper", "aucell", "gsva", "zscore")
_NETWORK_CACHE = {}
_NETWORK_NAMES = ("collectri", "dorothea", "progeny", "hallmark", "resource")
_DE_COLUMNS = [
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


def clear_network_cache():
    """Empty the in-memory decoupler network cache used by ``tl.network``."""
    _NETWORK_CACHE.clear()


def network(
    name,
    *,
    organism="human",
    resource_name=None,
    resource_version=None,
    use_cache=True,
    **options,
):
    """Fetch a decoupler network resource with explicit provenance.

    ``name`` is one of ``collectri``, ``dorothea``, ``progeny``, ``hallmark``,
    or ``resource`` (which requires ``resource_name``). ``options`` are passed
    to the decoupler loader (for example ``levels`` or ``top``). Returns a
    DataFrame with source/target/weight columns; ``frame.attrs['mRNA']`` holds
    the resource version, content hash, organism, and edge/ node counts.
    Fetched frames are cached in memory; each call returns a copy.
    """
    dc = dependency("decoupler", "activity")
    key = str(name).strip().lower()
    if key not in _NETWORK_NAMES:
        raise ValueError(
            "name must be collectri, dorothea, progeny, hallmark, or resource."
        )
    if key == "resource" and not resource_name:
        raise ValueError("resource_name is required when name='resource'.")
    if resource_version is None:
        parts = [f"decoupler:{getattr(dc, '__version__', 'unknown')}", key]
        if resource_name is not None:
            parts.append(str(resource_name))
        parts.append(str(organism))
        if options:
            parts.append(",".join(f"{k}={options[k]}" for k in sorted(options)))
        resource_version = ":".join(parts)
    cache_key = (
        key,
        str(organism),
        None if resource_name is None else str(resource_name),
        str(resource_version),
        tuple(sorted((k, repr(v)) for k, v in options.items())),
    )
    if use_cache and cache_key in _NETWORK_CACHE:
        cached = _NETWORK_CACHE[cache_key]
        frame = cached.copy()
        frame.attrs.update(cached.attrs)
        return frame
    if key == "resource":
        frame = dc.op.resource(name=resource_name, organism=organism, **options)
    else:
        frame = getattr(dc.op, key)(organism=organism, **options)
    frame = frame.copy()
    if not {"source", "target"}.issubset(frame.columns):
        raise ValueError("Decoupler network is missing source or target columns.")
    frame["source"] = frame["source"].astype(str)
    frame["target"] = frame["target"].astype(str)
    if "weight" not in frame.columns:
        frame["weight"] = 1.0
    frame["weight"] = pd.to_numeric(frame["weight"], errors="raise").astype(float)
    frame = frame.dropna(subset=["source", "target", "weight"]).reset_index(drop=True)
    digest = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
    frame.attrs["mRNA"] = {
        "network": key,
        "resource_name": None if resource_name is None else str(resource_name),
        "organism": str(organism),
        "resource_version": str(resource_version),
        "network_sha256": digest,
        "n_edges": int(len(frame)),
        "n_sources": int(frame.source.nunique()),
        "n_targets": int(frame.target.nunique()),
        "options": dict(options),
        "decoupler_version": str(getattr(dc, "__version__", "unknown")),
    }
    if use_cache:
        cached = frame.copy()
        cached.attrs.update(frame.attrs)
        _NETWORK_CACHE[cache_key] = cached
    return frame


def _method_options(backend_options, method, methods):
    if not backend_options:
        return {}
    if any(isinstance(value, dict) for value in backend_options.values()):
        unknown = set(backend_options) - set(methods)
        if unknown:
            raise ValueError(
                f"backend_options contains keys for unused methods: {sorted(unknown)}."
            )
        options = backend_options.get(method, {})
        if not isinstance(options, dict):
            raise TypeError("Per-method backend_options entries must be dictionaries.")
        return dict(options)
    return dict(backend_options)


def consensus_activity(
    adata,
    network,
    *,
    methods=("ulm", "mlm", "viper", "aucell"),
    layer,
    input_type,
    resource_version=None,
    key_added="activity_consensus",
    copy=False,
    backend_options=None,
):
    """Run several decoupler methods and combine them with decoupler consensus.

    ``backend_options`` may be a common option dict or a ``{method: {...}}``
    mapping. Scores are stored in ``obsm[key_added]`` and adjusted p-values in
    ``obsm[key_added + '_padj']``; ``network.attrs['mRNA']`` is used for
    provenance when the frame came from ``tl.network``.
    """
    from anndata import AnnData

    adata = working(adata, copy)
    if isinstance(methods, str):
        methods = [methods]
    methods = [str(method).strip().lower() for method in methods]
    unknown = [method for method in methods if method not in _ACTIVITY_METHODS]
    if unknown:
        raise ValueError(f"Unsupported activity methods: {unknown}.")
    if len(set(methods)) != len(methods) or len(methods) < 2:
        raise ValueError("Consensus activity requires at least two distinct methods.")
    if input_type == "counts":
        raise ValueError("Normalize expression before activity scoring.")
    if not {"source", "target"}.issubset(network.columns):
        raise ValueError("Network columns source and target are required.")
    dc = dependency("decoupler", "activity")
    temporary = AnnData(
        X=matrix(adata, layer, input_type=input_type).copy(),
        obs=adata.obs.copy(),
        var=adata.var.copy(),
    )
    used_options = {}
    for method in methods:
        options = _method_options(backend_options, method, methods)
        getattr(dc.mt, method)(temporary, network.copy(), raw=False, **options)
        used_options[method] = options
    dc.mt.consensus(temporary)
    adata.obsm[key_added] = temporary.obsm["score_consensus"].copy()
    if "padj_consensus" in temporary.obsm:
        adata.obsm[f"{key_added}_padj"] = temporary.obsm["padj_consensus"].copy()
    digest = hashlib.sha256(network.to_csv(index=False).encode()).hexdigest()
    provenance = dict(getattr(network, "attrs", {}).get("mRNA", {}) or {})
    record(
        adata,
        key_added,
        {
            "layer": layer,
            "input_type": input_type,
            "methods": methods,
            "backend_options": used_options,
            "resource_version": resource_version
            if resource_version is not None
            else str(provenance.get("resource_version", "unspecified")),
            "network_sha256": digest,
            "consensus": "decoupler.mt.consensus",
        },
        backend="decoupler",
    )
    return adata


def activity_de(
    adata,
    *,
    groupby,
    activity_key="activity_ulm",
    method="wilcoxon",
    paired=False,
    correction="none",
    comparisons=None,
    order=None,
    alternative="two-sided",
    equal_var=False,
    key_added=None,
    copy=False,
):
    """Test every activity feature between groups using the shared pairwise tests.

    Activity scores are read from ``adata.obsm[activity_key]`` (samples x
    features, e.g. transcription factors or pathways). Each feature runs the
    same pairwise test contract as ``tl.pairwise_groups``: two-sided Wilcoxon
    by default, no correction, all pairs unless ``comparisons`` is given.
    Returns a long table with the feature column first plus group means and
    their difference (mean1 - mean2); adjusted p-values are computed within
    each feature. The table is recorded at ``uns['mRNA'][key_added]``.
    """
    adata = working(adata, copy)
    if activity_key not in adata.obsm:
        raise KeyError(f"Activity matrix {activity_key!r} is not present in obsm.")
    if groupby not in adata.obs:
        raise KeyError(f"Grouping column {groupby!r} is not present in obs.")
    scores = adata.obsm[activity_key]
    if not isinstance(scores, pd.DataFrame):
        scores = pd.DataFrame(
            np.asarray(scores),
            index=adata.obs_names,
            columns=[f"feature_{index}" for index in range(np.asarray(scores).shape[1])],
        )
    groups = adata.obs[groupby].to_numpy()
    frames = []
    for feature in scores.columns:
        values = scores[feature].to_numpy(dtype=float)
        table = pairwise_groups(
            values,
            groups,
            method=method,
            paired=paired,
            correction=correction,
            comparisons=comparisons,
            order=order,
            alternative=alternative,
            equal_var=equal_var,
        )
        finite = np.isfinite(values)
        means = {
            level: float(np.nanmean(values[groups == level]))
            for level in pd.unique(groups[finite])
        }
        table.insert(0, "feature", str(feature))
        table["mean1"] = table.group1.map(means).astype(float)
        table["mean2"] = table.group2.map(means).astype(float)
        table["difference"] = table["mean1"] - table["mean2"]
        frames.append(table)
    table = pd.concat(frames, ignore_index=True)[_DE_COLUMNS]
    key = key_added or f"{activity_key}_de"
    record(
        adata,
        key,
        {
            "activity_key": activity_key,
            "groupby": groupby,
            "method": table.method.iloc[0],
            "paired": bool(paired),
            "correction": table.correction.iloc[0],
            "comparisons": [[str(first), str(second)] for first, second in comparisons]
            if comparisons is not None
            else None,
            "order": [str(level) for level in order] if order is not None else None,
            "alternative": alternative,
            "equal_var": bool(equal_var),
            "n_features": int(scores.shape[1]),
        },
        table=table,
    )
    return table
