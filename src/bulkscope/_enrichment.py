"""AnnData adapters for the framework-agnostic enrichment core.

These adapters only derive AnnData context (DE tables, mapped IDs, layers) and
record provenance; the numerical work and table schema live in ``_enrich_core``
so other packages can call the same implementation through the table branch of
``bs.tl.ora`` / ``bs.tl.gsea`` / ``bs.tl.score_gene_sets``.
"""

import hashlib
from sys import maxsize

import pandas as pd

from ._core import dense, dependency, matrix, record, require_adata, working
from ._enrich_core import gsea_from_ranks, ora_from_lists, score_from_expression
from ._enrich_core import read_gene_sets as read_gene_sets


def _gene_ids(adata, genes, gene_id_col):
    if gene_id_col is None:
        if adata.uns.get("bulkscope", {}).get("modality", "rna") != "rna":
            raise ValueError(
                "Non-gene assays require an explicit gene_id_col or matched feature sets"
            )
        return pd.Series(list(genes), index=genes, dtype=str)
    if gene_id_col not in adata.var:
        raise KeyError(f"Gene annotation {gene_id_col!r} is missing.")
    mapped = adata.var[gene_id_col].reindex(genes)
    if mapped.isna().all():
        raise ValueError("No gene IDs map to the requested identifier column.")
    return mapped.fillna("").astype(str)


def ora(
    adata,
    *,
    gene_sets,
    resource_version=None,
    organism="Human",
    de_key="de",
    direction="both",
    alpha=0.05,
    lfc_threshold=0,
    gene_id_col=None,
    min_size=1,
    max_size=maxsize,
    key_added="ora",
):
    """Run ORA with the tested-gene universe and an Enrichr library, GMT, or dict."""
    from .get import result
    from .tl import label_significance

    require_adata(adata)
    if direction not in {"both", "up", "down"}:
        raise ValueError("direction must be both, up, or down.")
    de = label_significance(result(adata, de_key), alpha=alpha, lfc_threshold=lfc_threshold)
    eligible = de[de.status.eq("tested")].copy()
    mapped = _gene_ids(adata, eligible.gene, gene_id_col).to_numpy()
    eligible["mapped_gene"] = mapped
    eligible = eligible[eligible.mapped_gene.ne("")]
    background = sorted(set(eligible.mapped_gene))
    if not background:
        raise ValueError("No eligible tested genes map to the enrichment universe.")
    wanted = {"both": ["Up", "Down"], "up": ["Up"], "down": ["Down"]}[direction]
    genes = sorted(set(eligible.loc[eligible.change.isin(wanted), "mapped_gene"]))
    table, params = ora_from_lists(
        genes,
        universe=background,
        gene_sets=gene_sets,
        resource_version=resource_version,
        organism=organism,
        min_size=min_size,
        max_size=max_size,
    )
    record(
        adata,
        key_added,
        {
            **params,
            "de_key": de_key,
            "direction": direction,
            "alpha": alpha,
            "lfc_threshold": lfc_threshold,
            "gene_id_col": gene_id_col,
            "unmapped_tested_genes": int(de.status.eq("tested").sum()) - len(eligible),
        },
        backend="gseapy",
        table=table,
    )
    return table


def gsea(
    adata,
    *,
    gene_sets,
    resource_version=None,
    organism="Human",
    de_key="de",
    score="statistic",
    gene_id_col=None,
    duplicate_policy="error",
    seed=0,
    key_added="gsea",
    backend_options=None,
    min_size=None,
    max_size=None,
):
    """Run preranked GSEA with an Enrichr library, GMT, or dict and retain leading edges."""
    from .get import rank_genes

    require_adata(adata)
    rank = rank_genes(adata, key=de_key, score=score)
    input_rank_size = len(rank)
    mapped = _gene_ids(adata, rank.index, gene_id_col)
    rank.index = mapped.to_numpy()
    rank = rank[rank.index != ""]
    table, profiles, ordered, core_params = gsea_from_ranks(
        rank,
        gene_sets=gene_sets,
        resource_version=resource_version,
        organism=organism,
        seed=seed,
        duplicate_policy=duplicate_policy,
        min_size=min_size,
        max_size=max_size,
        backend_options=backend_options,
    )
    record(
        adata,
        key_added,
        {
            **core_params,
            "de_key": de_key,
            "score": score,
            "gene_id_col": gene_id_col,
            "unmapped_rank_genes": input_rank_size - int(mapped.ne("").sum()),
            "collapsed_rank_genes": int(mapped.ne("").sum()) - len(ordered),
        },
        backend="gseapy",
        table=table,
    )
    adata.uns["bulkscope"][key_added]["profiles"] = profiles
    return table


def score_gene_sets(
    adata,
    *,
    gene_sets,
    resource_version=None,
    organism="Human",
    method="ssgsea",
    layer,
    input_type,
    gene_id_col=None,
    seed=0,
    key_added=None,
    copy=False,
    backend_options=None,
):
    """Score samples with an Enrichr library, GMT, or dict and store scores in obsm."""
    adata = working(adata, copy)
    if method not in {"ssgsea", "gsva"}:
        raise ValueError("method must be ssgsea or gsva.")
    if input_type == "counts":
        raise ValueError("Normalize expression before sample-level gene-set scoring.")
    expression = pd.DataFrame(
        dense(matrix(adata, layer, input_type=input_type)).T,
        index=adata.var_names,
        columns=adata.obs_names,
    )
    expression.index = _gene_ids(adata, expression.index, gene_id_col).to_numpy()
    expression = expression[expression.index != ""]
    scores, params = score_from_expression(
        expression,
        gene_sets=gene_sets,
        method=method,
        resource_version=resource_version,
        organism=organism,
        seed=seed,
        backend_options=backend_options,
    )
    key_added = key_added or f"score_{method}"
    adata.obsm[key_added] = scores
    record(
        adata,
        key_added,
        {**params, "layer": layer, "input_type": input_type, "gene_id_col": gene_id_col},
        backend="gseapy",
    )
    return adata


def activity(
    adata,
    network,
    *,
    method="ulm",
    layer,
    input_type,
    resource_version=None,
    key_added=None,
    copy=False,
    backend_options=None,
):
    """Infer sample-level TF/pathway activity using an explicit signed network."""
    from anndata import AnnData

    adata = working(adata, copy)
    if method not in {"ulm", "mlm", "viper", "aucell", "gsva", "zscore"}:
        raise ValueError("Supported activity methods: ulm, mlm, viper, aucell, gsva, zscore.")
    if input_type == "counts":
        raise ValueError("Normalize expression before activity scoring.")
    if not isinstance(resource_version, str) or not resource_version.strip():
        raise ValueError("Declare a nonempty network resource version.")
    dc = dependency("decoupler", "activity")
    if not {"source", "target"}.issubset(network.columns):
        raise ValueError("Network columns source and target are required.")
    # A working object avoids backend filtering/mutation of the source sample/gene axes.
    temporary = AnnData(
        X=matrix(adata, layer, input_type=input_type).copy(),
        obs=adata.obs.copy(),
        var=adata.var.copy(),
    )
    getattr(dc.mt, method)(temporary, network.copy(), raw=False, **(backend_options or {}))
    key_added = key_added or f"activity_{method}"
    adata.obsm[key_added] = temporary.obsm[f"score_{method}"].copy()
    pvalue_key = f"padj_{method}"
    if pvalue_key in temporary.obsm:
        adata.obsm[f"{key_added}_padj"] = temporary.obsm[pvalue_key].copy()
    digest = hashlib.sha256(network.to_csv(index=False).encode()).hexdigest()
    record(
        adata,
        key_added,
        {
            "layer": layer,
            "input_type": input_type,
            "method": method,
            "resource_version": resource_version,
            "network_sha256": digest,
            "backend_options": backend_options or {},
        },
        backend="decoupler",
    )
    return adata
