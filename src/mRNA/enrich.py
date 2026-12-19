"""Framework-agnostic enrichment for pandas inputs.

This namespace is the cross-package entry point: cellscope and perturbscope
hand over gene lists or ranked Series and receive tidy DataFrames without
building an AnnData object. ``table.attrs['mRNA']`` keeps the resolved
resource version, hash, background, and backend options.
"""

from sys import maxsize

from ._enrich_core import gsea_from_ranks, ora_from_lists, read_gene_sets, score_from_expression

__all__ = ["gsea", "ora", "read_gene_sets", "score"]


def ora(
    genes,
    *,
    universe,
    gene_sets,
    resource_version=None,
    organism="Human",
    min_size=1,
    max_size=maxsize,
):
    """Run over-representation analysis for selected genes and a tested background.

    ``genes`` is the selected list; ``universe`` is the background (for bulk
    data, every tested gene). ``gene_sets`` may be an Enrichr library name, a
    local GMT path, or a ``{term: [gene_ids]}`` dict. Terms are filtered by
    their size inside the universe; no multiple-testing correction is changed
    from GSEApy's adjusted p-values.
    """
    table, params = ora_from_lists(
        genes,
        universe=universe,
        gene_sets=gene_sets,
        resource_version=resource_version,
        organism=organism,
        min_size=min_size,
        max_size=max_size,
    )
    table.attrs["mRNA"] = params
    return table


def gsea(
    rank,
    *,
    gene_sets,
    resource_version=None,
    organism="Human",
    seed=0,
    duplicate_policy="error",
    min_size=None,
    max_size=None,
    backend_options=None,
    return_profiles=False,
):
    """Run preranked GSEA for a pandas Series of gene scores (higher is better).

    The full finite ranking is used; do not pre-filter by significance.
    Duplicate gene IDs require ``duplicate_policy='mean'``. Set
    ``return_profiles=True`` to also receive ``{profile_id: {term, running_score, hits}}``.
    """
    table, profiles, _, params = gsea_from_ranks(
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
    table.attrs["mRNA"] = params
    if return_profiles:
        return table, profiles
    return table


def score(
    expression,
    *,
    gene_sets,
    method="ssgsea",
    resource_version=None,
    organism="Human",
    seed=0,
    backend_options=None,
):
    """Score a genes x samples DataFrame with ssGSEA or GSVA.

    Returns a samples x terms DataFrame of scores with parameters in
    ``scores.attrs['mRNA']``. Normalize expression before scoring.
    """
    scores, params = score_from_expression(
        expression,
        gene_sets=gene_sets,
        method=method,
        resource_version=resource_version,
        organism=organism,
        seed=seed,
        backend_options=backend_options,
    )
    scores.attrs["mRNA"] = params
    return scores
