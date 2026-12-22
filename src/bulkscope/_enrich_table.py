"""Internal table-only enrichment implementations used by ``bulkscope.tl``.

Not a public namespace: call ``bs.tl.ora`` / ``bs.tl.gsea`` /
``bs.tl.score_gene_sets`` instead, which dispatch on the type of their first
argument (``AnnData`` vs gene list / Series / DataFrame). Gene lists or ranked
Series go in, tidy DataFrames come out, with ``table.attrs['bulkscope']``
holding the resolved resource version, hash, background, and backend options.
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
    table.attrs["bulkscope"] = params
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
    table.attrs["bulkscope"] = params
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
    ``scores.attrs['bulkscope']``. Normalize expression before scoring.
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
    scores.attrs["bulkscope"] = params
    return scores
