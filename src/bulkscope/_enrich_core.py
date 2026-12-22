"""Framework-agnostic enrichment core for pandas inputs.

Shared by bulkscope's AnnData adapters and by cellscope / perturbation through
``bs.tl.ora`` / ``bs.tl.gsea`` / ``bs.tl.score_gene_sets``. Functions return
plain DataFrames and parameter dictionaries so callers own storage and
provenance.
"""

import hashlib
import json
from pathlib import Path
from sys import maxsize

import numpy as np
import pandas as pd

from ._core import dependency

ORA_COLUMNS = [
    "Gene_set",
    "Term",
    "Overlap",
    "P-value",
    "Adjusted P-value",
    "Odds Ratio",
    "Combined Score",
    "Genes",
    "Count",
    "SetSize",
    "GeneRatio",
    "BgRatio",
]


def read_gene_sets(gene_sets):
    """Read and normalize a local GMT, a gene-set dictionary, or an Enrichr name."""
    if isinstance(gene_sets, dict):
        out = {}
        for term, genes in gene_sets.items():
            if isinstance(genes, str):
                raise TypeError("Each gene set must contain an iterable of gene IDs, not a string.")
            out[str(term)] = sorted({str(x) for x in genes})
    else:
        path = Path(gene_sets)
        if not path.is_file():
            raise ValueError(f"Local gene-set GMT file does not exist: {path}")
        out = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3 or parts[0] in out:
                raise ValueError("GMT terms must be unique and have a description and genes.")
            out[parts[0]] = sorted(set(parts[2:]))
    if not out or any(not genes for genes in out.values()):
        raise ValueError("Nonempty gene sets are required.")
    return out


def resource_metadata(sets, resource_version):
    if not isinstance(resource_version, str) or not resource_version.strip():
        raise ValueError("Declare a nonempty gene-set resource version.")
    digest = hashlib.sha256(json.dumps(sets, sort_keys=True).encode()).hexdigest()
    return {"resource_version": resource_version, "resource_sha256": digest, "n_sets": len(sets)}


def load_gene_set_resource(gp, gene_sets, resource_version, organism):
    """Resolve a library name, GMT path, or dict into gene sets plus provenance."""
    if (
        isinstance(gene_sets, str)
        and gene_sets.strip()
        and "/" not in gene_sets
        and "\\" not in gene_sets
        and not gene_sets.lower().endswith(".gmt")
        and not Path(gene_sets).exists()
    ):
        # Leave gene-set size filtering to the analysis function.
        downloaded = gp.get_library(name=gene_sets, organism=organism, max_size=maxsize)
        sets = read_gene_sets(downloaded)
        if resource_version is None:
            resource_version = f"Enrichr:{organism}:{gene_sets}"
        resource = resource_metadata(sets, resource_version)
        resource.update(enrichr_library=gene_sets, enrichr_organism=organism)
        return sets, resource
    sets = read_gene_sets(gene_sets)
    return sets, resource_metadata(sets, resource_version)


def _gene_list(genes, label):
    if isinstance(genes, str):
        raise TypeError(f"{label} must be an iterable of gene IDs, not a string.")
    return {str(gene) for gene in genes if str(gene) != ""}


def _complete_ora_table(table, selected, tested_sets):
    if table.empty:
        return pd.DataFrame(columns=ORA_COLUMNS)
    selected_set = set(selected)
    table = table.copy()
    counts = [len(selected_set & set(tested_sets.get(term, ()))) for term in table["Term"]]
    sizes = [len(tested_sets.get(term, ())) for term in table["Term"]]
    table["Count"] = counts
    table["SetSize"] = sizes
    table["GeneRatio"] = [count / len(selected_set) for count in counts]
    table["BgRatio"] = [count / size if size else np.nan for count, size in zip(counts, sizes)]
    for column in ("P-value", "Adjusted P-value", "Odds Ratio", "Combined Score"):
        if column in table:
            table[column] = pd.to_numeric(table[column], errors="coerce")
    table = table.sort_values(["Adjusted P-value", "P-value", "Term"], kind="stable")
    ordered = [column for column in ORA_COLUMNS if column in table.columns]
    extras = [column for column in table.columns if column not in ordered]
    return table[ordered + extras].reset_index(drop=True)


def ora_from_lists(
    genes,
    *,
    universe,
    gene_sets,
    resource_version=None,
    organism="Human",
    min_size=1,
    max_size=maxsize,
):
    """Over-representation analysis for selected genes against an explicit background.

    Gene sets are restricted to the universe before size filtering; a term is
    tested when ``min_size <= |set ∩ universe| <= max_size``. Selected genes
    outside the universe are ignored and counted in the returned parameters.
    """
    if min_size < 0 or max_size < min_size:
        raise ValueError("Use 0 <= min_size <= max_size.")
    gp = dependency("gseapy", "enrichment")
    sets, resource = load_gene_set_resource(gp, gene_sets, resource_version, organism)
    background = sorted(_gene_list(universe, "universe"))
    if not background:
        raise ValueError("No eligible tested genes map to the enrichment universe.")
    background_set = set(background)
    requested = _gene_list(genes, "genes")
    selected = sorted(requested & background_set)
    tested_sets = {}
    for term, members in sets.items():
        inside = sorted(set(members) & background_set)
        if min_size <= len(inside) <= max_size:
            tested_sets[term] = inside
    params = {
        **resource,
        "background": background,
        "background_size": len(background),
        "selected_genes": selected,
        "n_selected": len(selected),
        "genes_outside_universe": len(requested - background_set),
        "min_size": int(min_size),
        "max_size": None if max_size == maxsize else int(max_size),
        "n_sets_tested": len(tested_sets),
    }
    has_overlap = any(set(selected) & set(members) for members in tested_sets.values())
    if not selected or not has_overlap:
        return pd.DataFrame(columns=ORA_COLUMNS), params
    native = gp.enrich(
        gene_list=selected, gene_sets=tested_sets, background=background, outdir=None, no_plot=True
    )
    table = _complete_ora_table(native.results, selected, tested_sets)
    return table, params


def prepare_ranks(rank, duplicate_policy="error"):
    """Validate a ranked gene Series, collapse duplicate IDs when requested."""
    series = rank.copy() if isinstance(rank, pd.Series) else pd.Series(rank)
    series = series[pd.to_numeric(series, errors="coerce").notna()].astype(float)
    series.index = series.index.map(str)
    series = series[series.index != ""]
    series = series[np.isfinite(series.to_numpy())]
    if series.empty:
        raise ValueError("A finite, nonempty ranked gene list is required.")
    if series.index.duplicated().any():
        if duplicate_policy != "mean":
            raise ValueError(
                "Mapped ranks contain duplicate gene IDs; set duplicate_policy='mean' explicitly."
            )
        series = series.groupby(level=0).mean()
    return series.sort_values(ascending=False, kind="stable")


def gsea_from_ranks(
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
):
    """Preranked GSEA for a gene-indexed score Series.

    Returns ``(table, profiles, ordered_rank, params)``. Profiles keep the
    running enrichment score and hit positions for every tested term.
    """
    gp = dependency("gseapy", "enrichment")
    sets, resource = load_gene_set_resource(gp, gene_sets, resource_version, organism)
    ordered = prepare_ranks(rank, duplicate_policy)
    opts = {"threads": 1, **(backend_options or {})}
    if min_size is not None:
        opts["min_size"] = int(min_size)
    if max_size is not None:
        opts["max_size"] = int(max_size)
    native = gp.prerank(rnk=ordered, gene_sets=sets, outdir=None, no_plot=True, seed=seed, **opts)
    table = native.res2d.copy()
    # GSEApy may expose numeric output as object dtype; make HDF5 serialization explicit.
    for column in ("ES", "NES", "NOM p-val", "FDR q-val", "FWER p-val"):
        if column in table:
            table[column] = pd.to_numeric(table[column])
    profiles = {}
    for index, (term, values) in enumerate(native.results.items()):
        profiles[f"set_{index}"] = {
            "term": str(term),
            "running_score": np.asarray(values["RES"], dtype=float),
            "hits": np.asarray(values["hits"], dtype=int),
        }
    params = {
        **resource,
        "seed": seed,
        "duplicate_policy": duplicate_policy,
        "tied_ranks": int(ordered.duplicated().sum()),
        "backend_options": opts,
        "ranked_gene_ids": [str(gene) for gene in ordered.index],
    }
    return table, profiles, ordered, params


def score_from_expression(
    expression,
    *,
    gene_sets,
    method="ssgsea",
    resource_version=None,
    organism="Human",
    seed=0,
    backend_options=None,
):
    """Score genes x samples expression with ssGSEA or GSVA; returns scores and params."""
    if method not in {"ssgsea", "gsva"}:
        raise ValueError("method must be ssgsea or gsva.")
    if not isinstance(expression, pd.DataFrame):
        raise TypeError("expression must be a genes x samples DataFrame.")
    if expression.index.hasnans or any(str(gene) == "" for gene in expression.index):
        raise ValueError("Sample scoring requires nonmissing, nonempty gene IDs.")
    values = expression.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Expression values must be finite numeric values.")
    if expression.index.duplicated().any():
        raise ValueError("Sample scoring requires unique mapped gene IDs.")
    gp = dependency("gseapy", "enrichment")
    sets, resource = load_gene_set_resource(gp, gene_sets, resource_version, organism)
    opts = {"threads": 1, **(backend_options or {})}
    if method == "ssgsea":
        native = gp.ssgsea(expression, sets, outdir=None, no_plot=True, seed=seed, **opts)
        value_column = "NES"
    else:
        native = gp.gsva(expression, sets, outdir=None, seed=seed, **opts)
        value_column = "ES"
    scores = (
        native.res2d.pivot(index="Name", columns="Term", values=value_column)
        .reindex(expression.columns)
        .astype(float)
    )
    params = {
        **resource,
        "method": method,
        "seed": seed,
        "score_type": value_column,
        "backend_options": opts,
    }
    return scores, params
