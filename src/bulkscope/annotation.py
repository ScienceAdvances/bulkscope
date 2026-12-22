"""Versioned annotation and lossless mapping diagnostics."""

import re
from importlib.resources import files

import numpy as np
import pandas as pd

from ._core import record, working

_BUNDLED_REFERENCES = {
    "human": ("v50", "h38_gene_info_v50.csv.gz"),
    "mouse": ("v39", "m39_gene_info_v39.csv.gz"),
}
_GENE_INFO_COLUMNS = {
    "Ensembl": "ensembl",
    "Symbol": "symbol",
    "GeneType": "gene_type",
}
_ENSEMBL_COLUMNS = {"ensembl", "Ensembl"}


def _normalize_gene_info(table, *, preserve=()):
    return table.rename(
        columns={
            source: target
            for source, target in _GENE_INFO_COLUMNS.items()
            if target not in table and source not in preserve
        }
    )


def strip_versions(ids):
    """Strip only terminal numeric versions from Ensembl gene/transcript IDs."""
    return pd.Index([re.sub(r"^(ENS[A-Z]*[GT]\d+)\.\d+$", r"\1", str(x)) for x in ids])


def reference(species, *, release="latest"):
    """Load the bundled human v50 or mouse v39 table with release provenance."""
    return _load_reference(species, release=release)


def _load_reference(species, *, release="latest"):
    if species not in _BUNDLED_REFERENCES:
        raise ValueError("Bundled references are available for species='human' or 'mouse'.")
    bundled_release, filename = _BUNDLED_REFERENCES[species]
    if release not in ("latest", bundled_release):
        raise ValueError(f"The bundled {species} reference is {bundled_release}.")
    with files("bulkscope._data").joinpath(filename).open("rb") as handle:
        table = _normalize_gene_info(pd.read_csv(handle, compression="gzip", dtype={"Chr": str}))
    table.attrs["provenance"] = {
        "species": species,
        "release": bundled_release,
        "filename": filename,
        "length_definition": "undocumented",
    }
    return table


def map_ids(ids, reference, *, from_id="ensembl", to_id="symbol", strip_ensembl_versions=True):
    """Return one diagnostic row per input ID; ambiguous matches stay unresolved."""
    if from_id not in reference or to_id not in reference:
        reference = _normalize_gene_info(reference, preserve=(from_id, to_id))
    if from_id not in reference or to_id not in reference:
        raise KeyError("The reference must contain the requested identifier columns.")
    raw = pd.Index(ids)
    if raw.isna().any():
        raise ValueError("Input IDs must be nonmissing.")
    ids = raw.astype(str)
    ref = reference[[from_id, to_id]].dropna().astype(str).drop_duplicates()
    strip = from_id in _ENSEMBL_COLUMNS and strip_ensembl_versions
    lookup_ids = strip_versions(ids) if strip else ids
    if strip:
        ref[from_id] = strip_versions(ref[from_id])
    lookup = ref.groupby(from_id, sort=False)[to_id].agg(lambda x: sorted(set(x)))
    rows = []
    for original, lookup_id in zip(ids, lookup_ids, strict=True):
        candidates = lookup.get(lookup_id, [])
        rows.append(
            {
                "input_id": original,
                "lookup_id": lookup_id,
                "mapped_id": candidates[0] if len(candidates) == 1 else "",
                "status": "mapped"
                if len(candidates) == 1
                else "ambiguous"
                if candidates
                else "unmapped",
                "n_candidates": len(candidates),
                "candidates": "|".join(candidates),
            }
        )
    out = pd.DataFrame(
        rows, columns=["input_id", "lookup_id", "mapped_id", "status", "n_candidates", "candidates"]
    )
    out.attrs["provenance"] = reference.attrs.get("provenance", {})
    return out


def _map_lengths(lookup_ids, table, from_id, length_column):
    ids = table[from_id].astype(str)
    if from_id in _ENSEMBL_COLUMNS:
        ids = strip_versions(ids)
    lengths = pd.to_numeric(table[length_column], errors="coerce").to_numpy(dtype=float)
    candidates = pd.DataFrame({"lookup_id": np.asarray(ids), "Length": lengths})
    valid = table[from_id].notna().to_numpy() & np.isfinite(lengths) & (lengths > 0)
    unique = candidates.loc[valid].drop_duplicates().drop_duplicates("lookup_id", keep=False)
    return unique.set_index("lookup_id")["Length"].reindex(lookup_ids).to_numpy()


def annotate(
    adata,
    reference=None,
    *,
    gene_info=None,
    species=None,
    from_id="ensembl",
    to_id="symbol",
    key_added="symbol",
    copy=False,
):
    """Attach mapped IDs and, when supplied, gene lengths in var['Length'].

    The reference argument also accepts a DataFrame for existing callers.
    Genes without a unique positive length in the chosen table receive NaN.
    """
    if sum(source is not None for source in (reference, gene_info, species)) != 1:
        raise ValueError("Supply exactly one of reference, gene_info, or species.")
    if key_added == "Length":
        raise ValueError("Use a different key_added because 'Length' stores gene lengths.")
    if species is not None:
        table = _load_reference(species)
    else:
        table = gene_info if gene_info is not None else reference
        if not isinstance(table, pd.DataFrame):
            raise TypeError("Gene annotation must be a pandas DataFrame.")
    adata = working(adata, copy)
    if from_id not in table or to_id not in table:
        table = _normalize_gene_info(table, preserve=(from_id, to_id))
    mapping = map_ids(adata.var_names, table, from_id=from_id, to_id=to_id)
    length_column = "Length" if "Length" in table else "length"
    if length_column in table:
        adata.var["Length"] = _map_lengths(mapping["lookup_id"], table, from_id, length_column)
    adata.var[key_added] = mapping["mapped_id"].to_numpy()
    adata.var[f"{key_added}_mapping_status"] = mapping["status"].to_numpy()
    record(
        adata,
        f"annotation_{key_added}",
        {
            "from_id": from_id,
            "to_id": to_id,
            "reference": table.attrs.get("provenance", "user_supplied"),
        },
        table=mapping,
    )
    return adata


def aggregate_transcripts(
    adata,
    mapping,
    *,
    transcript_col="transcript",
    gene_col="gene",
    layer="counts",
    input_type="counts",
):
    """Sum raw transcript counts by an explicit, unambiguous mapping; reject omissions."""
    from anndata import AnnData
    from scipy import sparse

    from ._core import matrix

    if input_type not in {"counts", "estimated_counts"}:
        raise ValueError("Aggregate raw or estimated counts, not TPM/CPM.")
    m = matrix(adata, layer, input_type=input_type)
    refs = mapping[[transcript_col, gene_col]].drop_duplicates().copy()
    if refs.isna().any().any() or refs[transcript_col].duplicated().any():
        raise ValueError("Every transcript must map to exactly one nonmissing gene.")
    refs = refs.set_index(transcript_col).reindex(adata.var_names)
    if refs[gene_col].isna().any():
        raise ValueError("The mapping must cover every input transcript.")
    genes = pd.Index(pd.unique(refs[gene_col].astype(str)))
    codes = genes.get_indexer(refs[gene_col].astype(str))
    assignment = sparse.csr_matrix(
        (np.ones(adata.n_vars), (np.arange(adata.n_vars), codes)), shape=(adata.n_vars, len(genes))
    )
    counts = m @ assignment
    out = AnnData(X=counts, obs=adata.obs.copy(), var=pd.DataFrame(index=genes))
    out.layers[input_type] = counts.copy()
    out.uns["bulkscope"] = {"representations": {"X": input_type, input_type: input_type}}
    record(out, "aggregate_transcripts", {"source_layer": layer}, table=refs.reset_index())
    return out
