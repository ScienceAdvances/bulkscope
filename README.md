# [mRNA](https://github.com/ScienceAdvances/mRNA)

AnnData-native analysis of **bulk RNA-seq and processed expression microarrays**.
mRNA is independent of cellscope and immune. Figures can be styled and exported
with atopos; all plots return native Matplotlib objects without implicit saving.
The distribution name is `mRNA`; the standard Python import is `import mRNA as mr`.

## Install

Python **3.12 or newer**. Python 3.12, 3.13, and 3.14 are covered by CI. This is
an initial local release; install from this checkout rather than assuming a PyPI
release exists. For the complete installation, set up R first so rpy2 can
find it during installation.

```sh
uv venv --python 3.14
uv pip install -e '.[all,dev]'
```

Core dependencies include AnnData, NumPy, pandas, SciPy, and Formulaic. Optional
extras: `deseq2`, `edge`, `limma`, `cluster`, `enrichment`, `activity`, `plot`, `complex_heatmap`, and `dev`.
See `requirements-tested.txt` for the Python dependency versions used during local verification.

Install the `limma` extra with `uv pip install -e '.[limma]'` or through `all`.
In the R installation used by rpy2, install the Bioconductor packages.

```r
if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
BiocManager::install(c("limma", "edgeR"))
```

Processed microarrays use only the R package `limma`. Counts also use R `edgeR`
for filtering and TMM. To select the system R, set
`R_HOME="$(/usr/bin/R RHOME)"` before starting Python or an IPython kernel.

For manual PyPI releases with uv and Hatchling, see [PUBLISHING.md](PUBLISHING.md)
and `scripts/release.py`.

## Data model

- `AnnData.obs`: biological samples and their condition, batch, donor, or other covariates.
- `AnnData.var`: unique stable gene IDs, annotation, and explicitly sourced lengths.
- `AnnData.layers['counts']`: original nonnegative integer counts.
- `AnnData.layers['cpm'/'tpm'/...]`: derived representations, stored separately.
- `AnnData.X`: initial input or an explicitly selected active representation.
- `AnnData.obsm`: PCA/MDS coordinates and sample-level gene-set/activity scores.
- `AnnData.obsp`: sample correlations.
- `AnnData.uns['mRNA']`: results and serializable parameters/backend provenance.

Samples are rows and genes are columns. Derived layers preserve original counts.
Inputs require an explicit representation and metadata IDs must match exactly.
Analysis modifies AnnData unless `copy=True` is exposed and supplied. Filtered
data are returned as copies; views/backed data must be materialized explicitly.
Fitted native models are returned separately, not embedded into `.h5ad`.

## Bulk workflow: log2(TPM + 1) exploration and count-based DE

The bulk example uses `log2(TPM + 1)` for PCA, sample correlations, expression
heatmaps, and sample-level gene-set scores. Differential expression uses the
original counts and each backend's normalization. ORA and preranked GSEA use
the differential-expression results rather than the TPM matrix.

```python
import mRNA as mr

adata = mr.datasets.toy_counts()
mr.pp.qc(adata)
# Synthetic lengths are for this toy example; real data can supply quantified TPM.
mr.pp.tpm(adata, length_definition="synthetic example lengths")
mr.pp.log_transform(adata, layer="tpm", input_type="tpm", key_added="logtpm", base=2, pseudocount=1)
mr.tl.pca(adata, layer="logtpm", input_type="logtpm", n_components=5)
mr.tl.sample_correlation(adata, layer="logtpm", input_type="logtpm")

model = mr.tl.fit(
    adata, design="~ batch + condition", method="deseq2", layer="counts", input_type="counts"
)
de = mr.tl.contrast(model, contrast=("condition", "treated", "control"))

gene_sets = {"example_up": list(adata.var_names[:15])}
mr.tl.ora(adata, gene_sets=gene_sets, resource_version="example-v1", direction="up")
mr.tl.gsea(
    adata,
    gene_sets=gene_sets,
    resource_version="example-v1",
    seed=0,
    backend_options={"min_size": 5, "permutation_num": 100},
)

ax = mr.pl.volcano(adata)
mr.io.write(adata, "results/bulk.h5ad")
```

Swap `method='edgepython'` for TMM/QL GLM inference, or `method='limma'` for
TMM/voom followed by moderated t-tests in R. DESeq2 uses its own size factors.
Generic conversion of TPM/CPM into raw counts is not supported.

If TPM is already available as a DataFrame with samples in rows and genes in
columns, import it directly without recalculating TPM or logging it twice:

```python
adata_tpm = mr.io.from_frames(tpm, metadata, input_type="tpm")
mr.pp.log_transform(
    adata_tpm, layer=None, input_type="tpm", key_added="logtpm", base=2, pseudocount=1
)
mr.tl.pca(adata_tpm, layer="logtpm", input_type="logtpm", n_components=5)
```

Here `tpm` and `metadata` are user-supplied DataFrames. A TPM-only dataset
supports expression exploration; the count-based DE engines require separately
available original counts. See `examples/bulk_workflow.py` for the complete
workflow with both representations.

## Processed microarrays

```python
adata = mr.datasets.toy_microarray()
model = mr.tl.fit(
    adata, design="~ condition", method="limma", layer=None, input_type="log_expression"
)
de = mr.tl.contrast(model, contrast=("condition", "treated", "control"))
```

Raw CEL/RMA processing and FASTQ alignment/quantification are upstream stages.
Quantifier import preserves estimated counts and effective lengths; estimated
counts are not silently rounded into raw integer counts.

## Designs, contrasts, and results

Use independent biological replicates; cells and technical libraries are not
independent bulk samples. Named comparisons require at least two samples in
each condition. Use `~ donor + condition` for paired studies or
`~ batch + condition` for batch adjustment. Confounded/rank-deficient and
saturated designs are rejected. Random-effect models are not implemented.

Formulaic builds the same labeled design for all three adapters. Named contrasts
in interaction designs are marginal contrasts averaged over observed covariates.
Pass a numeric coefficient vector to request a specific simple effect. Reuse
`tl.fit` results for additional contrasts.

Canonical result fields: `gene`, `log2_fold_change`, `statistic`, `p_value`,
`adj_p_value`, `method`, `contrast`, `status`, `reason`, and `change`. Native
backend columns are retained. `statistic_type` and `mean_expression_type`
identify their different meanings/units. Filtered and untestable genes stay in
the table with missing statistics and an explanation. Backend independent
filtering may yield a missing adjusted p-value, which is preserved.

- PyDESeq2: Wald tests; optional `shrink_coefficient` for a positive single-coefficient
  contrast, with shrunken LFC and SE saved separately from unshrunken statistics.
- edgePython: default QL, or `backend_options={'test': 'lrt'}` at fitting time.
  TREAT is requested at contrast time with `backend_options={'lfc': threshold}`.
  Signed sqrt(F/LR) is used for rankings; native F/LR is retained.
  TREAT does not report an F/LR statistic; its canonical statistic stays missing.
  Choose an explicit alternative ranking column for TREAT results.
- R limma via rpy2: `lmFit`, `contrasts.fit`, `eBayes`, and `topTable`. Pass
  `backend_options` to `lmFit` during fitting and to `eBayes` during contrast
  testing. For counts, `normalization_options` configures edgeR normalization and
  `voom_options` configures `voom`. The result records the R package versions.

`lfc_threshold` controls result labeling, not the statistical null hypothesis.
No automated majority-vote combination of backend p-values is provided.

## Annotation and functional scores

`annotation.map_ids` returns mapped/unmapped/ambiguous diagnostics without
duplicating the expression matrix. `annotation.annotate` adds `var` columns
and leaves stable gene IDs untouched. A custom table supports Ensembl, Entrez,
symbol, alias, or other identifiers through explicit column selection.
`annotation.reference("human")` loads the bundled GRCh38 v50 table and
`annotation.reference("mouse")` loads the bundled GRCm39 v39 table. Use
`release="v50"` or `release="v39"` to require a specific bundled release.
The derivation of the bundled gene lengths is undocumented.
TPM/FPKM always require an explicit length definition. CPM requires no mapping.

```python
import pandas as pd
import mRNA as mr

mr.annotation.annotate(adata, species="human")

gene_info = pd.read_csv("my_gene_info.csv.gz")
mr.annotation.annotate(adata, gene_info=gene_info, key_added="custom_symbol")
```

The custom DataFrame can use `ensembl` and `symbol` or the matching CSV headers
`Ensembl` and `Symbol`. Pass `from_id` and `to_id` for other column names.
When the selected reference supplies gene lengths, `annotate` writes them to
`adata.var["Length"]`, replacing any previous column of that name. Genes with
missing or conflicting lengths receive `NaN`. TPM, FPKM, and RPKM read
`adata.var["Length"]` by default and require a finite positive length for every
gene. The original lowercase column is supported when reading older objects.

Pass an Enrichr library name as `gene_sets` to `tl.ora`, `tl.gsea`, or
`tl.score_gene_sets`. GSEApy retrieves the library, and the analysis runs locally.
The default `organism` is `"Human"`. Select the appropriate catalog and library
for your data. Use `gseapy.get_library_name(organism="Human")` to list names.

```python
mr.tl.ora(adata, gene_sets="GO_Biological_Process_2023", gene_id_col="symbol")
mr.tl.gsea(adata, gene_sets="KEGG_2021_Human", gene_id_col="symbol")
```

The online library name, organism, and gene-set content hash are recorded.
For an online library, an omitted `resource_version` is labeled
`Enrichr:<organism>:<library>`, which identifies the source but does not pin its
contents. Local GMT files and custom `{term: [gene_ids]}` dictionaries are
also supported and require an explicit `resource_version`.

ORA uses the tested-gene background and supports separate up/
down sets. GSEA uses the full finite fitted-gene ranking. `gene_id_col='symbol'`
can select mapped annotation; mapping loss is recorded and duplicate ranks
require an explicit policy. Do not provide a significance-filtered ranking.

```python
ax = mr.pl.gsea_bubbleplot(adata, key="gsea", top_n=15, wrap_width=32)
ax = mr.pl.gsea(adata, key="gsea", term="HALLMARK_INTERFERON_GAMMA_RESPONSE")
```

The GSEA bubble plot shows NES by pathway. Color maps to the nominal p-value
and bubble area grows with the number of leading-edge genes. It shows the
lowest p-values first, with larger absolute NES first when p-values tie.
Set `wrap_width=None` to keep labels on a single line.

The classic single-term plot shows the running enrichment score above the gene
set hits and the rank color strip. Its layout follows the first
[GseaVis example](https://github.com/junjunlab/GseaVis#examples).

`tl.score_gene_sets` stores ssGSEA/GSVA scores in `obsm`. `tl.activity` uses
decoupler 2.x and an explicit TF/pathway network. These are sample-level scores,
not integer count matrices. `pp.remove_batch_effect` produces an explicitly
exploratory layer; differential expression should model batch covariates.

## Clustered gene expression

Cluster selected DE genes or variable genes once and use the same result for a
heatmap and a set of expression profiles. Use a log-expression layer or a
processed expression matrix. The two plot styles follow
[ClusterGVis](https://junjunlab.github.io/ClusterGvis-manual/basic-usage.html).

```python
de = mr.get.result(adata)
genes = de.loc[de["adj_p_value"] < 0.05].nsmallest(200, "adj_p_value")["gene"].tolist()
clusters = mr.tl.cluster_genes(
    adata,
    genes=genes,
    layer="logtpm",
    groupby="time",
    order=["0 h", "6 h", "12 h", "24 h"],
    n_clusters=4,
    method="ward",
)
fig = mr.pl.cluster(adata, ncols=2)
```

With `groupby`, replicate means define the ordered columns. Omit it to use
individual samples. Each gene is standardized across columns by default before
clustering. The heatmap groups rows by cluster and shows
cluster sizes. The line panels use the same cluster colors, with individual
genes as faint traces and the median as a bold line. The combined plot aligns
a compact median profile beside each heatmap block. Cluster assignments and
the plotted profiles are saved in
`adata.uns["mRNA"]["gene_clusters"]` and survive an h5ad round trip. Ward
linkage is quadratic in the number of genes, so use a selected gene set for
large datasets.

Use `method="ward"` for SciPy Ward hierarchical clustering,
`method="kmeans"` for R's `stats::kmeans` (10 starts), or `method="mfuzz"` for
Bioconductor Mfuzz. For the R methods, install `mRNA[cluster]` and set `seed`
for reproducible runs. Mfuzz also needs `BiocManager::install("Mfuzz")` in the
R used by rpy2. Its fuzzifier `m` is estimated by default. To specify it
explicitly, pass a finite value greater than 1.

```python
km = mr.tl.cluster_genes(
    adata,
    genes=genes,
    layer="logtpm",
    groupby="time",
    n_clusters=4,
    method="kmeans",
    seed=42,
    key_added="km",
)
fuzzy = mr.tl.cluster_genes(
    adata,
    genes=genes,
    layer="logtpm",
    groupby="time",
    n_clusters=4,
    method="mfuzz",
    seed=42,
    key_added="mfuzz",
)
memberships = adata.uns["mRNA"]["mfuzz"]["membership"]
fig = mr.pl.cluster(adata, key="mfuzz")
```

The Mfuzz table contains the highest-membership cluster and that membership
score for each gene. The full gene-by-cluster matrix includes every estimated
cluster, including any cluster for which no gene has its highest membership.
The plots use the highest-membership assignments.

For the ClusterGVis-style heatmap, install `mRNA[complex_heatmap]` and
draw the saved result with PyComplexHeatmap. It adds a sample color strip,
Ward trees within the saved clusters, and median panels connected to their
heatmap blocks. Set `show_trend=False` for the heatmap alone.

```python
fig = mr.pl.cluster_heatmap(adata)
fig.savefig("expression_clusters.pdf", bbox_inches="tight")
```

To try the same input as the ClusterGVis manual, load its public
[`exps.rda`](https://github.com/junjunlab/ClusterGVis/blob/main/data/exps.rda) in R
and run `write.csv(exps, "exps.csv")`. The CSV contains 3,767 gene profiles
across six developmental stages.

```python
import pandas as pd

expression = pd.read_csv("exps.csv", index_col=0).T
demo = mr.io.from_frames(
    expression, pd.DataFrame(index=expression.index), input_type="log_expression"
)
mr.tl.cluster_genes(demo, layer=None, n_clusters=8)
fig = mr.pl.cluster_heatmap(demo)
```

See the [PyComplexHeatmap documentation](https://dingwb.github.io/PyComplexHeatmap/build/html/notebooks/clustermap.html)
and the [ClusterGVis trend annotation example](https://junjunlab.github.io/ClusterGvis-manual/basic-usage.html#add-line-trend-anntation).

## Validation and scope

```sh
ruff check .
ruff format --check .
MPLBACKEND=Agg python -m pytest
python -m build
```

The tests cover data integrity, denominator/length handling, mapping ambiguity,
real optional backend calculations, effect direction, reusable contrasts,
enrichment backgrounds, gene-set scores, plots, and `.h5ad` round trips.
See `DESIGN.md`, `VALIDATION.md`, and the examples for details.

This first implementation targets the P0/P1 matrix-analysis workflow. Coexpression
networks, deconvolution, repeated-measures random effects, differential splicing,
cross-cohort meta-analysis, and survival/prediction modules remain explicit
future extensions, rather than unvalidated wrappers.
