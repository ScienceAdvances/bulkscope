# bulkscope

Sample-level integration of bulk RNA, small RNA, proteomics and metabolomics.
Use `import bulkscope as bs`. The distribution, package and import all use the
single name `bulkscope`; no legacy import alias is provided.
Results are stored under `uns["bulkscope"]` and table provenance under `attrs["bulkscope"]`.
Install into a clean environment to avoid duplicate ownership of an old module.

See the [six-package guide and OmicVerse review](MULTIOMICS.zh-CN.md) and the
[offline example](examples/six_packages.py). `bs.multi.assay` labels a sample-by-feature
DataFrame with modality, scale and feature identifiers. Use `bs.multi.align` for
sample matching, `bs.multi.sample_table` for selected features and
`bs.multi.paired_changes` for within-donor comparisons. For already normalized
protein or metabolite intensities use `bs.multi.compare_abundance`.
Keep missing intensities as NA. The RNA workflow below also supports processed
expression microarrays and can run independently of the other five packages.

## Install

Python **3.10 or newer**. Python 3.12, 3.13, and 3.14 are covered by CI. This is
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

## RNA data model

- `AnnData.obs`: biological samples and their condition, batch, donor, or other covariates.
- `AnnData.var`: unique stable gene IDs, annotation, and explicitly sourced lengths.
- `AnnData.layers['counts']`: original nonnegative integer counts.
- `AnnData.layers['cpm'/'tpm'/...]`: derived representations, stored separately.
- `AnnData.X`: initial input or an explicitly selected active representation.
- `AnnData.obsm`: PCA/MDS coordinates and sample-level gene-set/activity scores.
- `AnnData.obsp`: sample correlations.
- `AnnData.uns['bulkscope']`: results and serializable parameters/backend provenance.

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
import bulkscope as bs

adata = bs.datasets.toy_counts()
bs.pp.qc(adata)
# Synthetic lengths are for this toy example; real data can supply quantified TPM.
bs.pp.tpm(adata, length_definition="synthetic example lengths")
bs.pp.log_transform(adata, layer="tpm", input_type="tpm", key_added="logtpm", base=2, pseudocount=1)
bs.tl.pca(adata, layer="logtpm", input_type="logtpm", n_components=5)
bs.tl.sample_correlation(adata, layer="logtpm", input_type="logtpm")

model = bs.tl.fit(
    adata, design="~ batch + condition", method="deseq2", layer="counts", input_type="counts"
)
de = bs.tl.contrast(model, contrast=("condition", "treated", "control"))

gene_sets = {"example_up": list(adata.var_names[:15])}
bs.tl.ora(adata, gene_sets=gene_sets, resource_version="example-v1", direction="up")
bs.tl.gsea(
    adata,
    gene_sets=gene_sets,
    resource_version="example-v1",
    seed=0,
    backend_options={"min_size": 5, "permutation_num": 100},
)

ax = bs.pl.volcano(adata)
bs.io.write(adata, "results/bulk.h5ad")
```

Swap `method='edgepython'` for TMM/QL GLM inference, or `method='limma'` for
TMM/voom followed by moderated t-tests in R. DESeq2 uses its own size factors.
Generic conversion of TPM/CPM into raw counts is not supported.

If TPM is already available as a DataFrame with samples in rows and genes in
columns, import it directly without recalculating TPM or logging it twice:

```python
adata_tpm = bs.io.from_frames(tpm, metadata, input_type="tpm")
bs.pp.log_transform(
    adata_tpm, layer=None, input_type="tpm", key_added="logtpm", base=2, pseudocount=1
)
bs.tl.pca(adata_tpm, layer="logtpm", input_type="logtpm", n_components=5)
```

Here `tpm` and `metadata` are user-supplied DataFrames. A TPM-only dataset
supports expression exploration; the count-based DE engines require separately
available original counts. See `examples/bulk_workflow.py` for the complete
workflow with both representations.

## Processed microarrays

```python
adata = bs.datasets.toy_microarray()
model = bs.tl.fit(
    adata, design="~ condition", method="limma", layer=None, input_type="log_expression"
)
de = bs.tl.contrast(model, contrast=("condition", "treated", "control"))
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

## Pairwise group comparisons and box plots

`tl.pairwise_tests` compares one gene between sample groups and returns a tidy
table; `pl.gene_expression` draws a box plot with significance brackets. By
default the test is a two-sided Wilcoxon rank-sum test, every pair of groups is
compared, and no multiple-testing correction is applied. For small samples the
exact conditional permutation distribution is used, including ties and zero
differences, matching R `stats::wilcox.test`; larger samples use the normal
approximation. Effect sizes and `stars` are included in the table.

```python
table = bs.tl.pairwise_tests(adata, gene=adata.var_names[0], groupby="condition", layer="logtpm")
ax = bs.pl.gene_expression(adata, gene=adata.var_names[0], groupby="condition", layer="logtpm")
```

Common options:

- `test`: `"wilcoxon"` (default) or `"t"`. Pass `test=None` to draw boxes
  without brackets. `equal_var=False` keeps Welch's t-test; `alternative`
  accepts `"two-sided"`, `"greater"`, or `"less"`.
- `paired=True`: paired Wilcoxon signed-rank or paired t-test. Samples are
  matched by their order of appearance within each group.
- `correction`: `"none"` (default), `"holm"`, `"bonferroni"`, or `"bh"`.
  Adjusted p-values are reported in `p_adj` and drive the annotations.
- `label_format`: `"p_star"` (default) prints the exact p-value plus stars,
  `"p"` prints only the p-value, and `"star"` prints stars only. Stars use
  `**** p < 0.0001`, `*** p < 0.001`, `** p < 0.01`, `* p < 0.05`, otherwise
  `ns`.
- `comparisons`: an explicit ordered list of `(group1, group2)` pairs to draw
  instead of all pairs. `order`: the complete group order; it also sets the
  pair order and x-axis order.
- `pl.boxplot(values, groups, ...)` provides the same statistics and brackets
  for arbitrary arrays without an AnnData object.

## Plot theme

Plots use a shared theme with an Okabe-Ito category palette, sequential and
diverging colour maps, and consistent fonts, spines, and significance colours.

```python
bs.pl.set_theme(palette=("#0072B2", "#D55E00"), font_size=10, grid=True)
with bs.pl.use_theme(up_color="#C0392B", tick_size=8):
    ax = bs.pl.volcano(adata)
bs.pl.reset_theme()
```

`set_theme` accepts `palette`, `sequential`, `diverging`, `up_color`,
`down_color`, `ns_color`, `grid_color`, `text_color`, `muted_color`,
`axis_color`, `significance_color`, `font_size`, `title_size`, `label_size`,
`tick_size`, `dpi`, `grid`, and `despine`. `get_theme()` returns the current
mapping. Unknown keys raise `KeyError`.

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
import bulkscope as bs

bs.annotation.annotate(adata, species="human")

gene_info = pd.read_csv("my_gene_info.csv.gz")
bs.annotation.annotate(adata, gene_info=gene_info, key_added="custom_symbol")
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
bs.tl.ora(adata, gene_sets="GO_Biological_Process_2023", gene_id_col="symbol")
bs.tl.gsea(adata, gene_sets="KEGG_2021_Human", gene_id_col="symbol")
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
ax = bs.pl.gsea_bubbleplot(adata, key="gsea", top_n=15, wrap_width=32)
ax = bs.pl.gsea(adata, key="gsea", term="HALLMARK_INTERFERON_GAMMA_RESPONSE")
```

The GSEA bubble plot shows NES by pathway. Color maps to the nominal p-value
and bubble area grows with the number of leading-edge genes. It shows the
lowest p-values first, with larger absolute NES first when p-values tie.
Set `wrap_width=None` to keep labels on a single line.

The classic single-term plot shows the running enrichment score above the gene
set hits and the rank color strip. Its layout follows the first
[GseaVis example](https://github.com/junjunlab/GseaVis#examples).

The enrichplot-style `pl.enrichment` draws ORA dot or bar plots from a stored
AnnData result or directly from a DataFrame returned by `bs.tl.ora`; dot
plots map GeneRatio to x, gene count to dot size, and -log10 adjusted p-value to
colour. `pl.gsea_dotplot` shows top terms by FDR, `pl.gsea_bubbleplot` maps
nominal p-values and leading-edge counts, `pl.gsea` draws a single running
score, and `pl.gsea_ridge` stacks running-score density ridges for top terms.

```python
bs.pl.enrichment(adata, key="ora", kind="dot", top_n=15)
bs.pl.gsea_ridge(adata, key="gsea", top_n=12)
```

`tl.ora`, `tl.gsea`, and `tl.score_gene_sets` dispatch on the type of their
first argument. An `AnnData` reads the stored DE table or named layer and
records results on the object; a pandas input (gene list/Index/Series or
one-column DataFrame for `tl.ora` / `tl.gsea`, a genes x samples DataFrame for
`tl.score_gene_sets`) runs the same framework-agnostic core directly and
returns DataFrames whose `attrs["bulkscope"]` carry the resolved provenance:

```python
ora = bs.tl.ora(["GENE1"], universe=universe, gene_sets="GO_Biological_Process_2023")
ranked = bs.tl.gsea(scores, gene_sets=gene_sets, resource_version="local-v1")
scores_table = bs.tl.score_gene_sets(
    genes_by_samples, gene_sets=gene_sets, method="ssgsea", resource_version="local-v1"
)
```

Dispatch uses `functools.singledispatch` on the first argument (`ora.register(AnnData)` etc.), so further containers can be added with `register`. `cellscope` and `perturbation` call `bs.tl` instead of duplicating the enrichment implementation; there is no `bs.enrich` namespace.

`tl.score_gene_sets` stores ssGSEA/GSVA scores in `obsm`. These are sample-level
scores, not integer count matrices. `pp.remove_batch_effect` produces an
explicitly exploratory layer; differential expression should model batch
covariates.

## Decoupler activity, networks, and differential activity

`tl.activity` runs one decoupler method (`ulm`, `mlm`, `viper`, `aucell`, `gsva`,
or `zscore`) on normalized expression with an explicit signed network and
stores scores in `obsm["activity_<method>"]`. `tl.network` retrieves a decoupler
resource (`collectri`, `dorothea`, `progeny`, `hallmark`, or `resource` with
`resource_name`) with source/target/weight columns, explicit resource version,
content hash, and in-memory caching; set `use_cache=False` or call
`tl.clear_network_cache()` to refetch.

```python
net = bs.tl.network("collectri", organism="human")
bs.tl.activity(
    adata,
    net,
    method="ulm",
    layer="logtpm",
    input_type="logtpm",
    resource_version=net.attrs["bulkscope"]["resource_version"],
)
bs.tl.consensus_activity(
    adata,
    net,
    methods=("ulm", "mlm", "viper", "aucell"),
    layer="logtpm",
    input_type="logtpm",
    key_added="activity_consensus",
)
```

`consensus_activity` combines at least two methods with
`decoupler.mt.consensus`; `backend_options` may be shared or a per-method
mapping. `tl.activity_de` tests every activity feature between sample groups
using the same pairwise-test contract and stores a long table with `feature`,
`group1`, `group2`, `p_value`, `p_adj`, group means, and `difference` in
`uns["bulkscope"]`. `pl.activity_heatmap` displays samples or group means from any
`obsm` score matrix. Sample-level activity requires normalized expression and
is distinct from contrast-level DE.

## Clustered gene expression

Cluster selected DE genes or variable genes once and use the same result for a
heatmap and a set of expression profiles. Use a log-expression layer or a
processed expression matrix. The two plot styles follow
[ClusterGVis](https://junjunlab.github.io/ClusterGvis-manual/basic-usage.html).

```python
de = bs.get.result(adata)
genes = de.loc[de["adj_p_value"] < 0.05].nsmallest(200, "adj_p_value")["gene"].tolist()
clusters = bs.tl.cluster_genes(
    adata,
    genes=genes,
    layer="logtpm",
    groupby="time",
    order=["0 h", "6 h", "12 h", "24 h"],
    n_clusters=4,
    method="ward",
)
fig = bs.pl.cluster(adata, ncols=2)
```

With `groupby`, replicate means define the ordered columns. Omit it to use
individual samples. Each gene is standardized across columns by default before
clustering. The heatmap groups rows by cluster and shows
cluster sizes. The line panels use the same cluster colors, with individual
genes as faint traces and the median as a bold line. The combined plot aligns
a compact median profile beside each heatmap block. Cluster assignments and
the plotted profiles are saved in
`adata.uns["bulkscope"]["gene_clusters"]` and survive an h5ad round trip. Ward
linkage is quadratic in the number of genes, so use a selected gene set for
large datasets.

Use `method="ward"` for SciPy Ward hierarchical clustering,
`method="kmeans"` for R's `stats::kmeans` (10 starts), or `method="mfuzz"` for
Bioconductor Mfuzz. For the R methods, install `bulkscope[cluster]` and set `seed`
for reproducible runs. Mfuzz also needs `BiocManager::install("Mfuzz")` in the
R used by rpy2. Its fuzzifier `m` is estimated by default. To specify it
explicitly, pass a finite value greater than 1.

```python
km = bs.tl.cluster_genes(
    adata,
    genes=genes,
    layer="logtpm",
    groupby="time",
    n_clusters=4,
    method="kmeans",
    seed=42,
    key_added="km",
)
fuzzy = bs.tl.cluster_genes(
    adata,
    genes=genes,
    layer="logtpm",
    groupby="time",
    n_clusters=4,
    method="mfuzz",
    seed=42,
    key_added="mfuzz",
)
memberships = adata.uns["bulkscope"]["mfuzz"]["membership"]
fig = bs.pl.cluster(adata, key="mfuzz")
```

The Mfuzz table contains the highest-membership cluster and that membership
score for each gene. The full gene-by-cluster matrix includes every estimated
cluster, including any cluster for which no gene has its highest membership.
The plots use the highest-membership assignments.

For the ClusterGVis-style heatmap, install `bulkscope[complex_heatmap]` and
draw the saved result with PyComplexHeatmap. It adds a sample color strip,
Ward trees within the saved clusters, and median panels connected to their
heatmap blocks. Set `show_trend=False` for the heatmap alone.

```python
fig = bs.pl.cluster_heatmap(adata)
fig.savefig("expression_clusters.pdf", bbox_inches="tight")
```

To try the same input as the ClusterGVis manual, load its public
[`exps.rda`](https://github.com/junjunlab/ClusterGVis/blob/main/data/exps.rda) in R
and run `write.csv(exps, "exps.csv")`. The CSV contains 3,767 gene profiles
across six developmental stages.

```python
import pandas as pd

expression = pd.read_csv("exps.csv", index_col=0).T
demo = bs.io.from_frames(
    expression, pd.DataFrame(index=expression.index), input_type="log_expression"
)
bs.tl.cluster_genes(demo, layer=None, n_clusters=8)
fig = bs.pl.cluster_heatmap(demo)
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
