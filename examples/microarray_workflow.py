"""Processed microarray expression through R limma via rpy2 and GSEA."""

import bulkscope as bs

adata = bs.datasets.toy_microarray()
model = bs.tl.fit(
    adata, method="limma", design="~condition", input_type="log_expression", layer=None
)
de = bs.tl.contrast(model, contrast=("condition", "treated", "control"))
print(de[["gene", "log2_fold_change", "adj_p_value", "change"]].head())
