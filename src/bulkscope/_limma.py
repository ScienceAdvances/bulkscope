"""In-process Bioconductor limma and edgeR through rpy2."""

import numpy as np
import pandas as pd

from ._r import package_versions, runtime


def _options(ro, converter, options, aliases):
    values = {}
    for key, value in options.items():
        name, transform = aliases.get(key, (key, None))
        if name in values:
            raise ValueError(f"Multiple values supplied for the R argument {name!r}.")
        if value is not None and transform is not None:
            value = transform(value)
        if isinstance(value, (list, tuple, pd.Series, pd.DataFrame, pd.Index)):
            value = np.asarray(value)
        values[name] = ro.NULL if value is None else converter.py2rpy(value)
    return ro.ListVector(values)


def fit(
    matrix,
    design,
    gene_names,
    *,
    counts,
    filter_expression,
    min_total_count,
    normalization_options,
    voom_options,
    backend_options,
):
    with runtime(method="limma", extra="limma") as ro:
        from rpy2.robjects import numpy2ri

        versions = package_versions(ro, *(("limma", "edgeR") if counts else ("limma",)))
        converter = ro.default_converter + numpy2ri.converter
        run = ro.r("""
            function(x, design, genes, samples, coefficients, counts, filter.expression,
                     min.total.count, normalization.options, voom.options, fit.options) {
                dimnames(x) <- list(genes, samples)
                dimnames(design) <- list(samples, coefficients)
                keep <- rep(TRUE, nrow(x))
                factors <- effective <- NULL
                if (counts) {
                    y <- edgeR::DGEList(x)
                    keep <- if (filter.expression) {
                        edgeR::filterByExpr(y, design=design, min.total.count=min.total.count)
                    } else {
                        rowSums(x) >= min.total.count
                    }
                    keep <- keep & rowSums(x) > 0
                    if (!any(keep)) return(list(keep=keep))
                    y <- y[keep, , keep.lib.sizes=TRUE]
                    normalize <- if ("normLibSizes" %in% getNamespaceExports("edgeR")) {
                        edgeR::normLibSizes
                    } else {
                        edgeR::calcNormFactors
                    }
                    y <- do.call(normalize, c(list(y), normalization.options))
                    factors <- y$samples$norm.factors
                    effective <- y$samples$lib.size * factors
                    args <- list(y$counts, design=design, lib.size=effective)
                    x <- do.call(limma::voom, c(args, voom.options))
                }
                fit <- do.call(limma::lmFit, c(list(x, design=design), fit.options))
                list(fit=fit, keep=keep, factors=factors, effective=effective)
            }
        """)
        result = run(
            converter.py2rpy(np.asarray(matrix.T, dtype=float)),
            converter.py2rpy(design.to_numpy(dtype=float)),
            ro.StrVector(gene_names),
            ro.StrVector(design.index),
            ro.StrVector([str(column) for column in design.columns]),
            counts,
            bool(filter_expression),
            float(min_total_count),
            _options(
                ro,
                converter,
                normalization_options,
                {
                    "ref_column": ("refColumn", lambda value: range(len(design))[value] + 1),
                    "logratio_trim": ("logratioTrim", None),
                    "sum_trim": ("sumTrim", None),
                    "do_weighting": ("doWeighting", None),
                    "a_cutoff": ("Acutoff", None),
                },
            ),
            _options(
                ro,
                converter,
                voom_options,
                {
                    "adaptive_span": ("adaptive.span", None),
                    "normalize_method": ("normalize.method", None),
                    "offset_prior": ("offset.prior", None),
                    "save_plot": ("save.plot", None),
                },
            ),
            _options(ro, converter, backend_options, {}),
        )
        keep = np.array(result.rx2("keep"), dtype=bool)
        if not keep.any():
            raise ValueError("No genes pass count expression filtering.")
        params = {"r_packages": versions}
        if counts:
            params.update(
                normalization=f"{normalization_options.get('method', 'TMM')}_voom",
                effective_library_sizes=np.array(result.rx2("effective")),
                norm_factors=np.array(result.rx2("factors")),
                voom_options=voom_options,
            )
        else:
            params["normalization"] = "processed_log_expression"
        return result.rx2("fit"), keep, params


def contrast(fit, vector, gene_names, options):
    with runtime(method="limma", extra="limma") as ro:
        from rpy2.robjects import numpy2ri

        converter = ro.default_converter + numpy2ri.converter
        run = ro.r("""
            function(fit, contrast, genes, options) {
                rownames(contrast) <- colnames(fit$coefficients)
                tested <- do.call(limma::eBayes,
                    c(list(limma::contrasts.fit(fit, contrasts=contrast)), options))
                table <- limma::topTable(tested, coef=1, number=Inf, sort.by="none",
                                         genelist=data.frame(gene=genes))
                list(fit=tested, table=table)
            }
        """)
        result = run(
            fit,
            converter.py2rpy(vector[:, None]),
            ro.StrVector(gene_names),
            _options(
                ro,
                converter,
                options,
                {
                    "stdev_coef_lim": ("stdev.coef.lim", None),
                    "winsor_tail_p": ("winsor.tail.p", None),
                },
            ),
        )
        native_table = result.rx2("table")
        table = pd.DataFrame(
            {
                name: np.array(native_table.rx2(name), dtype=float)
                for name in native_table.names
                if name != "gene"
            }
        )
        table["gene"] = list(native_table.rx2("gene"))
        # Preserve the columns from the previous backend alongside native R names.
        for name, source in {
            "log_fc": "logFC",
            "ave_expr": "AveExpr",
            "b": "B",
            "p_value": "P.Value",
            "adj_p_value": "adj.P.Val",
        }.items():
            table[name] = table[source]
        return result.rx2("fit"), table
