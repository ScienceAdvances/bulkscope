"""R k-means and Bioconductor Mfuzz for gene expression profiles."""

import numpy as np

from ._r import package_versions, runtime


def fit(values, *, method, n_clusters, seed, m):
    with runtime(method=method, extra="cluster") as ro:
        from rpy2.robjects import numpy2ri

        packages = ("Mfuzz", "Biobase", "e1071") if method == "mfuzz" else ("stats",)
        params = {"r_packages": package_versions(ro, *packages), "seed": seed}
        converter = ro.default_converter + numpy2ri.converter
        run = ro.r("""
            function(x, method, k, seed, m) {
                old.kind <- RNGkind()
                old.seed <- get0(".Random.seed", envir=.GlobalEnv, inherits=FALSE)
                on.exit({
                    do.call(RNGkind, as.list(old.kind))
                    if (is.null(old.seed)) {
                        rm(".Random.seed", envir=.GlobalEnv)
                    } else {
                        assign(".Random.seed", old.seed, envir=.GlobalEnv)
                    }
                })
                set.seed(seed, kind="Mersenne-Twister", normal.kind="Inversion",
                         sample.kind="Rejection")
                if (method == "kmeans") {
                    algorithm <- if (k == nrow(x)) "Lloyd" else "Hartigan-Wong"
                    fitted <- stats::kmeans(x, centers=k, nstart=10, iter.max=100,
                                            algorithm=algorithm)
                    return(list(cluster=fitted$cluster, algorithm=algorithm))
                }
                # Mfuzz calls functions from its Depends packages without imports.
                # Bind them locally so the embedded session's search path stays intact.
                estimate <- Mfuzz::mestimate
                fuzz <- Mfuzz::mfuzz
                deps <- list2env(list(exprs=Biobase::exprs, cmeans=e1071::cmeans),
                                 parent=environment(fuzz))
                environment(estimate) <- deps
                environment(fuzz) <- deps
                eset <- Biobase::ExpressionSet(assayData=x)
                if (is.null(m)) m <- estimate(eset)
                if (k == 1L) {
                    return(list(cluster=rep(1L, nrow(x)), membership=matrix(1, nrow(x), 1), m=m))
                }
                fitted <- fuzz(eset, centers=k, m=m)
                list(cluster=fitted$cluster, membership=fitted$membership, m=m)
            }
        """)
        result = run(
            converter.py2rpy(values),
            method,
            n_clusters,
            seed,
            ro.NULL if m is None else m,
        )
        labels = np.array(result.rx2("cluster"), dtype=int)
        if method == "kmeans":
            params.update(nstart=10, algorithm=str(result.rx2("algorithm")[0]))
            return labels, None, params
        params["m"] = float(result.rx2("m")[0])
        membership = np.array(result.rx2("membership"), dtype=float)
        if not np.isfinite(membership).all() or not np.allclose(membership.sum(axis=1), 1):
            raise RuntimeError("R Mfuzz returned invalid memberships. Check the profiles and m.")
        return labels, membership, params
