"""Shared lazy access to the embedded R session."""

from contextlib import contextmanager
from threading import RLock

_R_LOCK = RLock()


@contextmanager
def runtime(*, method, extra):
    with _R_LOCK:
        try:
            from rpy2 import robjects as ro
        except (ImportError, OSError, ValueError) as exc:
            raise ImportError(
                f"{method} requires bulkscope[{extra}] and a working R installation. "
                "Set R_HOME before importing rpy2 to select R."
            ) from exc

        from rpy2.rinterface_lib.embedded import RRuntimeError

        with ro.default_converter.context():
            try:
                yield ro
            except RRuntimeError as exc:
                raise RuntimeError(f"R {method} analysis failed: {str(exc).strip()}") from exc


def package_versions(ro, *packages):
    require_namespace = ro.r["requireNamespace"]
    missing = [package for package in packages if not require_namespace(package, quietly=True)[0]]
    if missing:
        install = ", ".join(f'"{package}"' for package in missing)
        raise ImportError(
            f"Install the required packages in the R used by rpy2 with "
            f"BiocManager::install(c({install}))."
        )
    return {
        package: str(ro.r["as.character"](ro.r["packageVersion"](package))[0])
        for package in packages
    }
