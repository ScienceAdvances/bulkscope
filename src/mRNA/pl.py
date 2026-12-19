"""Matplotlib plots that return native axes/figures without saving implicitly."""

import numpy as np
import pandas as pd

from ._core import dependency, require_adata
from ._stats import (
    format_p_value,
    normalize_label_format,
    normalize_method,
    pairwise_groups,
    resolve_levels,
)
from ._theme import color_cycle
from .get import expression as expression_frame
from .get import result


def _axes(ax=None, figsize=(5, 4)):
    plt = dependency("matplotlib.pyplot", "plot")
    return ax if ax is not None else plt.subplots(figsize=figsize)[1]


def volcano(adata, *, key="de", alpha=0.05, lfc_threshold=0, ax=None):
    from .tl import label_significance

    table = label_significance(result(adata, key), alpha=alpha, lfc_threshold=lfc_threshold)
    ax = _axes(ax)
    for label, color in {"NS": "#999999", "Up": "#D55E00", "Down": "#0072B2"}.items():
        rows = table[table.change.eq(label)]
        ax.scatter(
            rows.log2_fold_change,
            -np.log10(rows.adj_p_value.clip(lower=np.finfo(float).tiny)),
            s=12,
            color=color,
            alpha=0.65,
            label=label,
            rasterized=True,
        )
    ax.axhline(-np.log10(alpha), ls="--", color="#555555", lw=0.8)
    if lfc_threshold:
        for x in (-lfc_threshold, lfc_threshold):
            ax.axvline(x, ls="--", color="#555555", lw=0.8)
    ax.set(xlabel="Log2 fold change", ylabel="−log10 adjusted p-value")
    ax.legend(frameon=False)
    return ax


def ma(adata, *, key="de", alpha=0.05, ax=None):
    table = result(adata, key)
    ax = _axes(ax)
    colors = np.where(table.adj_p_value.lt(alpha), "#D55E00", "#999999")
    ax.scatter(
        table.mean_expression, table.log2_fold_change, c=colors, s=12, alpha=0.6, rasterized=True
    )
    ax.axhline(0, color="#555555", lw=0.8)
    kind = table.mean_expression_type.iloc[0]
    ax.set(xlabel=kind.replace("_", " "), ylabel="Log2 fold change")
    return ax


def embedding(adata, *, basis="X_pca", color=None, components=(0, 1), ax=None):
    require_adata(adata)
    coords = np.asarray(adata.obsm[basis])
    if min(components) < 0 or max(components) >= coords.shape[1]:
        raise ValueError("Requested embedding components are unavailable.")
    ax = _axes(ax)
    if color is None:
        ax.scatter(coords[:, components[0]], coords[:, components[1]], s=35)
    elif pd.api.types.is_numeric_dtype(adata.obs[color]):
        points = ax.scatter(
            coords[:, components[0]], coords[:, components[1]], c=adata.obs[color], s=35
        )
        ax.figure.colorbar(points, ax=ax, label=color)
    else:
        for level in pd.unique(adata.obs[color]):
            mask = adata.obs[color].eq(level).to_numpy()
            ax.scatter(
                coords[mask, components[0]], coords[mask, components[1]], label=str(level), s=35
            )
        ax.legend(title=color, frameon=False)
    ax.set(
        xlabel=f"{basis.removeprefix('X_').upper()} {components[0] + 1}",
        ylabel=f"{basis.removeprefix('X_').upper()} {components[1] + 1}",
    )
    return ax


def heatmap(adata, *, genes, layer, zscore=False, cluster_samples=False, ax=None):
    table = expression_frame(adata, layer=layer).loc[:, list(genes)]
    if cluster_samples:
        from scipy.cluster.hierarchy import leaves_list, linkage

        table = table.iloc[leaves_list(linkage(table.to_numpy(), method="average"))]
    values = table.to_numpy().T
    if zscore:
        std = values.std(axis=1, keepdims=True)
        values = (values - values.mean(axis=1, keepdims=True)) / np.where(std > 0, std, 1)
    ax = _axes(ax, figsize=(7, max(3, len(genes) * 0.25)))
    image = ax.imshow(values, aspect="auto", cmap="RdBu_r" if zscore else "viridis")
    ax.set_xticks(np.arange(len(table)), table.index, rotation=90)
    ax.set_yticks(np.arange(len(table.columns)), table.columns)
    ax.figure.colorbar(image, ax=ax, label="Gene z-score" if zscore else layer)
    return ax


def _cluster_profiles(adata, key):
    groups = result(adata, key)
    entry = adata.uns["mRNA"][key]
    params = entry["parameters"]
    labels = params["profile_labels"]
    label = "Gene z-score" if params["zscore"] else "Expression"
    palette = [
        "#365F83",
        "#A65B44",
        "#48776E",
        "#8B587F",
        "#94723C",
        "#5C698E",
        "#5F7644",
        "#96556A",
        "#467A8B",
        "#816250",
    ]
    colors = dependency("matplotlib.colors", "plot").ListedColormap(palette)
    return groups, entry["profiles"], labels, label, colors


def _cluster_image_style(profiles, zscore):
    if not zscore:
        return {"cmap": "viridis", "vmin": profiles.min(), "vmax": profiles.max()}
    colors = dependency("matplotlib.colors", "plot")
    cmap = colors.LinearSegmentedColormap.from_list(
        "cluster_zscore", ["#294E85", "#96B5D0", "#F8F5EF", "#E5A18B", "#A6383E"]
    )
    limit = max(1, np.abs(profiles).max())
    return {"cmap": cmap, "vmin": -limit, "vmax": limit}


def _draw_cluster_traces(ax, values, x, color, zscore):
    collections = dependency("matplotlib.collections", "plot")
    segments = np.stack([np.broadcast_to(x, values.shape), values], axis=-1)
    ax.add_collection(
        collections.LineCollection(
            segments,
            colors="#7A838D",
            alpha=min(0.25, 1.4 / np.sqrt(len(values))),
            linewidths=0.55,
        )
    )
    ax.plot(x, np.median(values, axis=0), color=color, lw=2, solid_capstyle="round")
    ax.autoscale_view()
    if zscore:
        ax.axhline(0, color="#D5DADD", lw=0.65, zorder=0)
    ax.tick_params(length=0, labelsize=9, pad=5, colors="#43505C")
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#CAD1D6")
    ax.spines[["bottom", "left"]].set_linewidth(0.65)


def cluster(adata, *, key="gene_clusters", ncols=3):
    """Draw one panel per cluster with gene traces and the cluster median."""
    plt = dependency("matplotlib.pyplot", "plot")
    table, profiles, labels, label, colors = _cluster_profiles(adata, key)
    if not isinstance(ncols, (int, np.integer)) or ncols < 1:
        raise ValueError("ncols must be a positive integer.")
    cluster_ids = table.cluster.unique()
    ncols = min(ncols, len(cluster_ids))
    nrows = (len(cluster_ids) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows,
        ncols,
        squeeze=False,
        sharey=True,
        layout="constrained",
        figsize=(max(3.7, 3.8 * ncols), 2.55 * nrows),
    )
    x = np.arange(len(labels))
    for ax, cluster in zip(axes.flat, cluster_ids):
        values = profiles[table.cluster.eq(cluster).to_numpy()]
        color = colors((cluster - 1) % colors.N)
        _draw_cluster_traces(ax, values, x, color, label == "Gene z-score")
        ax.set_xticks(x, labels, rotation=35, ha="right")
        ax.set_title(
            f"C{cluster}  ·  {len(values)} genes",
            color="#293645",
            loc="left",
            fontsize=10,
            fontweight="bold",
            pad=10,
        )
    for ax in axes.flat[len(cluster_ids) :]:
        ax.set_visible(False)
    fig.supylabel(label)
    return fig


def cluster_heatmap(adata, *, key="gene_clusters", show_trend=True):
    """Draw a PyComplexHeatmap with stage colors, split trees, and optional medians.

    Uses the saved cluster memberships and column order. Ward dendrograms order
    rows within each saved cluster.
    """
    pch = dependency("PyComplexHeatmap", "complex_heatmap")
    plt = dependency("matplotlib.pyplot", "plot")
    mpl_colors = dependency("matplotlib.colors", "plot")
    patches = dependency("matplotlib.patches", "plot")
    table, profiles, labels, label, colors = _cluster_profiles(adata, key)
    data = pd.DataFrame(profiles, index=table.gene, columns=labels)
    groups = pd.Series(table.cluster.to_numpy(), index=data.index, name="Cluster")
    clusters = list(table.cluster.unique())
    label_colors = {
        name: tuple(0.44 + 0.56 * np.array(colors(i % colors.N)[:3]))
        for i, name in enumerate(labels)
    }
    top = pch.HeatmapAnnotation(
        Stage=pch.anno_simple(pd.Series(labels, index=labels), colors=label_colors, height=2.8),
        axis=1,
        legend=False,
        plot_legend=False,
        label_kws={"visible": False},
        verbose=0,
    )
    zscore = label == "Gene z-score"
    style = _cluster_image_style(profiles, zscore)
    longest_label = max(map(len, labels))
    width = max(6.3 if show_trend else 4.9, (2.55 if show_trend else 1.2) + 0.34 * len(labels))
    height = max(5.0, 2.5 + 0.78 * len(clusters)) + 0.05 * longest_label
    fig, parent = plt.subplots(figsize=(width, height))
    top_margin = min(0.31, (0.25 + 0.07 * longest_label) / height)
    fig.subplots_adjust(
        left=0.12, right=0.665 if show_trend else 0.87, bottom=0.09, top=1 - top_margin
    )
    heatmap = pch.ClusterMapPlotter(
        data=data,
        top_annotation=top,
        row_split=groups,
        row_split_order=clusters,
        row_split_gap=1.05,
        row_cluster=True,
        row_cluster_method="ward",
        row_dendrogram=True,
        row_dendrogram_size=9,
        tree_kws={"colors": "#354452", "linewidth": 0.38},
        col_cluster=False,
        show_rownames=False,
        show_colnames=False,
        rasterized=True,
        legend=False,
        plot=False,
        verbose=0,
        **style,
    )
    heatmap.plot(ax=parent)
    annotation = heatmap.ax_top_annotation
    for i, name in enumerate(labels):
        annotation.text(
            (i + 0.5) / len(labels),
            1.18,
            name,
            transform=annotation.transAxes,
            rotation=42,
            rotation_mode="anchor",
            ha="left",
            va="bottom",
            color="#263442",
            fontsize=9,
        )

    x = np.arange(len(labels))
    medians = data.groupby(groups, sort=False).median()
    lo, hi = medians.to_numpy().min(), medians.to_numpy().max()
    if zscore:
        lo, hi = min(0, lo), max(0, hi)
    padding = max((hi - lo) * 0.14, np.finfo(float).eps * max(1, abs(lo), abs(hi)) * 16)
    body = heatmap.ax_heatmap
    body_box = body.get_position()
    for i, (cluster, block, dendrogram) in enumerate(
        zip(clusters, heatmap.heatmap_axes[:, 0], heatmap.ax_row_dendrogram_axes, strict=True)
    ):
        color = colors((cluster - 1) % colors.N)
        dendrogram.text(
            -0.33,
            0.5,
            f"C{cluster}",
            transform=dendrogram.transAxes,
            ha="right",
            va="center",
            color="#263442",
            fontsize=9,
            fontweight="bold",
        )
        strip = block.inset_axes([1.015, 0, 0.065, 1])
        strip.set_facecolor(color)
        strip.set_xticks([])
        strip.set_yticks([])
        strip.spines[:].set_visible(False)
        count = int(groups.eq(cluster).sum())
        strip.text(
            0.5,
            0.5,
            f"{count}",
            rotation=90,
            ha="center",
            va="center",
            color="white",
            fontsize=8,
            clip_on=True,
        )
        if show_trend:
            card_height = 0.78 / len(clusters)
            center = 1 - (i + 0.5) / len(clusters)
            bottom = center - card_height / 2
            row = block.get_position()
            row_bottom = (row.y0 - body_box.y0) / body_box.height
            row_top = (row.y1 - body_box.y0) / body_box.height
            connector = patches.Polygon(
                [(1.08, row_bottom), (1.16, bottom), (1.16, bottom + card_height), (1.08, row_top)],
                facecolor=color,
                edgecolor="none",
                alpha=0.15,
                clip_on=False,
                transform=body.transAxes,
            )
            body.add_patch(connector)
            trend = body.inset_axes([1.16, bottom, 0.4, card_height])
            trend.plot(x, medians.loc[cluster], color=color, lw=1.7, solid_capstyle="round")
            if zscore:
                trend.axhline(0, color="#D7DCDF", lw=0.55, zorder=0)
            trend.set(
                xlim=(-0.25, len(x) - 0.75),
                ylim=(lo - padding, hi + padding),
                xticks=[],
                yticks=[],
                facecolor="#FBFAF8",
            )
            trend.spines[:].set_color("#DADFE1")
            trend.spines[:].set_linewidth(0.55)

    colorbar_ax = fig.add_axes([0.31, 0.047, 0.27, 0.013])
    scalar = plt.cm.ScalarMappable(
        norm=mpl_colors.Normalize(style["vmin"], style["vmax"]),
        cmap=style["cmap"],
    )
    colorbar = fig.colorbar(scalar, cax=colorbar_ax, orientation="horizontal")
    colorbar.set_label(label, size=9)
    colorbar.ax.tick_params(length=2, labelsize=8, color="#687580")
    colorbar.outline.set_visible(False)
    return fig


def correlation(adata, *, key="sample_correlation", ax=None):
    values = np.asarray(adata.obsp[key])
    ax = _axes(ax, figsize=(6, 5))
    image = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(adata.n_obs), adata.obs_names, rotation=90)
    ax.set_yticks(np.arange(adata.n_obs), adata.obs_names)
    ax.figure.colorbar(image, ax=ax, label="Sample correlation")
    return ax


def qc(adata):
    require_adata(adata)
    plt = dependency("matplotlib.pyplot", "plot")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    input_type = adata.uns["mRNA"]["qc"]["parameters"]["input_type"]
    if input_type in {"counts", "estimated_counts"}:
        columns, labels = ("total_counts", "n_genes_detected"), ("Library size", "Detected genes")
    else:
        columns, labels = (
            ("expression_median", "expression_std"),
            ("Median expression", "Expression SD"),
        )
    for ax, column, label in zip(axes, columns, labels, strict=True):
        ax.bar(np.arange(adata.n_obs), adata.obs[column], color="#0072B2")
        ax.set_xticks(np.arange(adata.n_obs), adata.obs_names, rotation=90)
        ax.set_ylabel(label)
    return fig


def _draw_brackets(ax, table, levels, values, label_format):
    label_format = normalize_label_format(label_format)
    y_min, y_max = float(np.min(values)), float(np.max(values))
    span = y_max - y_min
    if not np.isfinite(span) or span <= 0:
        span = max(abs(y_max), 1.0)
    base = y_max + 0.07 * span
    step = 0.115 * span
    tick = 0.022 * span
    positions = {level: index + 1 for index, level in enumerate(levels)}
    occupied = []
    top = base
    for row in table.itertuples(index=False):
        first, second = positions[row.group1], positions[row.group2]
        x1, x2 = min(first, second), max(first, second)
        level_index = 0
        while level_index < len(occupied) and any(
            not (x2 < left or x1 > right) for left, right in occupied[level_index]
        ):
            level_index += 1
        if level_index == len(occupied):
            occupied.append([])
        occupied[level_index].append((x1, x2))
        y = base + level_index * step
        top = max(top, y)
        ax.plot(
            [x1, x1, x2, x2],
            [y - tick, y, y, y - tick],
            color="#4A5560",
            lw=0.9,
            clip_on=False,
            zorder=4,
        )
        ax.text(
            (x1 + x2) / 2,
            y + 0.012 * span,
            format_p_value(row.p_adj, label_format),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#2F3740",
            zorder=5,
        )
    low, high = ax.get_ylim()
    ax.set_ylim(low, max(high, top + 0.14 * span))


def boxplot(
    values,
    groups,
    *,
    test="wilcoxon",
    paired=False,
    correction="none",
    comparisons=None,
    order=None,
    label_format="p_star",
    alternative="two-sided",
    equal_var=False,
    palette=None,
    jitter=0.09,
    point_size=16,
    width=0.58,
    xlabel=None,
    ylabel=None,
    title=None,
    ax=None,
):
    """Box-and-jitter plot with optional ggpubr-style significance brackets.

    ``values`` and ``groups`` are aligned one-dimensional arrays or pandas
    objects. By default every pair of groups is compared with a two-sided
    Wilcoxon rank-sum test and no multiple-testing correction is applied. Set
    ``test=None`` to skip testing, ``paired=True`` for matched observations
    aligned in input order, and ``comparisons=[('ctrl', 'high'), ...]`` to test
    and draw only the listed pairs in the given order. Brackets label both the
    adjusted p-value and its significance stars unless ``label_format`` selects
    ``'p'`` or ``'star'``. Missing values are dropped; non-finite values stay
    out of boxes, points, and tests.
    """
    method = None if test is None else normalize_method(test)
    values_array = np.asarray(values, dtype=float).reshape(-1)
    groups_array = np.asarray(groups).reshape(-1)
    if values_array.size != groups_array.size:
        raise ValueError("values and groups must have the same length.")
    if not values_array.size:
        raise ValueError("values is empty.")
    keep = np.isfinite(values_array)
    finite_values, finite_groups = values_array[keep], groups_array[keep]
    if not finite_values.size:
        raise ValueError("No finite values remain after dropping missing observations.")
    levels = resolve_levels(finite_groups, order)
    grouped = [finite_values[finite_groups == level] for level in levels]
    table = None
    if method is not None:
        table = pairwise_groups(
            values_array,
            groups_array,
            method=method,
            paired=paired,
            correction=correction,
            comparisons=comparisons,
            order=order,
            alternative=alternative,
            equal_var=equal_var,
        )

    colors = list(palette) if palette is not None else color_cycle(len(levels))
    if len(colors) < len(levels):
        raise ValueError("palette must provide at least one color per group.")
    colors_module = dependency("matplotlib.colors", "plot")
    ax = _axes(ax, figsize=(max(3.6, 0.95 * len(levels) + 2.0), 4.2))
    positions = np.arange(1, len(levels) + 1)
    boxes = ax.boxplot(
        grouped,
        positions=positions,
        widths=width,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#2F3740", "linewidth": 1.3},
        whiskerprops={"color": "#5C6773", "linewidth": 1.0},
        capprops={"color": "#5C6773", "linewidth": 1.0},
        boxprops={"linewidth": 1.0},
    )
    rng = np.random.default_rng(0)
    for index, (group_values, box) in enumerate(zip(grouped, boxes["boxes"], strict=True)):
        color = colors[index]
        box.set_facecolor(colors_module.to_rgba(color, 0.28))
        box.set_edgecolor(color)
        offsets = (
            rng.uniform(-jitter, jitter, size=len(group_values))
            if jitter
            else np.zeros(len(group_values))
        )
        ax.scatter(
            positions[index] + offsets,
            group_values,
            s=point_size,
            color=colors_module.to_rgba(color, 0.9),
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )
    ax.set_xticks(positions, [str(level) for level in levels])
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    if table is not None:
        _draw_brackets(ax, table, levels, finite_values, label_format)
    return ax


def gene_expression(
    adata,
    *,
    gene,
    groupby,
    layer=None,
    order=None,
    test="wilcoxon",
    paired=False,
    correction="none",
    comparisons=None,
    label_format="p_star",
    alternative="two-sided",
    equal_var=False,
    palette=None,
    ax=None,
):
    """Expression box plot for one gene with ggpubr-style significance labels.

    Two groups draw one bracket; more groups compare every pair by default.
    Pass ``comparisons`` to restrict the brackets (and their order) and
    ``test=None`` to draw boxes without tests. With ``paired=True`` samples are
    matched by their order of appearance within each group.
    """
    if gene not in adata.var_names:
        raise KeyError(f"Gene {gene!r} is not present in var_names.")
    if groupby not in adata.obs:
        raise KeyError(f"Grouping column {groupby!r} is not present in obs.")
    values = expression_frame(adata, layer=layer)[gene]
    return boxplot(
        values.to_numpy(dtype=float),
        adata.obs[groupby].to_numpy(),
        test=test,
        paired=paired,
        correction=correction,
        comparisons=comparisons,
        order=order,
        label_format=label_format,
        alternative=alternative,
        equal_var=equal_var,
        palette=palette,
        xlabel=str(groupby),
        ylabel=None if layer is None else str(layer),
        title=str(gene),
        ax=ax,
    )


def enrichment(adata, *, key="ora", top_n=15, kind="dot", ax=None):
    if top_n < 1 or kind not in {"dot", "bar"}:
        raise ValueError("Use top_n >= 1 and kind='dot' or 'bar'.")
    table = result(adata, key)
    ax = _axes(ax, figsize=(6, max(3, min(top_n, len(table)) * 0.3)))
    if table.empty:
        ax.text(0.5, 0.5, "No enrichment results", transform=ax.transAxes, ha="center")
        return ax
    pcol = "Adjusted P-value" if "Adjusted P-value" in table else "FDR q-val"
    table = table.sort_values(pcol).head(top_n).iloc[::-1]
    x = -np.log10(pd.to_numeric(table[pcol]).clip(lower=np.finfo(float).tiny))
    y = np.arange(len(table))
    if kind == "bar":
        ax.barh(y, x, color="#0072B2")
    else:
        ax.scatter(x, y, s=60, c=x, cmap="viridis")
    ax.set_yticks(y, table.Term)
    ax.set_xlabel("−log10 adjusted p-value")
    return ax


def _gsea_labels(terms, wrap_width):
    labels = []
    for term in terms.astype(str):
        if wrap_width is not None and len(term) > wrap_width:
            # Prefer spaces or underscores, while keeping each label to two lines.
            cut = max(
                term.rfind(" ", 0, wrap_width + 1),
                term.rfind("_", 0, wrap_width) + 1,
            )
            cut = cut or wrap_width
            term = f"{term[:cut].rstrip()}\n{term[cut:].lstrip()}"
        labels.append(term)
    return labels


def gsea_dotplot(adata, *, key="gsea", top_n=15, wrap_width=35, ax=None):
    """Plot top GSEA terms by FDR, with NES on x and FDR driving color and size.

    Long labels split once at or before wrap_width characters. Set it to None
    to keep labels on one line. Reported zero FDRs are plotted one log unit
    beyond the strongest finite score, or at 1 if all FDRs are zero.
    """
    if top_n < 1 or (wrap_width is not None and wrap_width < 1):
        raise ValueError("Use top_n >= 1 and wrap_width >= 1 or None.")
    table = result(adata, key)
    columns = ["Term", "NES", "FDR q-val"]
    if not set(columns).issubset(table.columns):
        raise ValueError("GSEA dot plots require Term, NES, and FDR q-val columns.")
    table = table[columns].copy()
    table["NES"] = pd.to_numeric(table["NES"], errors="coerce")
    table["FDR q-val"] = pd.to_numeric(table["FDR q-val"], errors="coerce")
    table = table.loc[np.isfinite(table.NES) & table["FDR q-val"].between(0, 1)]
    table = table.sort_values("FDR q-val", kind="stable").head(top_n).iloc[::-1]

    use_default_layout = ax is None
    ax = _axes(ax, figsize=(9, max(3, 1.5 + 0.45 * len(table))))
    ax.set_xlabel("NES")
    if table.empty:
        ax.text(0.5, 0.5, "No plottable GSEA results", transform=ax.transAxes, ha="center")
        return ax

    fdr = table["FDR q-val"]
    score = -np.log10(fdr.where(fdr.gt(0)))
    strongest = score.max()
    zero_level = strongest + 1 if pd.notna(strongest) else 1
    score = score.fillna(zero_level)
    y = np.arange(len(table))
    ax.axvline(0, color="#777777", lw=0.8, ls="--", zorder=0)
    points = ax.scatter(
        table.NES, y, c=score, s=35 + 145 * score / max(score.max(), 1), cmap="viridis"
    )
    ax.set_yticks(y, _gsea_labels(table.Term, wrap_width))
    ax.set_ylim(-0.65, len(table) - 0.35)
    colorbar = ax.figure.colorbar(points, ax=ax, label="−log10(FDR q-value)")
    if fdr.eq(0).any():
        ticks = sorted({tick for tick in colorbar.get_ticks() if score.min() <= tick < zero_level})
        if fdr.gt(0).any() and not ticks:
            ticks = [strongest]
        tick_labels = [f"{tick:g}" for tick in ticks] + ["0 FDR"]
        colorbar.set_ticks([*ticks, zero_level], labels=tick_labels)
    if use_default_layout:
        ax.figure.tight_layout()
    return ax


def gsea_bubbleplot(adata, *, key="gsea", top_n=15, wrap_width=32, ax=None):
    """Plot NES by term, using nominal p-value for color and leading-edge count for area.

    The smallest nominal p-values are shown first, breaking ties by absolute NES.
    Leading-edge counts come from GSEApy's Tag % numerator or Lead_genes list.
    """
    if top_n < 1 or (wrap_width is not None and wrap_width < 1):
        raise ValueError("Use top_n >= 1 and wrap_width >= 1 or None.")
    table = result(adata, key)
    if not {"Term", "NES", "NOM p-val"}.issubset(table):
        raise ValueError("GSEA bubble plots require Term, NES, and NOM p-val columns.")
    if not {"Tag %", "Lead_genes"}.intersection(table):
        raise ValueError(
            "GSEA bubble plots require Tag % or Lead_genes to count leading-edge genes."
        )

    counts = pd.Series(np.nan, index=table.index)
    if "Tag %" in table:
        fraction = table["Tag %"].astype("string").str.extract(r"^\s*(\d+)\s*/\s*\d+\s*$")[0]
        counts = pd.to_numeric(fraction, errors="coerce").astype(float)
    if "Lead_genes" in table:
        genes = table["Lead_genes"].astype("string")
        listed_counts = genes.str.count(r"[^;\s][^;]*")
        counts = counts.fillna(listed_counts)
    table = pd.DataFrame(
        {
            "term": table["Term"],
            "nes": pd.to_numeric(table["NES"], errors="coerce"),
            "p": pd.to_numeric(table["NOM p-val"], errors="coerce"),
            "count": counts,
        }
    )
    table = table.loc[
        table.term.notna() & np.isfinite(table.nes) & table.p.between(0, 1) & table["count"].gt(0)
    ].assign(abs_nes=lambda rows: rows.nes.abs())
    table = table.sort_values(["p", "abs_nes"], ascending=[True, False]).head(top_n)

    own_axes = ax is None
    ax = _axes(ax, figsize=(8.5, max(2.9, 1.5 + 0.39 * len(table))))
    ax.set_xlabel("NES")
    if table.empty:
        ax.text(0.5, 0.5, "No plottable GSEA results", transform=ax.transAxes, ha="center")
        return ax

    colors = dependency("matplotlib.colors", "plot")
    lines = dependency("matplotlib.lines", "plot")
    counts = table["count"].to_numpy()
    area_per_gene = 155 / counts.max()
    y = np.arange(len(table))
    ax.axvline(0, color="#677383", lw=0.9, ls="--", zorder=1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E5EAEF", lw=0.8)
    norm = colors.Normalize(vmin=0, vmax=table.p.max() or 1)
    points = ax.scatter(
        table.nes,
        y,
        c=table.p,
        s=24 + area_per_gene * counts,
        cmap="viridis",
        norm=norm,
        edgecolors="#344252",
        linewidths=0.55,
        zorder=2,
    )
    ax.set_yticks(y, _gsea_labels(table.term, wrap_width))
    ax.set_ylim(len(table) - 0.5, -0.65)
    ax.margins(x=0.16)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#B0BAC4")

    count_levels = np.unique(np.quantile(counts, [0, 0.5, 1], method="nearest"))
    handles = [
        lines.Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="#E2E8F0",
            markeredgecolor="#344252",
            markeredgewidth=0.55,
            markersize=np.sqrt(24 + area_per_gene * count),
            label=f"{count:g}",
        )
        for count in count_levels
    ]
    ax.legend(
        handles=handles,
        title="Leading-edge genes",
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncols=len(handles),
        frameon=False,
        borderaxespad=0,
    )
    colorbar = ax.figure.colorbar(points, ax=ax, label="Nominal p-value", pad=0.04, fraction=0.055)
    if table.p.eq(0).all():
        colorbar.set_ticks([0])
    if own_axes:
        ax.figure.tight_layout()
    return ax


def gsea(adata, *, term, key="gsea", ax=None):
    """Plot the running enrichment score over a separate hit and rank strip."""
    profiles = adata.uns["mRNA"][key]["profiles"]
    profile = next((x for x in profiles.values() if x["term"] == term), None)
    if profile is None:
        raise KeyError(f"No enrichment profile for {term!r}.")
    if ax is None:
        plt = dependency("matplotlib.pyplot", "plot")
        _, (ax, strip) = plt.subplots(
            2,
            figsize=(7, 3.9),
            sharex=True,
            gridspec_kw={"height_ratios": [5, 1], "hspace": 0.06},
            layout="constrained",
        )
    else:
        axes_grid = dependency("mpl_toolkits.axes_grid1", "plot")
        divider = axes_grid.make_axes_locatable(ax)
        strip = divider.append_axes("bottom", size="20%", pad=0.09, sharex=ax)

    values = profile["running_score"]
    hits = np.asarray(profile["hits"]) + 1
    ranks = np.arange(1, len(values) + 1)
    ax.axhline(0, color="#687584", lw=0.9, ls="--")
    ax.plot(ranks, values, color="#127C71", lw=1.65)
    ax.set(ylabel="Running enrichment score", title=term)
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.13)
    strip.vlines(hits, 0.27, 0.98, color="#344252", lw=0.65, alpha=0.78)
    strip.imshow(
        np.linspace(0, 1, 256)[None, :],
        extent=(0.5, len(values) + 0.5, 0, 0.25),
        aspect="auto",
        cmap="RdBu",
        interpolation="bilinear",
    )
    strip.set(xlim=(0.5, len(values) + 0.5), ylim=(0, 1), yticks=[], xlabel="Gene rank")
    strip.spines[:].set_color("#B0BAC4")
    ticker = dependency("matplotlib.ticker", "plot")
    strip.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, min_n_ticks=1))
    return ax
