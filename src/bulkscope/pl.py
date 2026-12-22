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
from ._theme import (
    apply_axes_style,
    color_cycle,
    diverging_cmap,
    get_theme,
    sequential_cmap,
)
from ._theme import reset_theme as reset_theme
from ._theme import set_theme as set_theme
from ._theme import use_theme as use_theme
from .get import expression as expression_frame
from .get import result


def _axes(ax=None, figsize=(5, 4)):
    plt = dependency("matplotlib.pyplot", "plot")
    return ax if ax is not None else plt.subplots(figsize=figsize)[1]


def _style_colorbar(colorbar):
    theme = get_theme()
    colorbar.ax.tick_params(labelsize=theme["tick_size"], colors=theme["muted_color"], width=0.7)
    colorbar.outline.set_visible(False)
    colorbar.set_label(
        colorbar.ax.get_ylabel(), color=theme["text_color"], fontsize=theme["label_size"]
    )
    return colorbar


def volcano(adata, *, key="de", alpha=0.05, lfc_threshold=0, label_top=0, ax=None):
    """Volcano plot with threshold guides, counts, and optional top-gene labels."""
    from .tl import label_significance

    if label_top < 0:
        raise ValueError("label_top must be nonnegative.")
    table = label_significance(result(adata, key), alpha=alpha, lfc_threshold=lfc_threshold)
    theme = get_theme()
    ax = _axes(ax, figsize=(5.4, 4.6))
    table["neg_log10"] = -np.log10(table.adj_p_value.clip(lower=np.finfo(float).tiny))
    styles = {
        "NS": (theme["ns_color"], 14, 0.65),
        "Down": (theme["down_color"], 18, 0.8),
        "Up": (theme["up_color"], 18, 0.8),
    }
    for label in ("NS", "Down", "Up"):
        rows = table[table.change.eq(label)]
        color, size, opacity = styles[label]
        ax.scatter(
            rows.log2_fold_change,
            rows.neg_log10,
            s=size,
            color=color,
            alpha=opacity,
            edgecolors="none",
            label=f"{label} ({len(rows)})",
            rasterized=True,
            zorder=2 if label == "NS" else 3,
        )
    guide = "#8A939C"
    ax.axhline(-np.log10(alpha), ls=(0, (4, 3)), color=guide, lw=0.8, zorder=1)
    if lfc_threshold:
        for x in (-lfc_threshold, lfc_threshold):
            ax.axvline(x, ls=(0, (4, 3)), color=guide, lw=0.8, zorder=1)
    if label_top:
        shown = table[table.change.ne("NS")].sort_values("adj_p_value").head(label_top)
        if shown.empty:
            shown = table.sort_values("adj_p_value").head(label_top)
        for row in shown.itertuples(index=False):
            ax.annotate(
                str(row.gene),
                (row.log2_fold_change, row.neg_log10),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=max(7.0, theme["tick_size"] - 1.5),
                color=theme["text_color"],
                zorder=4,
            )
    ax.set(xlabel="Log2 fold change", ylabel="−log10 adjusted p-value")
    ax.legend(
        frameon=False,
        loc="upper left",
        fontsize=theme["tick_size"],
        handletextpad=0.4,
        borderaxespad=0.6,
    )
    apply_axes_style(ax, grid="y")
    return ax


def ma(adata, *, key="de", alpha=0.05, lfc_threshold=0, ax=None):
    """MA plot colouring significant genes by fold-change direction."""
    table = result(adata, key)
    theme = get_theme()
    ax = _axes(ax, figsize=(5.4, 4.2))
    significant = table.adj_p_value.lt(alpha)
    up = significant & table.log2_fold_change.gt(lfc_threshold)
    down = significant & table.log2_fold_change.lt(-lfc_threshold)
    other = ~(up | down)
    ax.scatter(
        table.mean_expression[other],
        table.log2_fold_change[other],
        s=12,
        color=theme["ns_color"],
        alpha=0.65,
        edgecolors="none",
        rasterized=True,
        label=f"Other ({int(other.sum())})",
    )
    for mask, color, label in (
        (down, theme["down_color"], "Down"),
        (up, theme["up_color"], "Up"),
    ):
        ax.scatter(
            table.mean_expression[mask],
            table.log2_fold_change[mask],
            s=16,
            color=color,
            alpha=0.8,
            edgecolors="none",
            rasterized=True,
            label=f"{label} ({int(mask.sum())})",
        )
    ax.axhline(0, color="#8A939C", lw=0.8, zorder=1)
    if lfc_threshold:
        for y in (-lfc_threshold, lfc_threshold):
            ax.axhline(y, ls=(0, (4, 3)), color="#8A939C", lw=0.7, zorder=1)
    kind = table.mean_expression_type.iloc[0]
    ax.set(xlabel=str(kind).replace("_", " "), ylabel="Log2 fold change")
    ax.legend(frameon=False, loc="upper right", fontsize=theme["tick_size"], handletextpad=0.4)
    apply_axes_style(ax, grid="y")
    return ax


def embedding(adata, *, basis="X_pca", color=None, components=(0, 1), ax=None):
    """Sample embedding coloured by a categorical label or numeric covariate."""
    require_adata(adata)
    coords = np.asarray(adata.obsm[basis])
    if min(components) < 0 or max(components) >= coords.shape[1]:
        raise ValueError("Requested embedding components are unavailable.")
    theme = get_theme()
    ax = _axes(ax, figsize=(5.4, 4.4))
    point_kwargs = {"s": 32, "alpha": 0.88, "edgecolors": "white", "linewidths": 0.45}
    if color is None:
        ax.scatter(
            coords[:, components[0]],
            coords[:, components[1]],
            color=theme["palette"][0],
            **point_kwargs,
        )
    elif pd.api.types.is_numeric_dtype(adata.obs[color]):
        points = ax.scatter(
            coords[:, components[0]],
            coords[:, components[1]],
            c=adata.obs[color],
            cmap=sequential_cmap(),
            **point_kwargs,
        )
        _style_colorbar(ax.figure.colorbar(points, ax=ax, label=color, pad=0.02))
    else:
        levels = list(pd.unique(adata.obs[color]))
        for level, level_color in zip(levels, color_cycle(len(levels)), strict=True):
            mask = adata.obs[color].eq(level).to_numpy()
            ax.scatter(
                coords[mask, components[0]],
                coords[mask, components[1]],
                label=str(level),
                color=level_color,
                **point_kwargs,
            )
        ax.legend(
            title=color,
            frameon=False,
            fontsize=theme["tick_size"],
            title_fontsize=theme["label_size"],
            loc="best",
        )
    ax.set(
        xlabel=f"{basis.removeprefix('X_').upper()} {components[0] + 1}",
        ylabel=f"{basis.removeprefix('X_').upper()} {components[1] + 1}",
    )
    apply_axes_style(ax)
    return ax


def heatmap(adata, *, genes, layer, zscore=False, cluster_samples=False, ax=None):
    """Gene-by-sample heat map with white cell borders and a styled colour bar."""
    table = expression_frame(adata, layer=layer).loc[:, list(genes)]
    if cluster_samples:
        from scipy.cluster.hierarchy import leaves_list, linkage

        table = table.iloc[leaves_list(linkage(table.to_numpy(), method="average"))]
    values = table.to_numpy().T
    if zscore:
        std = values.std(axis=1, keepdims=True)
        values = (values - values.mean(axis=1, keepdims=True)) / np.where(std > 0, std, 1)
    theme = get_theme()
    ax = _axes(ax, figsize=(7, max(3, len(genes) * 0.25)))
    image = ax.imshow(
        values,
        aspect="auto",
        cmap=diverging_cmap() if zscore else "viridis",
        vmin=-2.5 if zscore else None,
        vmax=2.5 if zscore else None,
        interpolation="nearest",
    )
    ax.set_xticks(np.arange(len(table)), table.index, rotation=90)
    ax.set_yticks(np.arange(len(table.columns)), table.columns)
    apply_axes_style(ax, despine=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, labelsize=theme["tick_size"])
    ax.set_xticks(np.arange(-0.5, len(table), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(table.columns), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5, alpha=0.7)
    ax.tick_params(which="minor", length=0)
    colorbar = ax.figure.colorbar(
        image, ax=ax, label="Gene z-score" if zscore else layer, shrink=0.9, pad=0.02
    )
    _style_colorbar(colorbar)
    return ax


def _cluster_profiles(adata, key):
    groups = result(adata, key)
    entry = adata.uns["bulkscope"][key]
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
    """Sample-by-sample correlation matrix with a diverging colour scale."""
    values = np.asarray(adata.obsp[key])
    theme = get_theme()
    ax = _axes(ax, figsize=(6, 5))
    image = ax.imshow(values, cmap=diverging_cmap(), vmin=-1, vmax=1)
    ax.set_xticks(np.arange(adata.n_obs), adata.obs_names, rotation=90)
    ax.set_yticks(np.arange(adata.n_obs), adata.obs_names)
    apply_axes_style(ax, despine=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, labelsize=theme["tick_size"])
    colorbar = ax.figure.colorbar(image, ax=ax, label="Sample correlation", shrink=0.82, pad=0.03)
    _style_colorbar(colorbar)
    return ax


def qc(adata):
    """QC bar panels styled with the active theme."""
    require_adata(adata)
    plt = dependency("matplotlib.pyplot", "plot")
    theme = get_theme()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    input_type = adata.uns["bulkscope"]["qc"]["parameters"]["input_type"]
    if input_type in {"counts", "estimated_counts"}:
        columns, labels = ("total_counts", "n_genes_detected"), ("Library size", "Detected genes")
    else:
        columns, labels = (
            ("expression_median", "expression_std"),
            ("Median expression", "Expression SD"),
        )
    for ax, column, label in zip(axes, columns, labels, strict=True):
        ax.bar(
            np.arange(adata.n_obs),
            adata.obs[column],
            color=theme["palette"][0],
            alpha=0.88,
            width=0.68,
            edgecolor="white",
            linewidth=0.6,
        )
        ax.set_xticks(np.arange(adata.n_obs), adata.obs_names, rotation=90)
        ax.set_ylabel(label)
        apply_axes_style(ax, grid="y")
    return fig


def _draw_brackets(ax, table, levels, values, label_format):
    label_format = normalize_label_format(label_format)
    theme = get_theme()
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
            color=theme["significance_color"],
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
            fontsize=max(7.5, theme["tick_size"] - 0.5),
            color=theme["text_color"],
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
    theme = get_theme()
    ax = _axes(ax, figsize=(max(3.6, 0.95 * len(levels) + 2.0), 4.2))
    positions = np.arange(1, len(levels) + 1)
    boxes = ax.boxplot(
        grouped,
        positions=positions,
        widths=width,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": theme["text_color"], "linewidth": 1.35},
        whiskerprops={"color": theme["muted_color"], "linewidth": 1.0},
        capprops={"color": theme["muted_color"], "linewidth": 1.0},
        boxprops={"linewidth": 1.0},
    )
    rng = np.random.default_rng(0)
    for index, (group_values, box) in enumerate(zip(grouped, boxes["boxes"], strict=True)):
        color = colors[index]
        box.set_facecolor(colors_module.to_rgba(color, 0.26))
        box.set_edgecolor(color)
        box.set_linewidth(1.1)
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
    apply_axes_style(ax, grid=False)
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


def _enrichment_table(source, key):
    if isinstance(source, pd.DataFrame):
        return source.copy(), dict(getattr(source, "attrs", {}).get("bulkscope", {}) or {})
    table = result(source, key)
    entry = source.uns.get("bulkscope", {}).get(key, {})
    return table, dict(entry.get("parameters", {}) or {})


def _enrichment_label_handles(levels, counts, scale):
    colors_module = dependency("matplotlib.colors", "plot")
    lines = dependency("matplotlib.lines", "plot")
    theme = get_theme()
    fill = colors_module.to_rgba(theme["sequential"][2])
    return [
        lines.Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor=fill,
            markeredgecolor=theme["text_color"],
            markeredgewidth=0.55,
            markersize=np.sqrt(scale(level)),
            label=f"{level:g}",
        )
        for level in levels
    ]


def enrichment(source, *, key="ora", top_n=15, kind="dot", wrap_width=35, ax=None):
    """Enrichplot-style dot or bar plot for ORA results.

    ``source`` is an AnnData with recorded results or a DataFrame returned by
    ``bs.tl.ora``. Dot plots put GeneRatio on x, terms on y,
    gene count on dot area, and -log10 adjusted p-value on colour; tables
    without GeneRatio/Count fall back to -log10 p on x. Bar plots show
    -log10 adjusted p-values, coloured by significance, with gene counts at the
    bar ends. Terms are taken in ascending adjusted p-value order (smallest on
    top) and long labels wrap at ``wrap_width`` characters.
    """
    if top_n < 1 or kind not in {"dot", "bar"}:
        raise ValueError("Use top_n >= 1 and kind='dot' or 'bar'.")
    if wrap_width is not None and wrap_width < 1:
        raise ValueError("wrap_width must be >= 1 or None.")
    table, params = _enrichment_table(source, key)
    theme = get_theme()
    ax = _axes(ax, figsize=(7.2, max(2.6, 1.1 + 0.33 * min(top_n, max(len(table), 1)))))
    if table.empty:
        ax.text(
            0.5,
            0.5,
            "No enrichment results",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color=theme["muted_color"],
        )
        ax.set_axis_off()
        return ax
    p_column = "Adjusted P-value" if "Adjusted P-value" in table.columns else "FDR q-val"
    if p_column not in table.columns or "Term" not in table.columns:
        raise ValueError("Enrichment plots require Term and an adjusted p-value column.")
    table = table.assign(
        _p=pd.to_numeric(table[p_column], errors="coerce"), _term=table["Term"].astype(str)
    )
    table = table.loc[table._p.between(0, 1) & table._term.ne("")]
    table = table.sort_values("_p", kind="stable").head(top_n).iloc[::-1]
    if table.empty:
        ax.text(
            0.5,
            0.5,
            "No plottable enrichment results",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color=theme["muted_color"],
        )
        ax.set_axis_off()
        return ax
    count = pd.Series(np.nan, index=table.index, dtype=float)
    if "Count" in table.columns:
        count = pd.to_numeric(table["Count"], errors="coerce")
    elif "Overlap" in table.columns:
        count = pd.to_numeric(
            table["Overlap"].astype(str).str.extract(r"^\s*(\d+)")[0], errors="coerce"
        )
    ratio = pd.Series(np.nan, index=table.index, dtype=float)
    if "GeneRatio" in table.columns:
        ratio = pd.to_numeric(table["GeneRatio"], errors="coerce")
    elif "n_selected" in params and count.notna().any():
        ratio = count / float(params["n_selected"])
    score = -np.log10(table._p.clip(lower=np.finfo(float).tiny))
    colors_module = dependency("matplotlib.colors", "plot")
    cmap = sequential_cmap()
    label = _gsea_labels(table._term, wrap_width)
    y = np.arange(len(table))
    if kind == "dot":
        if ratio.notna().any():
            x, x_label = ratio, "GeneRatio"
        else:
            x, x_label = score, "−log10 adjusted p-value"
        if count.notna().any():
            counts = count.fillna(count.min()).to_numpy(dtype=float)
            low, high = counts.min(), counts.max()
            area = 50 + 220 * (counts - low) / max(high - low, 1e-9)

            def scale(level, low=low, high=high):
                return 50 + 220 * (level - low) / max(high - low, 1e-9)

            legend_levels = np.unique(np.quantile(counts, [0, 0.5, 1], method="nearest"))
        else:
            counts = np.ones(len(table))
            area = np.full(len(table), 95.0)

            def scale(level):
                return 95.0

            legend_levels = None
        norm = colors_module.Normalize(
            vmin=float(score.min()), vmax=float(max(score.max(), score.min() + 1e-9))
        )
        points = ax.scatter(
            x,
            y,
            s=area,
            c=score,
            cmap=cmap,
            norm=norm,
            edgecolors=theme["text_color"],
            linewidths=0.55,
            zorder=3,
        )
        ax.set_xlabel(x_label)
        colorbar = ax.figure.colorbar(
            points, ax=ax, label="−log10 adjusted p-value", pad=0.02, fraction=0.05
        )
        _style_colorbar(colorbar)
        if legend_levels is not None:
            handles = _enrichment_label_handles(legend_levels, counts, scale)
            ax.legend(
                handles=handles,
                title="Count",
                loc="lower left",
                bbox_to_anchor=(0, 1.015),
                ncols=len(handles),
                frameon=False,
                borderaxespad=0,
                fontsize=theme["tick_size"],
                title_fontsize=theme["tick_size"],
            )
        span = float(x.max() - x.min())
        ax.set_xlim(
            left=min(0.0, float(x.min()))
            if float(x.min()) >= 0
            else float(x.min()) - 0.05 * (span or 1),
            right=float(x.max()) + (0.18 * span if span else abs(float(x.max()) or 1.0) * 0.12),
        )
    else:
        norm = colors_module.Normalize(
            vmin=float(score.min()), vmax=float(max(score.max(), score.min() + 1e-9))
        )
        ax.barh(
            y,
            score,
            height=0.62,
            color=cmap(norm(score.to_numpy())),
            edgecolor=theme["text_color"],
            linewidth=0.4,
        )
        ax.set_xlabel("−log10 adjusted p-value")
        if count.notna().any():
            offset = max(float(score.max()), 1e-9) * 0.018
            for index, (value, number) in enumerate(zip(score, count, strict=True)):
                if np.isfinite(number):
                    ax.text(
                        value + offset,
                        index,
                        f"{int(number)}",
                        va="center",
                        ha="left",
                        fontsize=max(7.5, theme["tick_size"] - 0.5),
                        color=theme["muted_color"],
                    )
        right = float(score.max()) * 1.14 if float(score.max()) > 0 else 1.0
        ax.set_xlim(0, right)
        scalar = dependency("matplotlib.cm", "plot").ScalarMappable(norm=norm, cmap=cmap)
        scalar.set_array([])
        colorbar = ax.figure.colorbar(
            scalar, ax=ax, label="−log10 adjusted p-value", pad=0.02, fraction=0.05
        )
        _style_colorbar(colorbar)
    ax.set_yticks(y, label)
    ax.set_ylim(-0.65, len(table) - 0.35)
    ax.tick_params(axis="y", length=0, pad=6)
    apply_axes_style(ax, grid=False, despine=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(theme["axis_color"])
    if kind == "dot" and ratio.notna().any():
        ax.grid(axis="x", color=theme["grid_color"], linewidth=0.7)
        ax.set_axisbelow(True)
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
    table = adata if isinstance(adata, pd.DataFrame) else result(adata, key)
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
    ax.axvline(0, color="#8A939C", lw=0.85, ls=(0, (4, 3)), zorder=0)
    points = ax.scatter(
        table.NES,
        y,
        c=score,
        s=35 + 145 * score / max(score.max(), 1),
        cmap=sequential_cmap(),
        edgecolors="white",
        linewidths=0.55,
        zorder=3,
    )
    ax.set_yticks(y, _gsea_labels(table.Term, wrap_width))
    ax.set_ylim(-0.65, len(table) - 0.35)
    colorbar = ax.figure.colorbar(
        points, ax=ax, label="−log10(FDR q-value)", pad=0.02, fraction=0.045
    )
    if fdr.eq(0).any():
        ticks = sorted({tick for tick in colorbar.get_ticks() if score.min() <= tick < zero_level})
        if fdr.gt(0).any() and not ticks:
            ticks = [strongest]
        tick_labels = [f"{tick:g}" for tick in ticks] + ["0 FDR"]
        colorbar.set_ticks([*ticks, zero_level], labels=tick_labels)
    _style_colorbar(colorbar)
    ax.tick_params(axis="y", length=0, pad=6)
    apply_axes_style(ax, grid=False)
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
    table = adata if isinstance(adata, pd.DataFrame) else result(adata, key)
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
    theme = get_theme()
    ax = _axes(ax, figsize=(8.5, max(2.9, 1.5 + 0.39 * len(table))))
    ax.set_xlabel("NES")
    if table.empty:
        ax.text(0.5, 0.5, "No plottable GSEA results", transform=ax.transAxes, ha="center")
        return ax

    colors = dependency("matplotlib.colors", "plot")
    counts = table["count"].to_numpy()
    area_per_gene = 155 / counts.max()
    y = np.arange(len(table))
    ax.axvline(0, color="#8A939C", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=theme["grid_color"], lw=0.8)
    norm = colors.Normalize(vmin=0, vmax=table.p.max() or 1)
    points = ax.scatter(
        table.nes,
        y,
        c=table.p,
        s=24 + area_per_gene * counts,
        cmap=sequential_cmap(),
        norm=norm,
        edgecolors=theme["text_color"],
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
        dependency("matplotlib.lines", "plot").Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="#E2E8F0",
            markeredgecolor=theme["text_color"],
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
        fontsize=theme["tick_size"],
        title_fontsize=theme["tick_size"],
    )
    colorbar = ax.figure.colorbar(points, ax=ax, label="Nominal p-value", pad=0.04, fraction=0.055)
    if table.p.eq(0).all():
        colorbar.set_ticks([0])
    _style_colorbar(colorbar)
    if own_axes:
        ax.figure.tight_layout()
    return ax


def gsea(adata, *, term, key="gsea", profiles=None, ax=None):
    """Plot the running enrichment score over a separate hit and rank strip.

    When the matching GSEA result row is recorded, NES, nominal p-value, and
    FDR are printed in the panel and the peak of the running score is marked
    with the sign-matched accent colour.
    """
    if isinstance(adata, pd.DataFrame):
        table = adata
        if not profiles:
            raise ValueError("Supply profiles with a GSEA table.")
    else:
        entry = adata.uns["bulkscope"][key]
        profiles = entry["profiles"]
        table = entry.get("table")
    profile = next((x for x in profiles.values() if x["term"] == term), None)
    if profile is None:
        raise KeyError(f"No enrichment profile for {term!r}.")
    theme = get_theme()
    plt = dependency("matplotlib.pyplot", "plot")
    if ax is None:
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

    values = np.asarray(profile["running_score"], dtype=float)
    hits = np.asarray(profile["hits"]) + 1
    ranks = np.arange(1, len(values) + 1)
    peak = int(np.argmax(np.abs(values)))
    accent = theme["up_color"] if values[peak] >= 0 else theme["down_color"]
    ax.axhline(0, color="#8A939C", lw=0.9, ls=(0, (4, 3)))
    ax.plot(ranks, values, color=accent, lw=1.7, solid_capstyle="round")
    ax.scatter(
        [ranks[peak]],
        [values[peak]],
        s=22,
        color=accent,
        edgecolors="white",
        linewidths=0.6,
        zorder=4,
    )
    ax.set(ylabel="Running enrichment score", title=str(term))
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.16)
    if isinstance(table, pd.DataFrame) and {"Term", "NES"}.issubset(table.columns):
        matched = table.loc[table["Term"].astype(str).eq(str(term))]
        if not matched.empty:
            row = matched.iloc[0]
            summary = [f"NES = {pd.to_numeric(row['NES'], errors='coerce'):.2f}"]
            if "NOM p-val" in matched.columns:
                summary.append(f"p = {pd.to_numeric(row['NOM p-val'], errors='coerce'):.2g}")
            if "FDR q-val" in matched.columns:
                summary.append(f"FDR = {pd.to_numeric(row['FDR q-val'], errors='coerce'):.2g}")
            ax.text(
                0.018,
                0.95,
                "\n".join(summary),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=max(8.0, theme["tick_size"]),
                color=theme["text_color"],
                linespacing=1.35,
                bbox={
                    "boxstyle": "round,pad=0.32",
                    "facecolor": "white",
                    "edgecolor": theme["grid_color"],
                    "linewidth": 0.7,
                    "alpha": 0.92,
                },
                zorder=6,
            )
    strip.vlines(hits, 0.27, 0.98, color=theme["text_color"], lw=0.7, alpha=0.8)
    strip.imshow(
        np.linspace(0, 1, 256)[None, :],
        extent=(0.5, len(values) + 0.5, 0, 0.25),
        aspect="auto",
        cmap=diverging_cmap(),
        interpolation="bilinear",
    )
    strip.set(xlim=(0.5, len(values) + 0.5), ylim=(0, 1), yticks=[], xlabel="Gene rank")
    strip.spines[:].set_color(theme["axis_color"])
    strip.tick_params(axis="x", labelsize=theme["tick_size"], colors=theme["muted_color"])
    strip.xaxis.label.set_color(theme["text_color"])
    strip.xaxis.label.set_size(theme["label_size"])
    ticker = dependency("matplotlib.ticker", "plot")
    strip.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, min_n_ticks=1))
    return ax


def gsea_ridge(source, *, key="gsea", profiles=None, terms=None, top_n=12, wrap_width=35, ax=None):
    """Ridge density plot of running enrichment scores for top GSEA terms.

    ``source`` accepts a DataFrame with profiles=, AnnData, or a profiles mapping
    as stored in ``uns['bulkscope'][key]['profiles']``. Terms are chosen by
    ``terms`` (kept in the supplied order) or by smallest FDR, breaking ties by
    absolute NES. Each ridge is the Gaussian kernel density of that term's
    running enrichment score trajectory, coloured by the sign of its NES when
    the result table is available.
    """
    if top_n < 1 or (wrap_width is not None and wrap_width < 1):
        raise ValueError("Use top_n >= 1 and wrap_width >= 1 or None.")
    from scipy.stats import gaussian_kde

    table = None
    if isinstance(source, pd.DataFrame):
        table = source
    elif hasattr(source, "uns") and "profiles" in source.uns.get("bulkscope", {}).get(key, {}):
        profiles = source.uns["bulkscope"][key]["profiles"]
        recorded = source.uns["bulkscope"][key].get("table")
        table = recorded if isinstance(recorded, pd.DataFrame) else None
    else:
        profiles = source
    if not profiles:
        raise ValueError("No enrichment profiles are available to plot.")
    by_term = {str(profile["term"]): profile for profile in profiles.values()}
    nes_by_term = {}
    if table is not None and {"Term", "NES"}.issubset(table.columns):
        for term, nes in zip(
            table["Term"].astype(str), pd.to_numeric(table["NES"], errors="coerce"), strict=True
        ):
            nes_by_term[term] = float(nes)
    if terms is not None:
        selected = [str(term) for term in terms]
        missing = [term for term in selected if term not in by_term]
        if missing:
            raise KeyError(f"No enrichment profile for {missing!r}.")
    else:
        candidates = [term for term in by_term if term in nes_by_term]
        if table is not None and candidates:
            fdr = pd.to_numeric(
                table.set_index(table["Term"].astype(str))["FDR q-val"], errors="coerce"
            )
            ordered = sorted(
                candidates,
                key=lambda term: (
                    fdr.get(term, np.inf) if np.isfinite(fdr.get(term, np.inf)) else np.inf,
                    -abs(nes_by_term[term]),
                ),
            )
            selected = ordered[:top_n]
        else:
            selected = list(by_term)[:top_n]
    if not selected:
        raise ValueError("No GSEA terms are available to plot.")
    selected = sorted(selected, key=lambda term: nes_by_term.get(term, 0.0))
    arrays = {term: np.asarray(by_term[term]["running_score"], dtype=float) for term in selected}
    low = min(float(values.min()) for values in arrays.values())
    high = max(float(values.max()) for values in arrays.values())
    span = (high - low) if high > low else max(abs(high), 1.0)
    grid = np.linspace(low - 0.05 * span, high + 0.05 * span, 220)
    theme = get_theme()
    ax = _axes(ax, figsize=(7.6, max(2.8, 1.15 + 0.44 * len(selected))))
    ax.axvline(0, color="#8A939C", lw=0.85, ls=(0, (4, 3)), zorder=0)
    positive_used = negative_used = False
    max_height = 0.0
    for position, term in enumerate(selected):
        values = arrays[term]
        if np.ptp(values) > 0:
            density = gaussian_kde(values)(grid)
            density = density / density.max()
            max_height = max(max_height, 0.92)
        else:
            density = np.zeros_like(grid)
            density[np.argmin(np.abs(grid - values[0]))] = 1.0
            density = np.convolve(density, np.ones(15) / 15, mode="same")
        scaled = 0.9 * density
        color = theme["up_color"] if nes_by_term.get(term, 0.0) >= 0 else theme["down_color"]
        positive_used |= color == theme["up_color"]
        negative_used |= color == theme["down_color"]
        ax.fill_between(
            grid, position, position + scaled, color=color, alpha=0.55, linewidth=0, zorder=2
        )
        ax.plot(grid, position + scaled, color=color, lw=0.9, zorder=3)
        ax.axhline(position, color=theme["axis_color"], lw=0.55, zorder=1)
    labels = _gsea_labels(pd.Series(selected), wrap_width)
    ax.set_yticks(np.arange(len(selected)), labels)
    ax.set_ylim(-0.45, len(selected) - 1 + max(max_height, 0.9) + 0.28)
    ax.set_xlabel("Running enrichment score")
    ax.tick_params(axis="y", length=0, pad=6)
    if positive_used or negative_used:
        patches = dependency("matplotlib.patches", "plot")
        handles = []
        if positive_used:
            handles.append(
                patches.Patch(
                    facecolor=theme["up_color"], alpha=0.6, edgecolor="none", label="Positive NES"
                )
            )
        if negative_used:
            handles.append(
                patches.Patch(
                    facecolor=theme["down_color"], alpha=0.6, edgecolor="none", label="Negative NES"
                )
            )
        ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=theme["tick_size"])
    apply_axes_style(ax, grid=False, despine=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(theme["axis_color"])
    return ax


def activity_heatmap(
    adata, *, key, groupby=None, order=None, standardize=True, annotate=None, ax=None
):
    """Heat map of sample-level activity or gene-set scores stored in obsm.

    Rows are individual samples, or group means when ``groupby`` is given
    (ordered by ``order`` when supplied). Values are column-standardized to
    z-scores by default. Cell values are printed when the grid has at most 260
    cells, or whenever ``annotate=True``.
    """
    require_adata(adata)
    if key not in adata.obsm:
        raise KeyError(f"Score matrix {key!r} is not present in obsm.")
    scores = adata.obsm[key]
    if not isinstance(scores, pd.DataFrame):
        scores = pd.DataFrame(np.asarray(scores), index=adata.obs_names)
        scores.columns = [f"feature_{i}" for i in range(scores.shape[1])]
    scores = scores.copy()
    scores.columns = [str(column) for column in scores.columns]
    if groupby is not None:
        if groupby not in adata.obs:
            raise KeyError(f"Grouping column {groupby!r} is not present in obs.")
        levels = resolve_levels(adata.obs[groupby].to_numpy(), order)
        rows = scores.groupby(adata.obs[groupby].to_numpy()).mean().loc[levels]
    else:
        rows = scores
    values = rows.to_numpy(dtype=float)
    if standardize:
        mean = values.mean(axis=0, keepdims=True)
        std = values.std(axis=0, keepdims=True)
        values = (values - mean) / np.where(std > 0, std, 1.0)
    theme = get_theme()
    n_rows, n_cols = values.shape
    ax = _axes(ax, figsize=(max(3.8, 0.44 * n_cols + 2.2), max(2.8, 0.36 * n_rows + 1.6)))
    finite = values[np.isfinite(values)]
    limit = max(2.0, float(np.max(np.abs(finite)))) if finite.size else 2.0
    image = ax.imshow(
        values,
        aspect="auto",
        cmap=diverging_cmap(),
        vmin=-limit,
        vmax=limit,
        interpolation="nearest",
    )
    wrapped = _gsea_labels(pd.Series(rows.columns), wrap_width=18)
    ax.set_xticks(np.arange(n_cols), wrapped, rotation=45, ha="right")
    ax.set_yticks(np.arange(n_rows), [str(label) for label in rows.index])
    apply_axes_style(ax, despine=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, labelsize=theme["tick_size"])
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5, alpha=0.7)
    ax.tick_params(which="minor", length=0)
    show_values = (n_rows * n_cols <= 260) if annotate is None else bool(annotate)
    if show_values:
        for row_index in range(n_rows):
            for column_index in range(n_cols):
                value = values[row_index, column_index]
                if not np.isfinite(value):
                    continue
                ax.text(
                    column_index,
                    row_index,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    color="white" if abs(value) > 0.62 * limit else theme["text_color"],
                )
    colorbar = ax.figure.colorbar(
        image, ax=ax, label="z-score" if standardize else "Score", shrink=0.9, pad=0.03
    )
    _style_colorbar(colorbar)
    return ax
