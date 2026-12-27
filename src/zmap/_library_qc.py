"""QC on one library at a time. Always assign the returned AnnData.

Start with load_starsolo(), then load_cellbender() before any QC.
Use activate=False to keep original counts active for a matched comparison.
Never normalize before QC.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc


def _library(a, label=""):
    if "library_id" in a.obs:
        ids = a.obs["library_id"].dropna().unique()
        if len(ids) > 1:
            raise ValueError("Run QC separately for each capture library.")
        if len(ids):
            return str(label or ids[0])
    return str(label or a.uns.get("library_id", "library"))


def _metrics(a):
    x = a.X
    a.obs["total_counts"] = np.asarray(x.sum(axis=1)).ravel()
    a.obs["n_genes_by_counts"] = np.asarray((x > 0).sum(axis=1)).ravel()


def _ensure_mito_ribo_qc(adata, recompute=False, *, required=None):
    """Always refresh. Prefer existing boolean masks over symbol heuristics."""
    names = adata.var_names.str.lower()
    for key, pattern in (("mito", r"^mt-"), ("ribo", r"^rp[sl](?:[0-9]|p[012]$)")):
        if key not in adata.var:
            adata.var[key] = names.str.contains(pattern)
        mask = adata.var[key]
        if not pd.api.types.is_bool_dtype(mask) or mask.isna().any():
            raise ValueError(f"Set var[{key!r}] to a complete boolean mask.")
        if key == required and not mask.any():
            raise ValueError(f"No {key} genes matched. Supply a curated var[{key!r}] mask.")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mito", "ribo"],
                               percent_top=None, inplace=True)


def use_cellbender(adata):
    """Promote aligned counts once. Preserve both count layers through normalization."""
    a = adata
    if a.is_view or a.isbacked:
        raise ValueError("Use an in-memory AnnData copy.")
    if "uncorrected" in a.layers or "log1p" in a.uns:
        raise ValueError("Start with original unnormalized X. Do not switch twice.")
    corrected = a.layers["cellbender"]
    if "counts_original" in a.obs and not np.array_equal(
            np.asarray(a.X.sum(axis=1)).ravel(), a.obs["counts_original"]):
        raise ValueError("X totals differ from the stored original counts.")
    a.layers["uncorrected"] = a.X
    a.X = corrected.copy()
    a.uns["qc_counts_source"] = "cellbender"
    _ensure_mito_ribo_qc(a)
    return a


def get_sampling_stats(adata, groupby=""):
    """Summary of active counts, optionally by an obs column."""
    _metrics(adata)
    df = adata.obs[["total_counts", "n_genes_by_counts"]]
    if groupby:
        return df.groupby(adata.obs[groupby], observed=True).agg(["size", "mean", "median"])
    return df.describe()


def _finish(a, keep, key, label, filter_cells):
    keep = np.asarray(keep, dtype=bool)
    a.obs[f"pass_{key}"] = keep
    a.obs[f"qc_source_{key}"] = pd.Categorical.from_codes(
        np.zeros(a.n_obs, dtype=int), [a.uns.get("qc_counts_source", "original")])
    print(f"{label} {key}: {keep.sum():,}/{len(keep):,} pass")
    return a[keep].copy() if filter_cells else a


def _hist(a, key, low, high, library_id, save_path, filter_cells):
    label = _library(a, library_id)
    if not (0 <= low <= high):
        raise ValueError("Expected 0 <= lower threshold <= upper threshold.")
    barcode = key == "barcode"
    if barcode:
        _metrics(a)
        v = a.obs["total_counts"].to_numpy()
        keep = (v >= low) & (v <= high)
    else:
        _ensure_mito_ribo_qc(a, required=key)
        v = a.obs[f"pct_counts_{key}"].to_numpy()
        keep = np.isfinite(v) & (v > low) & (v < high)
    source = a.uns.get("qc_counts_source", "original")
    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    if barcode:
        bins = np.geomspace(1, max(1e6, v.max(initial=0)), 101)
        ax.hist(v, bins=bins, weights=v / max(1, v.sum()))
        ax.set(xscale="log", xlabel="UMIs per barcode", ylabel="Fraction of all UMIs")
    else:
        ax.hist(v[np.isfinite(v)], bins=100)
        ax.set(yscale="log", xlabel=f"{key.capitalize()} counts (%)", ylabel="Cells")
    for t in (low, high):
        if np.isfinite(t) and (not barcode or t > 0):
            ax.axvline(t, color="firebrick", ls="--")
    ax.set_title(f"{label} ({source})\n{keep.sum():,}/{len(v):,} pass")
    fig.tight_layout()
    if save_path is not None:
        path = Path(save_path)
        path.mkdir(exist_ok=True, parents=True)
        fig.savefig(path / f"{key}_hist_{label}_{source}.png")
    plt.show()
    plt.close(fig)
    return _finish(a, keep, key, label, filter_cells)


def filter_abundant_barcodes(adata, filter_cells=False, threshold=1000,
                             upper_threshold=np.inf, library_id="", save_path="./figures/"):
    """Inclusive UMI bounds. Use scalar thresholds."""
    return _hist(adata, "barcode", threshold, upper_threshold, library_id, save_path, filter_cells)


def filter_mito(adata, filter_cells=False, upper_threshold=100, lower_threshold=0,
                library_id="", save_path="./figures/"):
    """Strict percent bounds as in the original function. Zero percent fails."""
    return _hist(adata, "mito", lower_threshold, upper_threshold, library_id, save_path, filter_cells)


def filter_ribo(adata, filter_cells=False, upper_threshold=100, lower_threshold=0,
                library_id="", save_path="./figures/"):
    """Strict percent bounds as in the original function. Zero percent fails."""
    return _hist(adata, "ribo", lower_threshold, upper_threshold, library_id, save_path, filter_cells)


def filter_scrublet(adata, filter_cells=False, threshold=None, **kwargs):
    """Use called cells only. Pass threshold=0.10 for the Farnsworth notebook."""
    label = _library(adata)
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("Scrublet threshold must be between 0 and 1.")
    if np.any(np.asarray(adata.X.sum(axis=1)).ravel() <= 0):
        raise ValueError("Remove zero-count barcodes before Scrublet.")
    sc.pp.scrublet(adata, threshold=threshold, **kwargs)
    sc.pl.scrublet_score_distribution(adata, scale_hist_sim="log")
    return _finish(adata, ~adata.obs["predicted_doublet"], "scrublet", label, filter_cells)


from pathlib import Path

import anndata as ad
import pandas as pd
from scipy.io import mmread


def load_starsolo(library_ids, input_path, filt_path="raw", load_USA=True):
    """
    Load STARsolo output into a dictionary of AnnData objects.

    Supports compressed and uncompressed STARsolo outputs.
    Optionally loads unspliced, spliced, and ambiguous count layers.
    """

    def find_file(folder, filename):
        for suffix in (".gz", ""):
            path = folder / (filename + suffix)
            if path.is_file():
                return path
        raise FileNotFoundError(f"Cannot find {filename} in {folder}")

    def read_matrix(folder, filename):
        return mmread(find_file(folder, filename)).T.tocsr()

    def read_table(folder, filename):
        return pd.read_csv(
            find_file(folder, filename),
            sep="\t",
            header=None,
            dtype=str,
            na_filter=False,
        )

    if not isinstance(load_USA, bool):
        raise TypeError("Use True or False, without quotes")
    D = {}

    for s in library_ids:

        print(f"Loading {s}")

        solo = Path(input_path) / s / "Solo.out"
        gene = solo / "Gene" / filt_path
        velo = solo / "Velocyto" / filt_path

        # Load counts and metadata
        X = read_matrix(gene, "matrix.mtx")
        barcodes = read_table(gene, "barcodes.tsv")
        features = read_table(gene, "features.tsv")

        # Construct observation metadata
        obs = pd.DataFrame(index=barcodes[0].to_numpy(dtype=object))
        obs["library_id"] = s

        # Construct gene metadata
        var = pd.DataFrame(index=features[1].to_numpy(dtype=object))
        var["gene_ids"] = features[0].to_numpy()

        if features.shape[1] > 2:
            var["feature_types"] = features[2].to_numpy()

        # Construct AnnData
        adata = ad.AnnData(X=X, obs=obs, var=var)
        adata.var_names_make_unique()

        # Load velocity layers
        if load_USA:
            for filename, expected in (("barcodes.tsv", barcodes[0]), ("features.tsv", features[0])):
                if not read_table(velo, filename)[0].equals(expected):
                    raise ValueError(f"{s}: Velocyto {filename} differs from Gene")
            for layer in ("unspliced", "spliced", "ambiguous"):
                adata.layers[layer] = read_matrix(velo, f"{layer}.mtx")

        D[s] = adata

        print(f"  {adata.n_obs:,} barcodes × {adata.n_vars:,} genes")

    return D

# CellBender 0.5.0, default full output from STARsolo Gene/raw.
# Existing runs: skip run_cellbender and call load_cellbender directly.
# New runs: run_cellbender(["2a", "2b"], input_path, cuda=True)
# D = load_starsolo(["2a", "2b"], input_path, load_USA=False)
# D = load_cellbender(D, input_path)
# for lib, a in D.items():
#     a = filter_abundant_barcodes(a, True, threshold=2000)
#     a = filter_mito(a, True, upper_threshold=5)
#     a = filter_scrublet(a, True, threshold=0.10)
#     D[lib] = a

import h5py
import shutil
import subprocess
from scipy.sparse import csr_matrix

_LATENTS = ("cell_probability", "background_fraction", "cell_size", "droplet_efficiency")


def _check_full(f):
    for key in ("matrix/barcodes", "matrix/features/id", "matrix/shape",
                "matrix/indices", "matrix/indptr", "matrix/data",
                "global_latents/ambient_expression",
                "droplet_latents/barcode_indices_for_latents",
                *("droplet_latents/" + k for k in _LATENTS)):
        if key not in f:
            raise ValueError(f"{f.filename}: missing {key}. Check run completion and version.")


def run_cellbender(library_ids, input_path, *, epochs=150, cuda=True,
                   output_dir="CellBender"):
    """Run sequentially, in separate checkpoint directories. Return full H5 paths.

    Set cuda=False for CPU. Existing full files are reused regardless of epoch
    settings. Use a NEW output_dir name for a fresh experiment. The console
    log is streamed into Jupyter and saved beside each H5.
    """
    paths = {}
    for lib in library_ids:
        base = Path(input_path).expanduser().resolve() / lib
        raw = base / "Solo.out" / "Gene" / "raw"
        if Path(output_dir).name != output_dir or output_dir in ("", ".", ".."):
            raise ValueError("output_dir must be a single directory name")
        folder = base / output_dir
        out = folder / "corrected.h5"
        paths[lib] = out
        if out.exists():
            with h5py.File(out, "r") as f:
                _check_full(f)
            print(f"{lib}: reusing {out}")
            continue
        if not raw.is_dir():
            raise FileNotFoundError(raw)
        exe = shutil.which("cellbender")
        if not exe:
            raise FileNotFoundError("Install cellbender==0.5.0 in the active environment.")
        if cuda:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable. Select a GPU runtime or pass cuda=False.")
        folder.mkdir(parents=True, exist_ok=True)
        cmd = [exe, "remove-background", "--input", str(raw), "--output",
               str(out), "--epochs", str(epochs)]
        if cuda:
            cmd.append("--cuda")
        log = folder / "console.log"
        print(f"{lib}: running CellBender")
        with log.open("a") as stream, subprocess.Popen(
                cmd, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                stream.write(line)
            if proc.wait():
                raise RuntimeError(f"{lib}: CellBender exited {proc.returncode}. See {log}")
        with h5py.File(out, "r") as f:
            _check_full(f)
    return paths


def _positions(source, target, key):
    if not source.is_unique or not target.is_unique:
        raise ValueError(f"Duplicate {key}. Cannot uniquely align counts.")
    if source.equals(target):
        return None
    pos = source.get_indexer(target)
    if (pos < 0).any():
        raise ValueError(f"{(pos < 0).sum()} unmatched {key}. Check library and reference.")
    return pos


def _attach(a, file):
    if a.is_view or a.isbacked or "log1p" in a.uns or "uncorrected" in a.layers:
        raise ValueError("Start with in-memory unnormalized STARsolo X before switching.")
    if "cellbender" in a.layers:
        raise ValueError("CellBender layer already exists. Reload original data to replace it.")
    with h5py.File(file, "r") as f:
        _check_full(f)
        m = f["matrix"]
        bc = pd.Index(m["barcodes"].asstr()[:])
        ids = pd.Index(m["features/id"].asstr()[:])
        rows = _positions(bc, a.obs_names, "barcodes")
        cols = _positions(ids, pd.Index(a.var["gene_ids"]), "gene IDs")
        if tuple(m["shape"][:]) != (len(ids), len(bc)) or len(ids) != a.n_vars:
            raise ValueError("Expected the same full gene set as STARsolo.")
        x = csr_matrix((m["data"][:], m["indices"][:], m["indptr"][:]),
                       shape=(len(bc), len(ids)))
        ambient = f["global_latents/ambient_expression"][:].ravel()
        if ambient.size != len(ids):
            raise ValueError("Ambient vector does not match gene set.")
        if rows is not None:
            x = x[rows]
        if cols is not None:
            x, ambient = x[:, cols], ambient[cols]
        lat = f["droplet_latents"]
        idx = lat["barcode_indices_for_latents"][:].ravel()
        if (idx.dtype.kind not in "iu" or np.any(idx < 0) or np.any(idx >= len(bc))
                or np.unique(idx).size != idx.size):
            raise ValueError("Invalid latent barcode indices. Use the full corrected.h5.")
        meta = {}
        for key in _LATENTS:
            values = lat[key][:].ravel()
            if values.size != idx.size:
                raise ValueError(f"{key} length differs from analyzed barcode count.")
            v = np.full(len(bc), np.nan)
            v[idx] = values
            meta["cb_" + key] = v if rows is None else v[rows]
    raw = np.asarray(a.X.sum(axis=1)).ravel().astype(np.float64)
    clean = np.asarray(x.sum(axis=1)).ravel().astype(np.float64)
    if np.any(clean > raw):
        raise ValueError("Corrected totals exceed original totals. Verify input library and X.")
    a.layers["cellbender"] = x
    a.var["ambient_expression"] = ambient
    for key, v in meta.items():
        a.obs[key] = v
    a.obs["cb_analyzed"] = np.isfinite(meta["cb_cell_probability"])
    a.obs["counts_original"] = raw
    a.obs["counts_corrected"] = clean
    a.obs["counts_removed"] = raw - clean
    a.obs["pct_removed"] = np.divide(100 * (raw-clean), raw,
                                     out=np.full_like(raw, np.nan), where=raw > 0)
    a.uns["qc_counts_source"] = "original"


def load_cellbender(adata_dict, input_path, *, output_dir="CellBender", activate=True):
    """Load corrected.h5 for each library without dropping any barcodes.

    Default: save original X in layers["uncorrected"], put a copy of
    layers["cellbender"] in X and refresh QC metrics. With activate=False,
    leave X unchanged and call use_cellbender(a) later if desired.
    Refuses to overwrite an existing correction. Returns the same dict.

    Uses h5py directly, so loading requires neither CellBender nor a GPU.
    Expects library-specific, unprefixed barcode names and var['gene_ids'].
    If a later library fails, earlier libraries remain populated.
    """
    for lib, a in adata_dict.items():
        if "library_id" in a.obs and _library(a) != str(lib):
            raise ValueError(f"{lib}: library_id mismatch")
        file = Path(input_path).expanduser() / lib / output_dir / "corrected.h5"
        try:
            _attach(a, file)
            if activate:
                use_cellbender(a)
        except (KeyError, ValueError, OSError) as error:
            raise ValueError(f"{file}: {error}") from error
        n = (a.obs["cb_cell_probability"] > .5).sum()
        print(f"{lib}: {n:,} CellBender calls among {a.n_obs:,} loaded barcodes")
    return adata_dict


def archive_cellbender(library_ids, input_path, output_path, include_counts=True):
    """
    Archive CellBender outputs for reproducibility and quality control.

    Retains diagnostic reports, logs, metrics, and optionally the full
    corrected count matrix. Excludes checkpoints and posterior files.
    Preserves library-specific subdirectories.
    """

    from pathlib import Path
    import shutil

    input_path = Path(input_path)
    output_path = Path(output_path)

    for lib in library_ids:

        src = input_path / lib / "CellBender"
        dest = output_path / lib / "CellBender"
        dest.mkdir(parents=True, exist_ok=True)

        print(f"Archiving {lib}")

        for f in sorted(src.iterdir()):

            if not f.is_file():
                continue

            if (f.suffix in {".log", ".html", ".csv", ".pdf"}
                or (include_counts and f.name == "corrected.h5")):

                shutil.copy2(f, dest / f.name)

                print(f"  {f.name} ({f.stat().st_size / 1e6:.2f} MB)")



def load_celldata(adata, filepath, delim="\t", filter_NA=False):
    """
    Add cell annotations to adata.obs from a delimited metadata file.

    The first column must contain unique cell identifiers matching
    adata.obs_names. Remaining columns contain cell annotations.

    Unmatched cells receive missing values and can optionally be removed.
    """

    # Load metadata
    metadata = pd.read_csv(
        filepath,
        sep=delim,
        index_col=0,
    )

    metadata.index = metadata.index.astype(str)

    # Validate cell identifiers
    if not metadata.index.is_unique:
        raise ValueError("Duplicate cell identifiers in metadata file.")

    if not adata.obs_names.is_unique:
        raise ValueError("Duplicate cell identifiers in adata.obs_names.")

    # Identify matching cells
    matched = adata.obs_names.isin(metadata.index)

    # Report matching statistics
    print(f"Cells in AnnData:     {adata.n_obs:,}")
    print(f"Cells in metadata:    {len(metadata):,}")
    print(f"Matched cells:        {matched.sum():,} ({matched.mean():.1%})")
    print(f"Unmatched cells:      {(~matched).sum():,}")
    print(f"Annotations added:    {metadata.shape[1]}")

    if not matched.any():
        raise ValueError("No matching cell identifiers. Check barcode formatting.")

    # Align metadata to AnnData cell order
    metadata = metadata.reindex(adata.obs_names)

    # Add annotations
    adata.obs[metadata.columns] = metadata
    adata.obs["metadata_matched"] = matched

    # Optionally remove unmatched cells
    if filter_NA:
        adata = adata[matched].copy()

    return adata


def plot_cellbender_ambient_correction(
    adata,
    markers={"Housekeeping":    ["eef1a1l1", "actb2"],
             "Epidermis":       ["krt4", "cyt1"],
             "Erythroid":       ["hbae1.1","hbae3","hbae1.3"],
             "Muscle":          ["myl1","myl10"],
             "Hatching gland":  ["ctslb", "he1.1"],
             "Neural":          ["elavl4","gng3"],
             "Lens":            ["crybb1"],
             "Collagen":        ["col1a1a","col1a2"],
             "Apolipoprotein":  ["apoa1b", "apoa2"],
             "Pigment":         ["pmela","aox5"]},
    groupby="leiden",
    layers=("uncorrected", "cellbender"),
    use_rep="X_pca_harmony",
    vmax=50,
    figsize=(12, 6),
    dendrogram=True,
):
    """Compare marker detection frequencies across count layers."""

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import scanpy as sc
    from scipy.cluster.hierarchy import dendrogram as plot_tree

    # Retain available marker genes
    marker_groups = {
        name: [g for g in genes if g in adata.var_names]
        for name, genes in markers.items()
    }

    marker_groups = {k: v for k, v in marker_groups.items() if v}

    missing = [
        g for genes in markers.values()
        for g in genes if g not in adata.var_names
    ]

    if missing:
        print("Missing genes:", ", ".join(missing))

    genes = [g for group in marker_groups.values() for g in group]

    if not genes:
        raise ValueError("No marker genes found.")

    idx = adata.var_names.get_indexer(genes)
    groups = adata.obs[groupby].astype("category")

    # Compute shared dendrogram and cluster ordering
    if dendrogram:

        sc.tl.dendrogram(
            adata,
            groupby=groupby,
            use_rep=use_rep,
            optimal_ordering=True,
        )

        dendro = adata.uns[f"dendrogram_{groupby}"]
        order = dendro["categories_ordered"]

    else:
        order = groups.cat.remove_unused_categories().cat.categories

    # Set up figure
    fig, axes = plt.subplots(
        1, len(layers),
        figsize=figsize,
        dpi=110,
        sharey=True,
        squeeze=False,
    )

    fig.subplots_adjust(
        left=0.16 if dendrogram else 0.08,
        right=0.91,
        bottom=0.16,
        top=0.78,
        wspace=0.05,
    )

    cbar_ax = fig.add_axes([0.925, 0.25, 0.015, 0.50])

    # Plot dendrogram
    if dendrogram:

        dax = fig.add_axes([0.015, 0.16, 0.115, 0.62])

        plot_tree(
            dendro["linkage"],
            orientation="left",
            no_labels=True,
            link_color_func=lambda _: "black",
            ax=dax,
        )

        dax.invert_yaxis()

        for collection in dax.collections:
            collection.set_linewidth(0.7)

        dax.set_axis_off()

    # Plot expression matrices
    for i, (ax, layer) in enumerate(zip(axes[0], layers)):

        X = adata.layers[layer][:, idx]

        if hasattr(X, "toarray"):
            X = X.toarray()

        df = pd.DataFrame(
            X > 0,
            index=adata.obs_names,
            columns=genes,
        )

        # Percentage of cells expressing each gene
        mat = df.groupby(groups, observed=True).mean() * 100
        mat = mat.reindex(order)
        score = mat.drop(columns=markers.get("Housekeeping", []), errors="ignore").median().mean()
        print(f"{layer}: {score:.2f}% mean background detection")

        sns.heatmap(
            mat,
            ax=ax,
            cmap="magma",
            vmin=0,
            vmax=vmax,
            xticklabels=True,
            yticklabels=True,
            cbar=(i == 0),
            cbar_ax=cbar_ax if i == 0 else None,
        )

        ax.grid(False)

        # Marker group labels and separators
        start = 0

        for name, gene_list in marker_groups.items():

            end = start + len(gene_list)
            midpoint = (start + end) / 2

            if start > 0:
                ax.axvline(start, color="white", lw=0.6, alpha=0.8)

            ax.plot(
                [start + 0.1, end - 0.1],
                [1.01, 1.01],
                transform=ax.get_xaxis_transform(),
                color="black",
                lw=0.8,
                clip_on=False,
            )

            ax.text(
                midpoint, 1.025, name,
                transform=ax.get_xaxis_transform(),
                ha="left",
                va="bottom",
                rotation=45,
                rotation_mode="anchor",
                fontsize=7,
                clip_on=False,
            )

            start = end

        ax.set_title(layer.capitalize(), fontsize=11, pad=58)
        ax.set_xlabel("")
        ax.set_ylabel("")

        ax.tick_params(axis="x", labelsize=7, rotation=90, length=2)
        ax.tick_params(axis="y", labelsize=7, rotation=0, length=0)

    cbar_ax.set_ylabel("% expressing", fontsize=8)
    cbar_ax.tick_params(labelsize=7)
    cbar_ax.grid(False)

    plt.show()



def plot_cellbender_ambient_umap(
    adata,
    genes=["hbae3", "krt4", "myl1", "ctslb","crybb1"],
    layers=("uncorrected", "cellbender"),
    vmax=3,
    cmap="Reds",
    size=5,
    figsize=(6, 12),
):
    """Compare gene expression across count layers on a shared UMAP."""

    import numpy as np
    import matplotlib.pyplot as plt
    import scanpy as sc

    if isinstance(genes, str):
        genes = [genes]

    if figsize is None:
        figsize = (4 * len(layers) + 0.6, 3.5 * len(genes))

    fig, axes = plt.subplots(
        len(genes),
        len(layers),
        figsize=figsize,
        dpi=120,
        squeeze=False,
    )

    fig.subplots_adjust(
        wspace=0.02,
        hspace=0.12,
        right=0.90,
    )

    for i, gene in enumerate(genes):
        for j, layer in enumerate(layers):

            ax = axes[i, j]

            sc.pl.umap(
                adata,
                color=gene,
                layer=layer,
                use_raw=False,
                cmap=cmap,
                vmin=0,
                vmax=vmax,
                size=size,
                sort_order=True,
                frameon=False,
                colorbar_loc=None,
                title="",
                ax=ax,
                show=False,
            )

            # Column labels
            if i == 0:
                ax.set_title(layer.capitalize(), fontsize=12)

            # Row labels
            if j == 0:
                ax.text(
                    -0.04, 0.5, gene,
                    transform=ax.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontstyle="italic",
                )

    # Shared colorbar
    sm = plt.cm.ScalarMappable(
        norm=plt.Normalize(0, vmax),
        cmap=cmap,
    )

    cax = fig.add_axes([0.92, 0.35, 0.015, 0.30])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("UMI counts", fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    cbar.ax.grid(False)

    plt.show()



