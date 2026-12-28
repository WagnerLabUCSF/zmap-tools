"""Per-library QC for ZMAP reference construction.

For corrected counts alone, call load_cellbender_h5(["DEW001", "DEW003"]).
For paired counts, call load_starsolo() followed by load_cellbender().
Use activate=False for a comparison on original counts. Filters annotate the input and return a subset copy only when
filter_cells=True, so always capture their return value.

Example with existing CellBender outputs (illustrative thresholds only):

    data = load_starsolo(["2a", "2b"], input_path, load_USA=True)
    data = load_cellbender(data, input_path)
    for library_id, adata in data.items():
        adata = filter_abundant_barcodes(adata, True, threshold=2000)
        adata = filter_mito(adata, True, upper_threshold=5)
        data[library_id] = filter_scrublet(adata, True, threshold=0.10)
"""

from pathlib import Path
import shutil
import subprocess

import anndata as ad
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.io import mmread
from scipy.sparse import csr_matrix

# CellBender 0.5.0 stores these values only for analyzed droplets.
_LATENTS = ("cell_probability", "background_fraction", "cell_size", "droplet_efficiency")


# --------------------------------------------------------------------------
# STARsolo input
# --------------------------------------------------------------------------


def load_starsolo(
    library_ids,
    input_path,
    filt_path="raw",
    load_USA=True,
    path_suffix=None,
    velocity_suffix=None,
):
    """
    Load STARsolo output into a dictionary of AnnData objects.

    Supports compressed and uncompressed STARsolo outputs.
    Optionally loads unspliced, spliced, and ambiguous count layers.
    Paths are relative to input_path / library_id. Each explicit suffix
    overrides its own default (Solo.out/Gene/<filt_path> for counts and
    Solo.out/Velocyto/<filt_path> for velocity). Set load_USA=False to
    skip velocity files entirely.
    """

    # Prefer compressed files when both versions are present.
    def find_file(folder, filename):
        for suffix in (".gz", ""):
            path = folder / (filename + suffix)
            if path.is_file():
                return path
        raise FileNotFoundError(f"Cannot find {filename} in {folder}")

    def read_matrix(folder, filename):
        # STARsolo writes genes by barcodes. AnnData expects cells by genes.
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
    # Legacy filt_path calls still select raw or filtered for both folders.
    # An explicit suffix overrides only its corresponding folder.
    if path_suffix is None:
        path_suffix = Path("Solo.out/Gene") / _validate_relative_path(filt_path)
    path_suffix = _validate_relative_path(path_suffix)
    if load_USA:
        if velocity_suffix is None:
            velocity_suffix = Path("Solo.out/Velocyto") / _validate_relative_path(filt_path)
        velocity_suffix = _validate_relative_path(velocity_suffix)
    libraries = {}

    for library_id in library_ids:

        print(f"Loading {library_id}")

        base = Path(input_path).expanduser() / library_id
        gene_dir = base / path_suffix

        # Load counts and metadata
        X = read_matrix(gene_dir, "matrix.mtx")
        barcodes = read_table(gene_dir, "barcodes.tsv")
        features = read_table(gene_dir, "features.tsv")

        # Construct observation metadata
        obs = pd.DataFrame(index=barcodes[0].to_numpy(dtype=object))
        obs["library_id"] = library_id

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
            velocity_dir = base / velocity_suffix
            for filename, expected in (
                ("barcodes.tsv", barcodes[0]),
                ("features.tsv", features[0]),
            ):
                if not read_table(velocity_dir, filename)[0].equals(expected):
                    raise ValueError(f"{library_id}: Velocyto {filename} differs from Gene")
            for layer in ("unspliced", "spliced", "ambiguous"):
                adata.layers[layer] = read_matrix(velocity_dir, f"{layer}.mtx")

        libraries[library_id] = adata

        print(f"  {adata.n_obs:,} barcodes × {adata.n_vars:,} genes")

    return libraries


# --------------------------------------------------------------------------
# CellBender processing
# --------------------------------------------------------------------------


def run_cellbender(
    library_ids,
    input_path,
    *,
    epochs=150,
    cuda=True,
    output_dir="CellBender",
    path_suffix="Solo.out/Gene/raw",
):
    """Run sequentially, in separate checkpoint directories. Return full H5 paths.

    path_suffix is relative to each library directory. Set cuda=False for CPU.
    Existing full files are reused regardless of path_suffix or epoch
    settings. Use a NEW output_dir name for a fresh experiment. The console
    log is streamed into Jupyter and saved beside each H5.
    """
    paths = {}
    for lib in library_ids:
        base = Path(input_path).expanduser().resolve() / lib
        raw = base / _validate_relative_path(path_suffix)
        if Path(output_dir).name != output_dir or output_dir in ("", ".", ".."):
            raise ValueError("output_dir must be a single directory name")
        folder = base / output_dir
        out = folder / "corrected.h5"
        paths[lib] = out
        # Reuse is based on the output file alone. Change output_dir when
        # changing the input matrix or training settings for a library.
        if out.exists():
            with h5py.File(out, "r") as f:
                _validate_cellbender_output(f)
            print(f"{lib}: reusing {out}")
            continue
        if not raw.is_dir():
            raise FileNotFoundError(raw)
        # Only new runs need the CellBender command and GPU checks.
        executable = shutil.which("cellbender")
        if not executable:
            raise FileNotFoundError("Install cellbender==0.5.0 in the active environment.")
        if cuda:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable. Select a GPU runtime or pass cuda=False.")
        folder.mkdir(parents=True, exist_ok=True)
        command = [
            executable,
            "remove-background",
            "--input",
            str(raw),
            "--output",
            str(out),
            "--epochs",
            str(epochs),
        ]
        if cuda:
            command.append("--cuda")
        log = folder / "console.log"
        print(f"{lib}: running CellBender")
        # Run in the library output directory to isolate checkpoint files.
        with log.open("a") as stream, subprocess.Popen(
            command,
            cwd=folder,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
            if process.wait():
                raise RuntimeError(f"{lib}: CellBender exited {process.returncode}. See {log}")
        with h5py.File(out, "r") as f:
            _validate_cellbender_output(f)
    return paths


def load_cellbender_h5(library_ids=None, input_path="/content", *, suffix="_corrected.h5"):
    """Read full CellBender outputs into a dictionary keyed by library ID.

    load_cellbender_h5("DEW001") reads /content/DEW001_corrected.h5.
    Pass a list to select libraries or omit IDs to load all matching files.
    Each file must be an extracted H5, not a tar archive. All barcodes are
    retained in file order, including unanalyzed droplets. For large studies
    load one library at a time to limit Colab memory use.

    X holds sparse, unnormalized corrected counts. No duplicate count layer
    is allocated. Save a copy before normalizing if you need the counts later.
    Original counts, removal statistics and velocity layers require STARsolo.
    """
    folder = Path(input_path).expanduser()
    if not suffix:
        raise ValueError("Supply a filename suffix, such as '_corrected.h5'.")
    if library_ids is None:
        library_ids = sorted(
            p.name.removesuffix(suffix) for p in folder.iterdir()
            if p.is_file() and p.name.endswith(suffix)
        )
        if not library_ids:
            raise FileNotFoundError(f"No files ending in {suffix} in {folder}")
    elif isinstance(library_ids, str):
        library_ids = [library_ids]

    libraries = {}
    for lib in library_ids:
        if not lib or lib in libraries:
            raise ValueError(f"Empty or duplicate library ID: {lib!r}")
        file = folder / f"{lib}{suffix}"
        counts, obs, var = _read_cellbender_h5(file)
        obs["library_id"] = lib
        adata = ad.AnnData(X=counts, obs=obs, var=var)
        adata.var_names_make_unique()
        adata.uns["qc_counts_source"] = "cellbender"
        adata.uns["cellbender_file"] = str(file)
        _refresh_mito_ribo_qc(adata)
        adata.obs["counts_corrected"] = adata.obs["total_counts"]
        libraries[lib] = adata
        n = (adata.obs["cb_cell_probability"] > 0.5).sum()
        print(f"{lib}: {n:,} CellBender calls among {adata.n_obs:,} loaded barcodes")

    return libraries


def load_cellbender(
    adata_dict, input_path="/content", *, suffix=None, output_dir=None, activate=True
):
    """Load corrected.h5 for each library without dropping any barcodes.

    By default, look for <lib>_corrected.h5 or <lib>/CellBender/corrected.h5
    under input_path. Specify suffix="_corrected.h5" for flat files only,
    or output_dir="CellBender" for nested files only. The STARsolo root
    may differ from input_path.

    Default: save original X in layers["uncorrected"], put a copy of
    layers["cellbender"] in X and refresh QC metrics. With activate=False,
    leave X unchanged and call use_cellbender(a) later if desired.
    Refuses to overwrite an existing correction. Returns the same dict.

    Uses h5py directly, so loading requires neither CellBender nor a GPU.
    Expects library-specific, unprefixed barcode names and var['gene_ids'].
    If a later library fails, earlier libraries remain populated.
    """
    if suffix is not None and output_dir is not None:
        raise ValueError("Choose either suffix or output_dir.")
    if suffix == "":
        raise ValueError("Supply a nonempty filename suffix.")
    root = Path(input_path).expanduser()
    files = {}
    for lib in adata_dict:
        candidates = []
        if output_dir is None:
            candidates.append(root / f"{lib}{suffix or '_corrected.h5'}")
        if suffix is None:
            folder = "CellBender" if output_dir is None else output_dir
            candidates.append(root / str(lib) / folder / "corrected.h5")
        matches = [path for path in candidates if path.is_file()]
        if not matches:
            raise FileNotFoundError(f"{lib}: checked {', '.join(map(str, candidates))}")
        if len(matches) > 1:
            raise ValueError(f"{lib}: both layouts exist. Specify suffix or output_dir.")
        files[lib] = matches[0]

    for lib, a in adata_dict.items():
        if "library_id" in a.obs and _get_library_id(a) != str(lib):
            raise ValueError(f"{lib}: library_id mismatch")
        file = files[lib]
        try:
            # Align the full result first. Activation separately changes X.
            _attach_cellbender_counts(a, file)
            a.uns["cellbender_file"] = str(file)
            if activate:
                use_cellbender(a)
        except (KeyError, ValueError, OSError) as error:
            raise ValueError(f"{file}: {error}") from error
        n = (a.obs["cb_cell_probability"] > 0.5).sum()
        print(f"{lib}: {n:,} CellBender calls among {a.n_obs:,} loaded barcodes")
    return adata_dict


def use_cellbender(adata):
    """Promote aligned counts once. Preserve both count layers through normalization."""
    a = adata
    if a.is_view or a.isbacked:
        raise ValueError("Use an in-memory AnnData copy.")
    if "uncorrected" in a.layers or "log1p" in a.uns:
        raise ValueError("Start with original unnormalized X. Do not switch twice.")
    corrected = a.layers["cellbender"]
    if "counts_original" in a.obs and not np.array_equal(
        np.asarray(a.X.sum(axis=1)).ravel(), a.obs["counts_original"]
    ):
        raise ValueError("X totals differ from the stored original counts.")
    # Keep both count matrices available after downstream normalization.
    a.layers["uncorrected"] = a.X
    a.X = corrected.copy()
    a.uns["qc_counts_source"] = "cellbender"
    _refresh_mito_ribo_qc(a)
    return a


def archive_cellbender(
    library_ids, input_path, output_path, include_counts=True, *, output_dir="CellBender"
):
    """
    Archive CellBender outputs for reproducibility and quality control.

    Retains diagnostic reports, logs, metrics, and optionally the full
    corrected count matrix. Excludes checkpoints and posterior files.
    Preserves library_id / output_dir under the archive root.
    """

    if Path(output_dir).name != output_dir or output_dir in ("", ".", ".."):
        raise ValueError("output_dir must be a single directory name")
    input_path = Path(input_path).expanduser()
    output_path = Path(output_path).expanduser()

    for lib in library_ids:

        src = input_path / lib / output_dir
        dest = output_path / lib / output_dir
        dest.mkdir(parents=True, exist_ok=True)

        print(f"Archiving {lib}")

        for f in sorted(src.iterdir()):

            if not f.is_file():
                continue

            # Archive diagnostics even when the large corrected matrix is omitted.
            if f.suffix in {".log", ".html", ".csv", ".pdf"} or (
                include_counts and f.name == "corrected.h5"
            ):

                shutil.copy2(f, dest / f.name)

                print(f"  {f.name} ({f.stat().st_size / 1e6:.2f} MB)")


# --------------------------------------------------------------------------
# Sampling statistics and quality control
# --------------------------------------------------------------------------


def get_sampling_stats(adata, groupby=""):
    """Summary of active counts, optionally by an obs column."""
    # Recalculate from the active matrix because X may have changed.
    counts = adata.X
    adata.obs["total_counts"] = np.asarray(counts.sum(axis=1)).ravel()
    adata.obs["n_genes_by_counts"] = np.asarray((counts > 0).sum(axis=1)).ravel()
    df = adata.obs[["total_counts", "n_genes_by_counts"]]
    if groupby:
        return df.groupby(adata.obs[groupby], observed=True).agg(["size", "mean", "median"])
    return df.describe()


def filter_by_whitelist(adata, whitelist_path):

    # Load original published cell barcodes
    whitelist = pd.read_csv(
        whitelist_path,
        header=None,
        dtype=str
    )[0].str.strip()

    # Strip any barcode suffixes for matching
    barcodes = adata.obs_names.str.split("-").str[0]

    # Identify matching cells
    keep = barcodes.isin(whitelist)

    # Report recovery
    print(f"Input cells:       {adata.n_obs:,}")
    print(f"Whitelist cells:   {len(whitelist):,}")
    print(f"Recovered cells:   {keep.sum():,}")
    print(f"Whitelist recovery: {keep.sum() / len(whitelist):.2%}")

    return adata[keep].copy()


def filter_abundant_barcodes(
    adata,
    filter_cells=False,
    threshold=1000,
    upper_threshold=np.inf,
    library_id="",
    save_path="./figures/",
):
    """Inclusive UMI bounds. Use scalar thresholds."""
    return _filter_and_plot_histogram(
        adata, "barcode", threshold, upper_threshold, library_id, save_path, filter_cells
    )


def filter_mito(
    adata,
    filter_cells=False,
    upper_threshold=100,
    lower_threshold=0,
    library_id="",
    save_path="./figures/",
):
    """Strict percent bounds as in the original function. Zero percent fails."""
    return _filter_and_plot_histogram(
        adata, "mito", lower_threshold, upper_threshold, library_id, save_path, filter_cells
    )


def filter_ribo(
    adata,
    filter_cells=False,
    upper_threshold=100,
    lower_threshold=0,
    library_id="",
    save_path="./figures/",
):
    """Strict percent bounds as in the original function. Zero percent fails."""
    return _filter_and_plot_histogram(
        adata, "ribo", lower_threshold, upper_threshold, library_id, save_path, filter_cells
    )


def filter_scrublet(adata, filter_cells=False, threshold=None, **kwargs):
    """Use called cells only. Pass threshold=0.10 for the Farnsworth notebook."""
    label = _get_library_id(adata)
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("Scrublet threshold must be between 0 and 1.")
    if np.any(np.asarray(adata.X.sum(axis=1)).ravel() <= 0):
        raise ValueError("Remove zero-count barcodes before Scrublet.")
    # Scrublet flags doublets. Invert its prediction to obtain a pass mask.
    sc.pp.scrublet(adata, threshold=threshold, **kwargs)
    sc.pl.scrublet_score_distribution(adata, scale_hist_sim="log")
    return _record_filter_result(
        adata, ~adata.obs["predicted_doublet"], "scrublet", label, filter_cells
    )


# --------------------------------------------------------------------------
# Diagnostic plots
# --------------------------------------------------------------------------


def plot_cellbender_ambient_correction(
    adata,
    markers={
        "Housekeeping": ["eef1a1l1", "actb2"],
        "Epidermis": ["krt4", "cyt1"],
        "Erythroid": ["hbae1.1", "hbae3", "hbae1.3"],
        "Muscle": ["myl1", "myl10"],
        "Hatching gland": ["ctslb", "he1.1"],
        "Neural": ["elavl4", "gng3"],
        "Lens": ["crybb1"],
        "Collagen": ["col1a1a", "col1a2"],
        "Apolipoprotein": ["apoa1b", "apoa2"],
        "Pigment": ["pmela", "aox5"],
    },
    groupby="leiden",
    layers=("uncorrected", "cellbender"),
    use_rep="X_pca_harmony",
    vmax=50,
    figsize=(12, 6),
    dendrogram=True,
):
    """Compare marker detection frequencies across count layers."""

    import seaborn as sns
    from scipy.cluster.hierarchy import dendrogram as plot_tree

    # Retain available marker genes
    marker_groups = {
        name: [g for g in genes if g in adata.var_names] for name, genes in markers.items()
    }

    marker_groups = {k: v for k, v in marker_groups.items() if v}

    missing = [g for genes in markers.values() for g in genes if g not in adata.var_names]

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
        1,
        len(layers),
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
        # Exclude housekeeping genes from the score only. Take each marker’s
        # median detection across groups, then average across markers.
        score = (
            mat.drop(columns=markers.get("Housekeeping", []), errors="ignore").median().mean()
        )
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
                midpoint,
                1.025,
                name,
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
    genes=["hbae3", "krt4", "myl1", "ctslb", "crybb1"],
    layers=("uncorrected", "cellbender"),
    vmax=3,
    cmap="Reds",
    size=5,
    figsize=(6, 12),
):
    """Compare gene expression across count layers on a shared UMAP."""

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

    # Use identical coordinates and color limits across all count layers.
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
                    -0.04,
                    0.5,
                    gene,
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


# --------------------------------------------------------------------------
# Cell metadata
# --------------------------------------------------------------------------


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


# --------------------------------------------------------------------------
# Internal utilities for paths and CellBender alignment
# --------------------------------------------------------------------------


def _validate_relative_path(value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a path relative to each library directory, got {value!r}")
    return path


def _validate_cellbender_output(f):
    for key in (
        "matrix/barcodes",
        "matrix/features/id",
        "matrix/shape",
        "matrix/indices",
        "matrix/indptr",
        "matrix/data",
        "global_latents/ambient_expression",
        "droplet_latents/barcode_indices_for_latents",
        *("droplet_latents/" + k for k in _LATENTS),
    ):
        if key not in f:
            raise ValueError(f"{f.filename}: missing {key}. Check run completion and version.")


def _align_indices(source, target, key):
    if not source.is_unique or not target.is_unique:
        raise ValueError(f"Duplicate {key}. Cannot uniquely align counts.")
    # None means the arrays already match and no reindexing is needed.
    if source.equals(target):
        return None
    positions = source.get_indexer(target)
    if (positions < 0).any():
        raise ValueError(
            f"{(positions < 0).sum()} unmatched {key}. Check library and reference."
        )
    return positions


def _read_cellbender_h5(file):
    """Read counts and metadata in H5 order for either loading workflow."""
    with h5py.File(file, "r") as f:
        _validate_cellbender_output(f)
        matrix_group = f["matrix"]
        barcodes = pd.Index(matrix_group["barcodes"].asstr()[:])
        gene_ids = pd.Index(matrix_group["features/id"].asstr()[:])
        if not barcodes.is_unique or not gene_ids.is_unique:
            raise ValueError(f"{file}: duplicate barcodes or gene IDs.")
        if tuple(matrix_group["shape"][:]) != (len(gene_ids), len(barcodes)):
            raise ValueError(f"{file}: count matrix shape does not match feature and barcode IDs.")
        features = matrix_group["features"]
        names = features["name"].asstr()[:] if "name" in features else gene_ids
        var = pd.DataFrame({"gene_ids": gene_ids.to_numpy()}, index=names)
        if "feature_type" in features:
            var["feature_types"] = features["feature_type"].asstr()[:]
        # Read the gene-by-barcode CSC arrays as barcode-by-gene CSR.
        # This changes orientation without transposing a dense matrix.
        corrected = csr_matrix(
            (matrix_group["data"][:], matrix_group["indices"][:], matrix_group["indptr"][:]),
            shape=(len(barcodes), len(gene_ids)),
        )
        ambient = f["global_latents/ambient_expression"][:].ravel()
        if ambient.size != len(gene_ids):
            raise ValueError("Ambient vector does not match gene set.")
        var["ambient_expression"] = ambient
        latents = f["droplet_latents"]
        analyzed_indices = latents["barcode_indices_for_latents"][:].ravel()
        if (
            analyzed_indices.dtype.kind not in "iu"
            or np.any(analyzed_indices < 0)
            or np.any(analyzed_indices >= len(barcodes))
            or np.unique(analyzed_indices).size != analyzed_indices.size
        ):
            raise ValueError("Invalid latent barcode indices. Use the full corrected.h5.")
        metadata = {}
        for key in _LATENTS:
            values = latents[key][:].ravel()
            if values.size != analyzed_indices.size:
                raise ValueError(f"{key} length differs from analyzed barcode count.")
            # Leave unanalyzed barcodes missing rather than assigning zero.
            per_barcode = np.full(len(barcodes), np.nan)
            per_barcode[analyzed_indices] = values
            metadata["cb_" + key] = per_barcode
    obs = pd.DataFrame(metadata, index=barcodes)
    obs["cb_analyzed"] = np.isfinite(obs["cb_cell_probability"])
    return corrected, obs, var


def _attach_cellbender_counts(adata, file):
    if adata.is_view or adata.isbacked or "log1p" in adata.uns or "uncorrected" in adata.layers:
        raise ValueError("Start with in-memory unnormalized STARsolo X before switching.")
    if "cellbender" in adata.layers:
        raise ValueError("CellBender layer already exists. Reload original data to replace it.")
    corrected, obs, var = _read_cellbender_h5(file)
    rows = _align_indices(obs.index, adata.obs_names, "barcodes")
    cols = _align_indices(pd.Index(var["gene_ids"]), pd.Index(adata.var["gene_ids"]), "gene IDs")
    if len(var) != adata.n_vars:
        raise ValueError("Expected the same full gene set as STARsolo.")
    # Match each axis to STARsolo, including the corresponding metadata.
    if rows is not None:
        corrected, obs = corrected[rows], obs.iloc[rows]
    if cols is not None:
        corrected, var = corrected[:, cols], var.iloc[cols]
    # Use floating point before subtraction to avoid unsigned underflow.
    original_totals = np.asarray(adata.X.sum(axis=1)).ravel().astype(np.float64)
    corrected_totals = np.asarray(corrected.sum(axis=1)).ravel().astype(np.float64)
    if np.any(corrected_totals > original_totals):
        raise ValueError("Corrected totals exceed original totals. Verify input library and X.")
    adata.layers["cellbender"] = corrected
    adata.var["ambient_expression"] = var["ambient_expression"].to_numpy()
    for key in obs:
        adata.obs[key] = obs[key].to_numpy()
    adata.obs["counts_original"] = original_totals
    adata.obs["counts_corrected"] = corrected_totals
    adata.obs["counts_removed"] = original_totals - corrected_totals
    # Percent removed is undefined for a barcode with no original counts.
    adata.obs["pct_removed"] = np.divide(
        100 * (original_totals - corrected_totals),
        original_totals,
        out=np.full_like(original_totals, np.nan),
        where=original_totals > 0,
    )
    adata.uns["qc_counts_source"] = "original"


# --------------------------------------------------------------------------
# Internal utilities for per-library QC
# --------------------------------------------------------------------------


def _get_library_id(adata, label=""):
    if "library_id" in adata.obs:
        ids = adata.obs["library_id"].dropna().unique()
        if len(ids) > 1:
            raise ValueError("Run QC separately for each capture library.")
        if len(ids):
            return str(label or ids[0])
    return str(label or adata.uns.get("library_id", "library"))


def _refresh_mito_ribo_qc(adata, recompute=False, *, required=None):
    """Always refresh. Prefer existing boolean masks over symbol heuristics."""
    # Existing masks take priority over symbol matching. The legacy
    # recompute argument does not disable the refresh.
    names = adata.var_names.str.lower()
    for key, pattern in (("mito", r"^mt-"), ("ribo", r"^rp[sl](?:[0-9]|p[012]$)")):
        if key not in adata.var:
            adata.var[key] = names.str.contains(pattern)
        mask = adata.var[key]
        if not pd.api.types.is_bool_dtype(mask) or mask.isna().any():
            raise ValueError(f"Set var[{key!r}] to a complete boolean mask.")
        if key == required and not mask.any():
            raise ValueError(f"No {key} genes matched. Supply a curated var[{key!r}] mask.")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mito", "ribo"], percent_top=None, inplace=True)


def _filter_and_plot_histogram(adata, key, low, high, library_id, save_path, filter_cells):
    label = _get_library_id(adata, library_id)
    if not (0 <= low <= high):
        raise ValueError("Expected 0 <= lower threshold <= upper threshold.")
    is_barcode_filter = key == "barcode"
    # UMI thresholds include both endpoints. Percentage filters exclude
    # both endpoints, including zero when the lower threshold is zero.
    if is_barcode_filter:
        counts = adata.X
        adata.obs["total_counts"] = np.asarray(counts.sum(axis=1)).ravel()
        adata.obs["n_genes_by_counts"] = np.asarray((counts > 0).sum(axis=1)).ravel()
        values = adata.obs["total_counts"].to_numpy()
        keep = (values >= low) & (values <= high)
    else:
        _refresh_mito_ribo_qc(adata, required=key)
        values = adata.obs[f"pct_counts_{key}"].to_numpy()
        keep = np.isfinite(values) & (values > low) & (values < high)
    source = adata.uns.get("qc_counts_source", "original")
    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    if is_barcode_filter:
        # Weight the barcode histogram by UMI contribution, not cell frequency.
        bins = np.geomspace(1, max(1e6, values.max(initial=0)), 101)
        ax.hist(values, bins=bins, weights=values / max(1, values.sum()))
        ax.set(xscale="log", xlabel="UMIs per barcode", ylabel="Fraction of all UMIs")
    else:
        ax.hist(values[np.isfinite(values)], bins=100)
        ax.set(yscale="log", xlabel=f"{key.capitalize()} counts (%)", ylabel="Cells")
    for threshold in (low, high):
        if np.isfinite(threshold) and (not is_barcode_filter or threshold > 0):
            ax.axvline(threshold, color="firebrick", ls="--")
    ax.set_title(f"{label} ({source})\n{keep.sum():,}/{len(values):,} pass")
    fig.tight_layout()
    if save_path is not None:
        path = Path(save_path)
        path.mkdir(exist_ok=True, parents=True)
        fig.savefig(path / f"{key}_hist_{label}_{source}.png")
    plt.show()
    plt.close(fig)
    return _record_filter_result(adata, keep, key, label, filter_cells)


def _record_filter_result(adata, keep, key, label, filter_cells):
    # Record the decision and count source on all cells before subsetting.
    keep = np.asarray(keep, dtype=bool)
    adata.obs[f"pass_{key}"] = keep
    adata.obs[f"qc_source_{key}"] = pd.Categorical.from_codes(
        np.zeros(adata.n_obs, dtype=int), [adata.uns.get("qc_counts_source", "original")]
    )
    print(f"{label} {key}: {keep.sum():,}/{len(keep):,} pass")
    return adata[keep].copy() if filter_cells else adata
