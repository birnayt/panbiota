"""Authoritative registry of the 16 PANBIOTA methods (+ optional Orrery explorer) and lazy backend loader."""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.util
from types import ModuleType
from typing import Dict, Tuple


@dataclass(frozen=True)
class ToolSpec:
    """Metadata specification for one method in the PANBIOTA ecosystem."""

    key: str
    name: str
    dist_name: str
    import_name: str
    min_version: str
    category: str  # "single-cell" | "genomics" | "explorer"
    extra: str
    pypi_live: bool
    summary: str
    entrypoints: Tuple[str, ...]
    core: bool = True


TOOLS: Tuple[ToolSpec, ...] = (
    # --- Single-Cell, Spatial & Epigenomics ---
    ToolSpec(
        key="pp",
        name="Meniscus",
        dist_name="meniscus-sc",
        import_name="meniscus",
        min_version="0.8.0",
        category="single-cell",
        extra="sc",
        pypi_live=True,
        summary="Ambient RNA removal, doublet detection, count denoising & batch integration",
        entrypoints=("pb.pp",),
    ),
    ToolSpec(
        key="embed",
        name="MERIDIAN",
        dist_name="meridian-embed",
        import_name="meridian",
        min_version="0.6.0",
        category="single-cell",
        extra="sc",
        pypi_live=True,
        summary="Multi-scale 2D/3D manifold embedding & zero-drift online transform",
        entrypoints=("pb.embed",),
    ),
    ToolSpec(
        key="cluster",
        name="FISSURE",
        dist_name="fissure-cluster",
        import_name="fissure",
        min_version="0.4.1",
        category="single-cell",
        extra="sc",
        pypi_live=True,
        summary="Zero-tuning hierarchical clustering & online cell assignment",
        entrypoints=("pb.cluster",),
    ),
    ToolSpec(
        key="traj",
        name="Rheon",
        dist_name="rheon-sc",
        import_name="rheon",
        min_version="0.4.0",
        category="single-cell",
        extra="sc",
        pypi_live=True,
        summary="Splicing-free manifold flow, pseudotime, cell cycles & fate inference",
        entrypoints=("pb.traj",),
    ),
    ToolSpec(
        key="da",
        name="Fulcrum",
        dist_name="fulcrum-sc",
        import_name="fulcrum",
        min_version="0.9.0",
        category="single-cell",
        extra="sc",
        pypi_live=True,
        summary="Cluster-free donor-aware differential abundance & intrinsic state shifts",
        entrypoints=("pb.da",),
    ),
    ToolSpec(
        key="grn",
        name="Nomos",
        dist_name="nomos-grn",
        import_name="nomos",
        min_version="2.0.0",
        category="single-cell",
        extra="sc",
        pypi_live=True,
        summary="Causal gene regulatory network inference & perturbation simulation",
        entrypoints=("pb.grn",),
    ),
    ToolSpec(
        key="spatial",
        name="SOLSTICE",
        dist_name="solstice-spatial",
        import_name="solstice",
        min_version="0.7.3",
        category="single-cell",
        extra="sc",
        pypi_live=True,
        summary="Spatial domains, spatially variable genes & cell-cell signaling",
        entrypoints=("pb.spatial",),
    ),
    ToolSpec(
        key="search",
        name="PARALLAX",
        dist_name="parallax-align",
        import_name="parallax",
        min_version="0.10.2",
        category="genomics",
        extra="genomics",
        pypi_live=True,
        summary="Structure-aware translated DNA & protein remote homology search",
        entrypoints=("pb.search", "pb.index_proteins"),
    ),
    ToolSpec(
        key="de",
        name="Isocline",
        dist_name="isocline",
        import_name="isocline",
        min_version="0.3.3",
        category="single-cell",
        extra="sc",
        pypi_live=True,
        summary="Donor-aware continuous single-cell & bulk differential expression",
        entrypoints=("pb.de", "pb.de_bulk"),
    ),
    ToolSpec(
        key="atac",
        name="INTAGLIO",
        dist_name="intaglio-atac",
        import_name="intaglio",
        min_version="0.4.4",
        category="single-cell",
        extra="sc",
        pypi_live=True,
        summary="Peak-free scATAC-seq embedding, Tn5-deconvolved TF footprinting & cis-linking",
        entrypoints=("pb.atac",),
    ),
    # --- Sequencing, Assembly, Variants, Annotation & Phylogeny ---
    ToolSpec(
        key="map",
        name="VERNIER",
        dist_name="vernier-sc",
        import_name="vernier",
        min_version="0.2.0",
        category="genomics",
        extra="genomics",
        pypi_live=True,
        summary="Blind-chemistry single-cell short- & long-read mapper and quantifier",
        entrypoints=("pb.map",),
    ),
    ToolSpec(
        key="assemble_transcriptome",
        name="WEFT",
        dist_name="weft-asm",
        import_name="weft",
        min_version="0.2.0",
        category="genomics",
        extra="genomics",
        pypi_live=True,
        summary="De novo & reference-guided isoform transcriptome assembler",
        entrypoints=("pb.assemble_transcriptome",),
    ),
    ToolSpec(
        key="call_variants",
        name="CHIASM",
        dist_name="chiasm",
        import_name="chiasm",
        min_version="1.6.1",
        category="genomics",
        extra="genomics",
        pypi_live=True,
        summary="Unified SNP, indel, mosaic, SV & trio/duo joint phased variant caller",
        entrypoints=("pb.call_variants", "pb.call_trio", "pb.trio_call"),
    ),
    ToolSpec(
        key="align",
        name="CLADON",
        dist_name="cladon",
        import_name="cladon",
        min_version="1.0.0",
        category="genomics",
        extra="genomics",
        pypi_live=True,
        summary="Structure-aware multiple sequence alignment & phylogenetic tree inference",
        entrypoints=("pb.align", "pb.tree", "pb.align_and_tree"),
    ),
    ToolSpec(
        key="annotate",
        name="SCANSION",
        dist_name="scansion",
        import_name="scansion",
        min_version="1.0.0",
        category="genomics",
        extra="genomics",
        pypi_live=True,
        summary="Zero-retrain eukaryotic & prokaryotic gene prediction and annotation",
        entrypoints=("pb.annotate",),
    ),
    ToolSpec(
        key="assemble_genome",
        name="Carina",
        dist_name="carina-asm",
        import_name="carina",
        min_version="0.4.0",
        category="genomics",
        extra="genomics",
        pypi_live=True,
        summary="Haplotype-resolved de novo & trio-binned genome assembler across short, long & hybrid reads",
        entrypoints=("pb.assemble_genome", "pb.call_trio", "pb.trio_call"),
    ),
    # --- Spatial Subcellular Segmentation (Measured Handoff -> pb.run_spatial) ---
    ToolSpec(
        key="segment",
        name="SEPTUM",
        dist_name="septum",
        import_name="septum",
        min_version="0.3.1",
        category="single-cell",
        extra="spatial-seg",
        pypi_live=True,
        summary="Zero-tuning 2D/3D spatial transcript-to-cell segmentation (feeds pb.run_spatial)",
        entrypoints=("pb.segment",),
        core=False,
    ),
    # --- Registered Companion Ecosystem Tools (Version & Doctor Checks) ---
    ToolSpec(
        key="somatic",
        name="SOLVUS",
        dist_name="solvus",
        import_name="solvus",
        min_version="0.4.0",
        category="genomics",
        extra="wave3",
        pypi_live=True,
        summary="Joint somatic SNV/indel, allele-specific CNV, purity/ploidy & clonal structure caller",
        entrypoints=(),
        core=False,
    ),
    ToolSpec(
        key="finemap",
        name="APSIDAL",
        dist_name="apsidal",
        import_name="apsidal",
        min_version="0.3.0",
        category="genomics",
        extra="wave3",
        pypi_live=True,
        summary="LD-mismatch-robust GWAS fine-mapping, colocalization & variant-to-gene linking",
        entrypoints=(),
        core=False,
    ),
    ToolSpec(
        key="metagenomics",
        name="LITTORAL",
        dist_name="littoral",
        import_name="littoral",
        min_version="0.3.0",
        category="genomics",
        extra="wave3",
        pypi_live=True,
        summary="Low-RAM clinical metagenomics profiler, pathogen detector & AMR caller",
        entrypoints=(),
        core=False,
    ),
    ToolSpec(
        key="proteomics",
        name="CUPELLA",
        dist_name="cupella",
        import_name="cupella",
        min_version="0.2.0",
        category="proteomics",
        extra="wave3",
        pypi_live=True,
        summary="Entrapment-audited DIA/DDA mass-spectrometry proteomics & PTM localization",
        entrypoints=(),
        core=False,
    ),
    # --- Optional Interactive Observatory ---
    ToolSpec(
        key="explore",
        name="Orrery",
        dist_name="orrery-sc",
        import_name="orrery",
        min_version="0.1.0",
        category="explorer",
        extra="explore",
        pypi_live=True,
        summary="Interactive billion-scale single-cell observatory for .h5ad files",
        entrypoints=("pb.explore",),
        core=False,
    ),
)

TOOLS_BY_KEY: Dict[str, ToolSpec] = {spec.key: spec for spec in TOOLS}
CORE_TOOLS: Tuple[ToolSpec, ...] = tuple(spec for spec in TOOLS if spec.core)


class MissingBackendError(ImportError):
    """Raised when a PANBIOTA entrypoint requires an optional backend package that is not installed."""

    def __init__(self, spec: ToolSpec, caller: str | None = None) -> None:
        self.spec = spec
        self.caller = caller or (spec.entrypoints[0] if spec.entrypoints else spec.name)
        self.dist_name = spec.dist_name
        self.install_hint = f"pip install {spec.dist_name}"
        self.extra_hint = f'pip install "panbiota[{spec.extra}]"'
        msg = (
            f"{self.caller}() requires {spec.name} (`{spec.dist_name}>={spec.min_version}`), "
            f"which is not installed in the active Python environment.\n"
            f"Install it with:\n"
            f"  {self.install_hint}\n"
            f"or install the matching PANBIOTA extra:\n"
            f"  {self.extra_hint}"
        )
        super().__init__(msg)


def get_installed_version(dist_name: str) -> str | None:
    """Return installed version string for a registered PyPI distribution without importing it."""
    import importlib.metadata

    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def load_backend(tool_key: str, caller: str | None = None) -> Tuple[ModuleType, ToolSpec, str]:
    """Lazily import a registered backend module, raising MissingBackendError if uninstalled."""
    if tool_key not in TOOLS_BY_KEY:
        raise KeyError(f"Unknown PANBIOTA backend key: {tool_key!r}")
    spec = TOOLS_BY_KEY[tool_key]
    try:
        mod = importlib.import_module(spec.import_name)
    except ImportError as exc:
        # Distinguish a missing backend package from a broken transitive dependency inside an installed backend.
        if exc.name == spec.import_name or importlib.util.find_spec(spec.import_name) is None:
            raise MissingBackendError(spec, caller=caller) from exc
        raise
    version = get_installed_version(spec.dist_name) or str(getattr(mod, "__version__", "unknown"))
    return mod, spec, version
