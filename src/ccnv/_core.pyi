"""Type stubs for the compiled ccnv._core Rust extension module."""

from collections.abc import Iterable, Sequence
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from ccnv.models.results import ScanAlignmentResult as _ScanAlignmentResult

CORE_VERSION: str
"""Compiled ``ccnv-core`` Rust extension crate version from ``Cargo.toml``."""

FRAG_BAND_EDGES: tuple[int, ...]
"""25 integer fragment-length boundaries defining the 24 variable-width bands in `[30, 601)`."""

GC_QUANTILE_EDGES: tuple[float, ...]
"""9 GC-fraction breakpoints `(0.0, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.65, 1.0)` defining 8 sub-bin GC quantile bands."""

NUM_MOTIF_GROUPS: Final[int]
"""Number of symmetric 5' dinucleotide cleavage-motif groups per genomic bin (`8`)."""

__all__ = [
    "CORE_VERSION",
    "FRAG_BAND_EDGES",
    "GC_QUANTILE_EDGES",
    "NUM_MOTIF_GROUPS",
    "pelt_weighted_l2",
    "read_alignment_header",
    "read_fasta_contigs_core",
    "scan_alignment_bins",
    "scan_bigwig_means",
    "scan_fasta_gc_counts",
    "scan_fasta_gc_unindexed",
    "write_bgzf_indexed",
]

def pelt_weighted_l2(
    signal: NDArray[np.float64],
    penalty: float,
    min_size: int = 2,
    jump: int = 1,
) -> list[int]:
    """Run compiled Rust weighted L2 PELT change-point segmentation.

    Guarantees exact global Optimal Partitioning optimality on the configured
    ``jump`` breakpoint grid for all ``min_size >= 1`` and first-minimum
    tie-breaking via delayed Killick pruning.

    Args:
        signal: ``(N, 2)`` float64 matrix of ``(values, weights)``.
        penalty: Per-changepoint penalty constant (e.g. mBIC).
        min_size: Minimum segment length in bins.
        jump: Candidate breakpoint stride in bins.

    Returns:
        Sorted 0-based right-endpoint breakpoints ending at ``N``, returning
        ``[]`` for ``N == 0`` and ``[N]`` for ``0 < N < 2 * min_size``.
    """

def read_alignment_header(
    path: str,
    fasta_path: str | None = None,
) -> list[tuple[str, int]]:
    """Read ordered ``(contig_name, contig_length)`` pairs from a BAM or CRAM header.

    Args:
        path: Filesystem path to the BAM or CRAM alignment file.
        fasta_path: Optional reference FASTA path when required by CRAM headers.

    Returns:
        Ordered list of ``(contig_name, contig_length)`` tuples from the alignment header.
    """

def scan_alignment_bins(
    path: str,
    contigs: Sequence[tuple[str, int]],
    bin_size: int,
    min_mapq: int = 1,
    require_proper_pair: bool = True,
    threads: int = 1,
    fasta_path: str | None = None,
    collect_bands: bool = True,
    se_fragment_length: int = 0,
    *,
    exclude_duplicates: bool = True,
    exclude_secondary: bool = True,
    exclude_supplementary: bool = True,
    exclude_unmapped: bool = True,
    collect_motifs: bool = True,
) -> _ScanAlignmentResult:
    """Stream BAM/CRAM reads sequentially or across parallel 50 Mb indexed tiles.

    Args:
        path: Filesystem path to the BAM or CRAM file.
        contigs: Ordered target ``(contig_name, contig_length)`` pairs to bin.
        bin_size: Fixed genomic window width in base pairs.
        min_mapq: Minimum mapping quality threshold.
        require_proper_pair: Require SAM proper-pair flag for paired-end fragment midpoint binning.
        threads: Worker thread budget for parallel tile scanning and decompression.
        fasta_path: Reference FASTA path (required for CRAM decoding).
        collect_bands: Populate the 24-band per-bin fragment length histogram matrix.
        se_fragment_length: Optional single-end fragment extension length in base pairs.
        exclude_duplicates: Skip PCR/optical duplicate reads.
        exclude_secondary: Skip secondary alignments.
        exclude_supplementary: Skip supplementary chimeric alignments.
        exclude_unmapped: Skip unmapped reads.
        collect_motifs: Populate the 8-channel per-bin 5' dinucleotide cleavage-motif matrix.

    Returns:
        Structured dictionary of per-bin count, capped MAPQ sum (``mapq_sum``), 8-channel 5' cleavage-motif (``motif_groups``), and fragmentomic arrays, length histograms, 256 5' 4-mer motif counts, and QC tallies.
    """

def read_fasta_contigs_core(fasta_path: str) -> list[tuple[str, int]]:
    """Read ordered ``(contig_name, length)`` records from a FASTA index or raw FASTA file."""

def scan_fasta_gc_counts(
    fasta_path: str,
    contigs: Sequence[tuple[str, int]],
    bin_size: int,
    threads: int = 1,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32]]:
    """Scan a FASTA file and return per-bin GC base counts, valid base counts, and 8-quantile window counts."""

def scan_fasta_gc_unindexed(
    fasta_path: str,
    bin_size: int,
) -> tuple[
    list[tuple[str, int]],
    NDArray[np.uint32],
    NDArray[np.uint32],
    NDArray[np.uint32],
]:
    """Stream an unindexed FASTA file once and return contig lengths plus per-bin GC base counts, valid base counts, and 8-quantile window counts."""

def scan_bigwig_means(
    bw_path: str,
    contigs: Sequence[tuple[str, int]],
    bin_size: int,
    full_bin_denominator: bool = False,
) -> NDArray[np.float32]:
    """Compute per-bin mean track values from a BigWig file across target contigs with UCSC/plain alias resolution."""

def write_bgzf_indexed(
    gz_path: str,
    preset: Literal["bed", "vcf"],
    contig_names: Sequence[str],
    max_contig_len: int,
    chunks: Iterable[bytes],
    threads: int = 1,
) -> str:
    """Stream byte chunks through a multi-threaded BGZF encoder while building a ``.tbi`` or ``.csi`` index."""
