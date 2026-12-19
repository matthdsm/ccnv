"""Type stubs for the compiled ccnv._core Rust extension module."""

from collections.abc import Iterable, Sequence
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from ccnv.models.results import ScanAlignmentResult as _ScanAlignmentResult

CORE_VERSION: Final[str]
"""Compiled ``ccnv-core`` Rust extension crate version from ``Cargo.toml``."""

FRAG_BAND_EDGES: Final[tuple[int, ...]]
"""25 integer fragment-length boundaries defining the 24 variable-width bands in `[30, 601)`."""

GC_QUANTILE_EDGES: Final[tuple[float, ...]]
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
        penalty: Per-changepoint penalty constant (e.g. variance-inflated BIC).
        min_size: Minimum segment length in bins.
        jump: Candidate breakpoint stride in bins.

    Returns:
        Sorted 0-based right-endpoint breakpoints ending at ``N``, returning
        ``[]`` for ``N == 0`` and ``[N]`` for ``0 < N < 2 * min_size``.

    Raises:
        InvalidInputError: If ``signal`` is not 2D ``(N, 2)``, contains
            non-finite values or negative weights, or ``penalty``,
            ``min_size``, or ``jump`` is invalid.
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

    Raises:
        AlignmentError: If opening the alignment or reference fails, or the
            header is missing or malformed.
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
        Structured dictionary of per-bin count, capped MAPQ sum (``mapq_sum``), 8-channel 5' cleavage-motif (``motif_groups``), and fragmentomic arrays, length histograms, 256 5' 4-mer motif counts, ``paired_end`` layout flag, and QC tallies.

    Raises:
        AlignmentError: If arguments are invalid, alignment/index/FASTA I/O
            fails, or target contigs are missing or mismatched against the header.
    """

def read_fasta_contigs_core(fasta_path: str) -> list[tuple[str, int]]:
    """Read ordered ``(contig_name, length)`` records from a FASTA index or raw FASTA file.

    Args:
        fasta_path: Filesystem path to an uncompressed FASTA file (with optional ``.fai`` index).

    Returns:
        Ordered list of ``(contig_name, length)`` tuples from the index or sequence headers.

    Raises:
        CovariateError: If reading or parsing the FASTA or ``.fai`` index fails.
    """

def scan_fasta_gc_counts(
    fasta_path: str,
    contigs: Sequence[tuple[str, int]],
    bin_size: int,
    threads: int = 1,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32]]:
    """Scan a FASTA file and return per-bin GC base counts, valid base counts, and 8-quantile window counts.

    Args:
        fasta_path: Filesystem path to an indexed uncompressed FASTA file.
        contigs: Ordered target ``(contig_name, contig_length)`` pairs to scan.
        bin_size: Fixed genomic window width in base pairs.
        threads: Worker thread budget for parallel contig scanning.

    Returns:
        Tuple of ``(gc_bases, valid_bases, gc_quantile_counts)`` where the
        first two arrays are 1D ``(N_bins,)`` uint32 and ``gc_quantile_counts``
        is 2D ``(N_bins, 8)`` uint32.

    Raises:
        CovariateError: If parameters are invalid, FASTA/``.fai`` I/O fails, or
            contig bounds mismatch the index.
    """

def scan_fasta_gc_unindexed(
    fasta_path: str,
    bin_size: int,
) -> tuple[
    list[tuple[str, int]],
    NDArray[np.uint32],
    NDArray[np.uint32],
    NDArray[np.uint32],
]:
    """Stream an unindexed FASTA file once and return contig lengths plus per-bin GC base counts, valid base counts, and 8-quantile window counts.

    Args:
        fasta_path: Filesystem path to an uncompressed FASTA file.
        bin_size: Fixed genomic window width in base pairs.

    Returns:
        Tuple of ``(contigs, gc_bases, valid_bases, gc_quantile_counts)`` with
        1D ``(N_bins,)`` uint32 base counts and 2D ``(N_bins, 8)`` uint32
        sub-bin GC quantile counts.

    Raises:
        CovariateError: If ``bin_size`` is invalid or reading/parsing the FASTA fails.
    """

def scan_bigwig_means(
    bw_path: str,
    contigs: Sequence[tuple[str, int]],
    bin_size: int,
    full_bin_denominator: bool = False,
) -> NDArray[np.float32]:
    """Compute per-bin mean track values from a BigWig file across target contigs with UCSC/plain alias resolution.

    Args:
        bw_path: Filesystem path to the BigWig file.
        contigs: Ordered target ``(contig_name, contig_length)`` pairs to aggregate.
        bin_size: Fixed genomic window width in base pairs.
        full_bin_denominator: Divide summed signal by full bin width rather than covered bases.

    Returns:
        1D float32 array of per-bin mean values across all target contigs.

    Raises:
        CovariateError: If arguments are invalid or BigWig reading fails.
    """

def write_bgzf_indexed(
    gz_path: str,
    preset: Literal["bed", "vcf"],
    contig_names: Sequence[str],
    max_contig_len: int,
    chunks: Iterable[bytes],
    threads: int = 1,
) -> str:
    """Stream byte chunks through a multi-threaded BGZF encoder while building a ``.tbi`` or ``.csi`` index.

    Args:
        gz_path: Destination output path for the BGZF-compressed file.
        preset: Coordinate preset (case-insensitive ``"bed"`` or ``"vcf"``).
        contig_names: Ordered contig names matching the emitted records.
        max_contig_len: Maximum contig length used to select Tabix (``.tbi``) vs. CSI (``.csi``).
        chunks: Iterable of UTF-8 byte chunks forming the uncompressed file body.
        threads: Worker thread budget for BGZF block compression.

    Returns:
        Filesystem path to the written ``.tbi`` or ``.csi`` index file.

    Raises:
        ValueError: If ``preset``, ``threads``, coordinates, or emitted BED/VCF records are invalid.
        OSError: If creating directories or writing the BGZF or index file fails.
    """
