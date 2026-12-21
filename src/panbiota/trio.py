"""One-click zero-tuning trio/duo/proband assembly, native read/assembly lift, and joint variant calling."""
from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import inspect
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any
import warnings

from ._registry import load_backend

_ASCII_WS = b" \t\r\n\v\f"


@dataclass
class TrioCallResult:
    """Structured output of a one-click PANBIOTA trio/duo/proband calling run."""

    vcf_path: Path
    tbi_path: Path | None
    mode: str  # "proband_only" | "duo_maternal" | "duo_paternal" | "full_trio"
    n_total_calls: int
    n_snp: int
    n_mnv: int
    n_indel: int
    n_sv: int
    n_asm_and_read: int
    n_asm_only: int
    n_read_only: int
    n_paternal: int
    n_maternal: int
    n_both: int
    n_denovo: int
    n_mendelian_violation: int
    n_untransmitted: int
    elapsed_s: float
    stage_timings: dict[str, float] = field(default_factory=dict)
    assembly_stats: dict[str, Any] = field(default_factory=dict)
    align_stats: dict[str, Any] = field(default_factory=dict)
    workdir: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vcf_path": str(self.vcf_path),
            "tbi_path": str(self.tbi_path) if self.tbi_path else None,
            "mode": self.mode,
            "n_total_calls": self.n_total_calls,
            "n_snp": self.n_snp,
            "n_mnv": self.n_mnv,
            "n_indel": self.n_indel,
            "n_sv": self.n_sv,
            "n_asm_and_read": self.n_asm_and_read,
            "n_asm_only": self.n_asm_only,
            "n_read_only": self.n_read_only,
            "n_paternal": self.n_paternal,
            "n_maternal": self.n_maternal,
            "n_both": self.n_both,
            "n_denovo": self.n_denovo,
            "n_mendelian_violation": self.n_mendelian_violation,
            "n_untransmitted": self.n_untransmitted,
            "elapsed_s": self.elapsed_s,
            "stage_timings": self.stage_timings,
            "assembly_stats": self.assembly_stats,
            "align_stats": self.align_stats,
            "workdir": str(self.workdir) if self.workdir else None,
        }


def _parse_version_tuple(ver: str) -> tuple[int, int, int] | None:
    """Extract a 3-part numeric version tuple (e.g. '1.4' -> (1, 4, 0)); None if unparseable."""
    m = re.match(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", str(ver))
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0))


def _scan_and_validate_fasta_for_fai(
    fasta_path: Path,
    *,
    display_path: Path | None = None,
) -> tuple[list[tuple[str, int, int, int, int]], bool]:
    """Scan a plain FASTA file for `.fai` indexing and verify strictly uniform faidx layout.

    Returns `(entries, is_uniform)`. `is_uniform` is False when any sequence line contains spaces
    or tabs, any blank line appears between a record's header and its final base, or non-final
    sequence lines differ in base count or byte width. Raises `ValueError` on empty or 0-length
    contigs.
    """
    label = display_path or fasta_path
    entries: list[tuple[str, int, int, int, int]] = []
    cur_name: str | None = None
    cur_len = 0
    cur_offset = 0
    line_bases = 0
    line_width = 0
    saw_short_line = False
    saw_blank_in_record = False
    is_uniform = True

    with fasta_path.open("rb") as fh:
        while True:
            raw = fh.readline()
            if not raw:
                break
            if raw.startswith(b">"):
                if cur_name is not None:
                    if cur_len == 0:
                        raise ValueError(f"Reference contig {cur_name!r} has 0 bases in {label}")
                    entries.append((cur_name, cur_len, cur_offset, line_bases, line_width))
                hdr = raw[1:].strip().split()
                if not hdr:
                    raise ValueError(f"Reference FASTA contains an empty sequence header in {label}")
                cur_name = hdr[0].decode("utf-8")
                cur_len = 0
                cur_offset = fh.tell()
                line_bases = 0
                line_width = 0
                saw_short_line = False
                saw_blank_in_record = False
            else:
                cleaned = raw.translate(None, _ASCII_WS)
                if not cleaned:
                    if cur_name is not None:
                        saw_blank_in_record = True
                    continue
                if cur_name is None:
                    raise ValueError(f"Reference FASTA has sequence data before the first '>' header: {label}")
                stripped_eol = raw.rstrip(b"\r\n")
                if cleaned != stripped_eol or saw_blank_in_record or saw_short_line:
                    is_uniform = False
                lb = len(cleaned)
                lw = len(raw)
                if line_bases == 0:
                    line_bases = lb
                    line_width = lw
                elif lb == line_bases and lw == line_width:
                    pass
                elif lb <= line_bases and lw <= line_width:
                    saw_short_line = True
                else:
                    is_uniform = False
                cur_len += lb

    if cur_name is not None:
        if cur_len == 0:
            raise ValueError(f"Reference contig {cur_name!r} has 0 bases in {label}")
        entries.append((cur_name, cur_len, cur_offset, line_bases, line_width))
    if not entries:
        raise ValueError(f"Reference FASTA contains no sequences: {label}")
    return entries, is_uniform


def _rewrap_fasta_uniform(
    src_path: Path,
    dst_path: Path,
    *,
    width: int = 80,
    display_path: Path | None = None,
) -> None:
    """Write a uniformly wrapped (80 bp, LF, whitespace-free) copy of a FASTA for valid faidx seeking."""
    label = display_path or src_path
    cur_name: bytes | None = None
    buf = bytearray()

    def _flush(out_fh: Any) -> None:
        nonlocal buf
        if cur_name is None:
            return
        if not buf:
            raise ValueError(f"Reference contig {cur_name.decode('utf-8', 'replace')!r} has 0 bases in {label}")
        out_fh.write(b">" + cur_name + b"\n")
        with memoryview(buf) as mv:
            for i in range(0, len(buf), width):
                out_fh.write(mv[i : i + width])
                out_fh.write(b"\n")
        buf.clear()

    with src_path.open("rb") as inp, dst_path.open("wb") as out:
        for raw in inp:
            if raw.startswith(b">"):
                _flush(out)
                hdr = raw[1:].strip().split()
                if not hdr:
                    raise ValueError(f"Reference FASTA contains an empty sequence header in {label}")
                cur_name = hdr[0]
            else:
                cleaned = raw.translate(None, _ASCII_WS)
                if cleaned:
                    if cur_name is None:
                        raise ValueError(f"Reference FASTA has sequence data before the first '>' header: {label}")
                    buf.extend(cleaned)
        _flush(out)


def _write_fai_atomic(fai_path: Path, entries: list[tuple[str, int, int, int, int]]) -> None:
    tmp_fai = fai_path.with_suffix(f".fai.{os.getpid()}.tmp")
    with tmp_fai.open("w", encoding="utf-8") as out:
        for name, length, offset, lb, lw in entries:
            out.write(f"{name}\t{length}\t{offset}\t{lb}\t{lw}\n")
    tmp_fai.replace(fai_path)


_REF_SCRATCH_NAMES: tuple[str, ...] = (
    "_panbiota_reference.fa",
    "_panbiota_reference.fa.fai",
    "_panbiota_reference_raw.fa",
)


def _unlink_if_exists(path: Path) -> None:
    if path.exists() or path.is_symlink():
        path.unlink()


def _check_no_workdir_collision(
    inputs: list[tuple[str, Path]],
    workdir: Path,
    reserved_names: tuple[str, ...],
) -> None:
    """Reject input files residing at reserved scratch/output paths inside `workdir`."""
    wd_resolved = workdir.resolve()
    reserved = {wd_resolved / name: name for name in reserved_names}
    for role, path in inputs:
        candidates = (path.resolve(), path.parent.resolve() / path.name)
        for candidate in candidates:
            name = reserved.get(candidate)
            if name is not None:
                raise ValueError(
                    f"{role} input path {path} collides with reserved workdir file "
                    f"{name!r} inside {wd_resolved}; choose a separate workdir."
                )


def _prepare_indexed_reference(ref_path: Path, workdir: Path) -> Path:
    """Return a plain FASTA path guaranteed to have a valid `.fai` index.

    Safely handles gzipped references, read-only reference directories, unevenly wrapped or
    whitespace-containing FASTAs, and reused `workdir` paths (never reusing stale workdir
    symlinks or stale `.fai` files).
    """
    _check_no_workdir_collision([("Reference", ref_path)], workdir, _REF_SCRATCH_NAMES)
    wd_ref = workdir / "_panbiota_reference.fa"
    wd_fai = Path(str(wd_ref) + ".fai")
    _unlink_if_exists(wd_ref)
    _unlink_if_exists(wd_fai)

    with ref_path.open("rb") as probe:
        magic = probe.read(2)

    if magic == b"\x1f\x8b":
        raw_decomp = workdir / "_panbiota_reference_raw.fa"
        _unlink_if_exists(raw_decomp)
        try:
            with gzip.open(ref_path, "rb") as src, raw_decomp.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            entries, is_uniform = _scan_and_validate_fasta_for_fai(raw_decomp, display_path=ref_path)
            if is_uniform:
                raw_decomp.replace(wd_ref)
            else:
                _rewrap_fasta_uniform(raw_decomp, wd_ref, display_path=ref_path)
                entries, _ = _scan_and_validate_fasta_for_fai(wd_ref, display_path=ref_path)
            _write_fai_atomic(wd_fai, entries)
            return wd_ref
        finally:
            _unlink_if_exists(raw_decomp)

    fai_existing = Path(str(ref_path) + ".fai")
    if fai_existing.is_file() and fai_existing.stat().st_size > 0 and ref_path.parent.resolve() != workdir.resolve():
        return ref_path

    entries, is_uniform = _scan_and_validate_fasta_for_fai(ref_path)
    if not is_uniform:
        _rewrap_fasta_uniform(ref_path, wd_ref, display_path=ref_path)
        entries, _ = _scan_and_validate_fasta_for_fai(wd_ref, display_path=ref_path)
        _write_fai_atomic(wd_fai, entries)
        return wd_ref

    if os.access(ref_path.parent, os.W_OK) and ref_path.parent.resolve() != workdir.resolve():
        _write_fai_atomic(fai_existing, entries)
        return ref_path

    wd_ref.symlink_to(ref_path)
    _write_fai_atomic(wd_fai, entries)
    return wd_ref


def _verify_trio_backend_capabilities(
    carina: Any,
    carina_ver: str,
    carina_min: str,
    chiasm: Any,
    chiasm_ver: str,
    chiasm_min: str,
) -> None:
    """Verify installed CARINA and CHIASM satisfy the registry minimum versions and trio APIs."""
    asm_fn = getattr(carina, "assemble", None)
    asm_params = inspect.signature(asm_fn).parameters if callable(asm_fn) else {}
    required_carina = {"maternal", "paternal", "out_hap1", "out_hap2"}
    c_vt = _parse_version_tuple(carina_ver)
    c_min = _parse_version_tuple(carina_min) or (0, 4, 0)
    if not required_carina.issubset(asm_params) or (c_vt is not None and c_vt < c_min):
        raise RuntimeError(
            f"pb.call_trio() requires `carina-asm>={carina_min}` with trio/duo haplotype assembly support "
            f"(found {carina_ver!r}). Upgrade with: pip install -U carina-asm"
        )
    ch_vt = _parse_version_tuple(chiasm_ver)
    ch_min = _parse_version_tuple(chiasm_min) or (1, 4, 0)
    if (
        not callable(getattr(chiasm, "align_batch_to_bam", None))
        or not callable(getattr(chiasm, "call_trio_joint", None))
        or (ch_vt is not None and ch_vt < ch_min)
    ):
        raise RuntimeError(
            f"pb.call_trio() requires `chiasm>={chiasm_min}` (`align_batch_to_bam` and `call_trio_joint`; "
            f"found {chiasm_ver!r}). Upgrade with: pip install -U chiasm"
        )


def call_trio(
    ref: str | os.PathLike[str],
    proband: str | os.PathLike[str],
    out_vcf: str | os.PathLike[str],
    *,
    maternal: str | os.PathLike[str] | None = None,
    paternal: str | os.PathLike[str] | None = None,
    proband_name: str = "PROBAND",
    maternal_name: str = "MATERNAL",
    paternal_name: str = "PATERNAL",
    region: str = "",
    workdir: str | os.PathLike[str] | None = None,
    keep_workdir: bool = False,
    threads: int | None = None,
    verbose: bool = False,
) -> TrioCallResult:
    """One-click zero-tuning end-to-end trio/duo/proband assembly, lift-over, and unified variant calling.

    Accepts unaligned FASTQ / FASTA (.gz supported) or unaligned BAM (uBAM) for:
      - Proband only (0 parents): phased diploid CARINA assembly + native lift + unified CHIASM calling.
      - Duo (proband + maternal OR paternal; experimental single-parent hap-mer binning): native lift + 2-sample phased VCF.
      - Full Trio (proband + maternal + paternal): trio-binned CARINA assembly + native lift of all 3 samples +
        joint assembly & read-backed unified 3-sample phased VCF with Mendelian INHERITANCE annotation.

    Requires zero external binaries (`minimap2`, `samtools`, `hifiasm`, `yak`, `bgzip`, `tabix`).
    Designed for regional and chromosome-scale in-memory assembly/lift/calling.

    Caution: Carina single-parent duo phasing is experimental
    (https://github.com/openevidence/carina#limitations).
    """
    t_start = time.perf_counter()
    carina, carina_spec, carina_ver = load_backend("assemble_genome", caller="pb.call_trio")
    chiasm, chiasm_spec, chiasm_ver = load_backend("call_variants", caller="pb.call_trio")
    _verify_trio_backend_capabilities(
        carina, carina_ver, carina_spec.min_version, chiasm, chiasm_ver, chiasm_spec.min_version
    )

    ref_p = Path(ref).resolve()
    prob_p = Path(proband).resolve()
    mat_p = Path(maternal).resolve() if maternal is not None else None
    pat_p = Path(paternal).resolve() if paternal is not None else None
    out_p = Path(out_vcf).resolve()

    if not ref_p.is_file():
        raise FileNotFoundError(f"Reference FASTA not found: {ref_p}")
    if not prob_p.is_file():
        raise FileNotFoundError(f"Proband reads not found: {prob_p}")
    if prob_p.stat().st_size == 0:
        raise ValueError(f"Proband read file is empty (0 bytes): {prob_p}")
    if mat_p is not None and not mat_p.is_file():
        raise FileNotFoundError(f"Maternal reads not found: {mat_p}")
    if pat_p is not None and not pat_p.is_file():
        raise FileNotFoundError(f"Paternal reads not found: {pat_p}")

    has_mat = mat_p is not None
    has_pat = pat_p is not None
    active_names = [proband_name]
    if has_mat:
        active_names.append(maternal_name)
    if has_pat:
        active_names.append(paternal_name)
    if any(not str(n).strip() for n in active_names):
        raise ValueError("Sample names (`proband_name`, `maternal_name`, `paternal_name`) must be non-empty.")
    if len(set(active_names)) != len(active_names):
        raise ValueError(f"Active sample names must be distinct (got {active_names}).")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    n_threads = int(threads or min(16, os.cpu_count() or 4))

    if has_mat and has_pat:
        mode = "full_trio"
    elif has_mat:
        mode = "duo_maternal"
    elif has_pat:
        mode = "duo_paternal"
    else:
        mode = "proband_only"

    tmp_ctx = None
    if workdir is not None:
        wd = Path(workdir).resolve()
        wd.mkdir(parents=True, exist_ok=True)
        keep_wd = True
    elif keep_workdir:
        wd = Path(tempfile.mkdtemp(prefix="panbiota_trio_")).resolve()
        keep_wd = True
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="panbiota_trio_")
        wd = Path(tmp_ctx.name).resolve()
        keep_wd = False

    try:
        reserved_names = [
            *_REF_SCRATCH_NAMES,
            "proband_all.fa",
            "hap1_pat.fa",
            "hap2_mat.fa",
            "carina_stats.json",
            "hap1_pat.bam",
            "hap2_mat.bam",
            "proband.bam",
        ]
        if has_mat:
            reserved_names.append("maternal.bam")
        if has_pat:
            reserved_names.append("paternal.bam")
        active_inputs: list[tuple[str, Path]] = [("Reference", Path(ref)), ("Proband", Path(proband))]
        if maternal is not None:
            active_inputs.append(("Maternal", Path(maternal)))
        if paternal is not None:
            active_inputs.append(("Paternal", Path(paternal)))
        _check_no_workdir_collision(active_inputs, wd, tuple(reserved_names))

        ref_p = _prepare_indexed_reference(ref_p, wd)
        # ------------------------------------------------------------------
        # Stage 1: Trio/Duo Hap-Mer Binning + Phased Diploid Assembly (CARINA)
        # ------------------------------------------------------------------
        t1 = time.perf_counter()
        asm_fa = wd / "proband_all.fa"
        hap1_fa = wd / "hap1_pat.fa"
        hap2_fa = wd / "hap2_mat.fa"
        asm_stats_path = wd / "carina_stats.json"
        for stale in (asm_fa, hap1_fa, hap2_fa, asm_stats_path):
            _unlink_if_exists(stale)
        asm_res = carina.assemble(
            reads=prob_p,
            out_fasta=asm_fa,
            maternal=mat_p,
            paternal=pat_p,
            out_hap1=hap1_fa,
            out_hap2=hap2_fa,
            out_stats=asm_stats_path,
            threads=n_threads,
        )
        t_stage1 = time.perf_counter() - t1

        asm_stats = dict(asm_res.stats)
        if asm_stats.get("mode") == "empty" or int(asm_stats.get("n_reads", 1)) == 0:
            raise ValueError(f"Proband read file contains zero reads: {prob_p}")

        # ------------------------------------------------------------------
        # Stage 2: Native Built-In Assembly & Raw-Read Lift-Over to Reference
        #          (Single Shared Minimizer Index -> Zero External minimap2!)
        # ------------------------------------------------------------------
        t2 = time.perf_counter()
        hap1_bam = wd / "hap1_pat.bam"
        hap2_bam = wd / "hap2_mat.bam"
        prob_bam = wd / "proband.bam"
        mat_bam = wd / "maternal.bam"
        pat_bam = wd / "paternal.bam"

        jobs: list[tuple[str, str, str, int, bool]] = []
        job_keys: list[str] = []
        if hap1_fa.is_file() and hap1_fa.stat().st_size > 0:
            jobs.append((str(hap1_fa), str(hap1_bam), proband_name, 1, True))
            job_keys.append("hap1")
        if hap2_fa.is_file() and hap2_fa.stat().st_size > 0:
            jobs.append((str(hap2_fa), str(hap2_bam), proband_name, 2, True))
            job_keys.append("hap2")
        jobs.append((str(prob_p), str(prob_bam), proband_name, 0, False))
        job_keys.append("proband")
        if has_mat:
            jobs.append((str(mat_p), str(mat_bam), maternal_name, 0, False))
            job_keys.append("maternal")
        if has_pat:
            jobs.append((str(pat_p), str(pat_bam), paternal_name, 0, False))
            job_keys.append("paternal")

        for _, out_bam, _, _, _ in jobs:
            bam_p = Path(out_bam)
            _unlink_if_exists(bam_p)
            _unlink_if_exists(Path(f"{out_bam}.bai"))

        aln_list = chiasm.align_batch_to_bam(str(ref_p), jobs, threads=n_threads)
        align_stats = {k: st.to_dict() for k, st in zip(job_keys, aln_list)}
        t_stage2 = time.perf_counter() - t2

        prob_mapped = align_stats.get("proband", {}).get("n_mapped")
        if prob_mapped is not None and int(prob_mapped) == 0:
            warnings.warn(
                f"Zero proband reads mapped to reference {ref_p.name!r}; verify reference build matches reads.",
                UserWarning,
                stacklevel=2,
            )

        # ------------------------------------------------------------------
        # Stage 3: Joint Assembly + Read-Backed Unified Multi-Sample Calling
        # ------------------------------------------------------------------
        t3 = time.perf_counter()
        joint_sum = chiasm.call_trio_joint(
            ref_path=str(ref_p),
            hap1_bam=str(hap1_bam) if "hap1" in align_stats else "",
            hap2_bam=str(hap2_bam) if "hap2" in align_stats else "",
            proband_bam=str(prob_bam),
            maternal_bam=str(mat_bam) if has_mat else "",
            paternal_bam=str(pat_bam) if has_pat else "",
            out_vcf=str(out_p),
            region=region,
            proband_name=proband_name,
            maternal_name=maternal_name,
            paternal_name=paternal_name,
            assembly_is_trio_binned=(has_mat or has_pat),
            threads=n_threads,
            verbose=verbose,
        )
        t_stage3 = time.perf_counter() - t3

        tbi_p = Path(str(out_p) + ".tbi")
        return TrioCallResult(
            vcf_path=out_p,
            tbi_path=tbi_p if tbi_p.is_file() else None,
            mode=mode,
            n_total_calls=int(joint_sum.n_total_calls),
            n_snp=int(joint_sum.n_snp),
            n_mnv=int(joint_sum.n_mnv),
            n_indel=int(joint_sum.n_indel),
            n_sv=int(joint_sum.n_sv),
            n_asm_and_read=int(joint_sum.n_asm_and_read),
            n_asm_only=int(joint_sum.n_asm_only),
            n_read_only=int(joint_sum.n_read_only),
            n_paternal=int(joint_sum.n_paternal),
            n_maternal=int(joint_sum.n_maternal),
            n_both=int(joint_sum.n_both),
            n_denovo=int(joint_sum.n_denovo),
            n_mendelian_violation=int(joint_sum.n_mendelian_violation),
            n_untransmitted=int(joint_sum.n_untransmitted),
            elapsed_s=round(time.perf_counter() - t_start, 3),
            stage_timings={
                "stage1_assembly_s": round(t_stage1, 3),
                "stage2_native_lift_s": round(t_stage2, 3),
                "stage3_joint_call_s": round(t_stage3, 3),
            },
            assembly_stats=asm_stats,
            align_stats=align_stats,
            workdir=wd if keep_wd else None,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# Alias matching the CLI subcommand name (`panbiota trio-call`)
trio_call = call_trio
