# Changelog

All notable changes to `panbiota` are documented in this file.

## 0.3.0

- Re-landed raw-count normalization delegation to `SOLSTICE >= 0.6.0` without Scanpy (PR #5) and pinned `solstice-spatial>=0.7.3` across all extras and `_registry.py` (cutting full-DLPFC Poisson null false SVGs from 7,793 to 0, lifting ARI from 0.530 to 0.571, and saving 157 MiB `pb.spatial` peak RSS at +43% 16-thread / +29% 1-thread full-DLPFC wall time).
- Updated minimum pins to verified fixed ecosystem releases (`meniscus-sc>=0.8.0`, `fulcrum-sc>=0.9.0`, `isocline>=0.3.3`, `nomos-grn>=2.0.0`, `solstice-spatial>=0.7.3`, `chiasm>=1.6.1`, `parallax-align>=0.10.2`, `intaglio-atac>=0.4.4`), cutting 5-seed end-to-end DA cell flip share on the 1,000-cell × 200-gene Kang 2018 subset from 71.9% to 0.0% and structured 3×-thinning DE false calls from 174 to 0 (with a documented upstream trade on structured Kang 3×-thinning DA false calls: 1,483 -> 3,379 of 12,315 cells).
- Propagated Meniscus zero-structure abstention (`has_latent_structure=False`, `(N, 0)` latent, or `K_raw == 0`) cleanly in `pb.run_scrna()` (matching `pb.run_atac()`).
- Defaulted `pb.grn(..., use_pseudotime=False)` so unoriented Rheon trajectories are opt-in, added missing-value-guarded `batch_key` and `donor_key` forwarding for `nomos-grn >= 2.0.0`, and added optional `block_key` forwarding and provenance logging for `fulcrum-sc >= 0.8.0`.
- Added optional `pb.segment()` (`septum>=0.3.1`, `[spatial-seg]` extra requiring a C++20 compiler) and `pb.run_spatial(transcripts_path=...)` wrapper for raw transcript clouds (not recommended over vendor segmentation by default), plus companion registry entries for `SOLVUS`, `APSIDAL`, `LITTORAL`, and `CUPELLA` in `panbiota doctor`.
- Added upstream known-issues cautions linking to each wrapped package's README and PANBIOTA's 5-class end-to-end null and invariance test suite (`tests/test_panbiota_nulls.py`).
- Merged community PRs: numeric donor categorical blocking (`C(donor)`, PR #3), collision-free paired sample IDs (PR #4), live cross-package scRNA tests (PR #6), and Patsy formula quoting for non-identifier/keyword column names (PR #7).

## 0.2.0

- Added one-click phased trio/duo/proband calling (`pb.call_trio`, `pb.trio_call`, `panbiota trio-call`, and `panbiota[trio]` extra) chaining `carina-asm >= 0.4.0` and `chiasm >= 1.4.0` with uniform-FASTA `.fai` validation and workdir collision guards (PR #2).
- Added optional `maternal`, `paternal`, `out_hap1`, and `out_hap2` forwarding to `pb.assemble_genome`.

## 0.1.2

- Defaulted `pb.de(basis="auto")` to Isocline's condition-orthogonal `"within_donor_pca"`, exposed `de_basis` / `--de-basis`, forwarded `donor` as `split_key` into `pb.grn`, added `inference_status` (`completed`/`unavailable`/`disabled`) with `.h5ad` sentinel round-trip across `anndata 0.10-0.14`, and warned when `batch_key` is omitted from DA/DE formulas.

## 0.1.1

- Added `schema.write_h5ad` nullable-string handling, `pb.run_atac` 0-rank null abstention, `pb.map(..., out_sam=...)` validation, `pb.run_genomics` argument validation, compiler-aware `panbiota doctor`, semantic `DataFrame` prior alignment in `pb.grn`, and Rheon uncertainty checks.

## 0.1.0

- Initial release unifying all 16 OpenEvidence zero-tuning computational biology packages (plus optional Orrery) behind a lazy-imported canonical AnnData and sequence workflow layer.
