# Repository Cleanup Report

Date: 2026-05-27

## Summary

Prepared this repository for GitHub publication as `SpecMoE-Mamba`.

## Main Changes

- Added GitHub-facing project files: `README.md`, `.gitignore`, `LICENSE`, `requirements.txt`, and `environment.yml`.
- Replaced private absolute paths with placeholders such as `/path/to/dataset`.
- Removed generated Python cache directories and large-artifact upload risks.
- Renamed project-specific source files:
  - `models/wpy_ablation.py` -> `models/specmoe_mamba.py`
  - `models/vmamba_ablation.py` -> `models/specmoe_mamba_layers.py`
  - `models/blocks.py` -> `models/restoration_blocks.py`
  - `models/attention.py` -> `models/feature_attention.py`
  - `utils/metrics.py` -> `utils/image_quality_metrics.py`
  - `utils/new_metrics.py` -> `utils/benchmark_metrics.py`
- Renamed public model symbols:
  - `LIED_VMamba_MultiOut` -> `SpecMoEMambaRestorationNet`
  - `VSSBlock` -> `SpecMoEMambaBlock`
- Removed Python line comments, inline comments, and docstrings from source files.
- Updated imports and scripts to use the new project-specific names.

## Files Moved

- `README_wpy.md` -> `docs/README_wpy_legacy.md`

## Verification

- Ran `python -m py_compile` on the main scripts, model files, metric files, and dataset files.
- Checked that no files larger than 5 MB are present.
- Checked for private paths and credential-like strings in non-cache source/documentation files.

## Manual Follow-Up

- Replace the placeholder `LICENSE` with the approved project license.
- Replace placeholder package metadata in `setup.py`.
- Confirm dependency versions for the target CUDA/PyTorch environment.
- Confirm that the final ablation settings exactly match the paper experiments before reporting numbers.
