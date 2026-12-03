# Reproduce the evaluation contribution

Reconstructing saved metrics does not repeat neural model scoring. The completed
full GPU run is preserved in `reports/final_audit`. See the current
[reproducibility audit](../../docs/REPRODUCIBILITY.md) for what was repeated on CPU
and which GPU stages remain unexecuted.
All commands below are run from the repository root unless noted otherwise.

## A. Reconstruct results, tables and figures without weights or GPU

Requirements: Python 3.13 and the two pinned packages below. No PyTorch,
checkpoint archive, Google Drive access or dataset download is needed.

```sh
git clone https://github.com/krutyaskii/Tie-Breaking-Audit.git
cd Tie-Breaking-Audit
python -m venv .venv-report
```

Activate it (`.venv-report\Scripts\Activate.ps1` on Windows, or
`source .venv-report/bin/activate` on Linux/macOS), then:

```sh
python -m pip install -r report/evaluation/requirements-report.txt
python report/evaluation/generate.py --out runs/evaluation_materials
```

This independently sums reciprocal ranks, checks all scopes/policies, draws
the five specified seeds, verifies sample standard deviations, histograms,
state/config hashes, canonical IDs and the saved JSON/CSV/Markdown tables.
Only after verification does it generate CSV/LaTeX tables, PDF/PNG figures,
`numbers.tex`, an input-hash manifest and `source_validation.json` in the
specified output directory. The frozen evidence is never overwritten.

To regenerate the committed materials in place, omit `--out`. The main text
loads `numbers.tex`; measured values are not typed manually into the prose.
PDF figure timestamps are disabled. Pixel rendering can still depend on the
platform/font stack; numerical checks, not image hashes, establish agreement.

For the existing evaluator's aggregation command, first copy the evidence:

```sh
python -c "import shutil; shutil.copytree('reports/final_audit', 'runs/recomputed')"
python audit.py aggregate runs/recomputed/rotate
python audit.py aggregate runs/recomputed/convkb
python audit.py table runs/recomputed/rotate runs/recomputed/convkb --out runs/recomputed
```

`audit.py aggregate` rewrites derived metrics/figures in its argument directory.
Copying first preserves the imported artifacts and their byte-level manifest.

## Benchmark-aware verification

To additionally verify targets and retained counts against the actual
train/valid/test union, reconstruct the dataset and validate the separately
provided original result ZIP:

```sh
python prepare_data.py
python tools/validate_evaluation_bundle.py /path/evaluation_validation_bundle.zip --out runs/independent_check
```

Original result ZIP SHA-256:
`88273c8dc37b838b9589cb3b6e43245535850d8125e47e121890477a8a481201`.
The validator reads the source snapshot as data and does not execute it.
The ZIP is distributed separately; the committed compact evidence suffices
for operation A even when that ZIP is unavailable.

## B. Repeat model scoring from frozen checkpoints

Install `requirements-evaluation.txt` in a separate environment with a working
CUDA-enabled PyTorch for a full GPU run. The checked CPU environment used
`torch==2.11.0+cpu`; CUDA was unavailable there. Exact versions for the fresh environments are recorded in
[the current validation record](VALIDATION.md). The original full run's actual CUDA build is
recorded in `reports/final_audit/*/metadata.json`.

Two exact archives are hosted on [Hugging Face](https://huggingface.co/MariKarrp/tie-breaking-audit-checkpoints);
see [download and checksum instructions](../../docs/ARTIFACTS.md), verified on
2 December 2026. They remain distributed separately from Git:

| Model / package | Archive SHA-256 |
| --- | --- |
| RotatE `rotate_colab_budget_handoff_20261102_130712.zip` | `2c66eecac4fe499f8c3d695cb107d1c6025cda6758c875ea0461ba59421a0d1b` |
| Corrected ConvKB `convkb_colab_budget_handoff_20261111_025759.zip` | `9008666f453d8306531b6cbf884cbd79b22d380198ba5124a205e47745065a5b` |

A filename suffix such as `(1)` does not change archive identity; the hash
must match. The 8 November ConvKB archive is a legacy architecture and must
not replace the corrected 11 November package. The hosted corrected ZIP has
a ` (1)` suffix; renaming it to the canonical name leaves the verified bytes
unchanged. A Git clone alone does not suffice for operation B.

Validation-only smoke test (tested on CPU, 8 triples / 16 queries per model):

```sh
python audit_pipeline.py --rotate-archive "checkpoints/rotate_colab_budget_handoff_20261102_130712.zip" --convkb-archive "checkpoints/convkb_colab_budget_handoff_20261111_025759.zip" --out runs/checkpoint_smoke --device cpu --smoke-only
```

Full scoring command (requires CUDA; not repeated by the CPU checks):

```sh
python audit_pipeline.py --rotate-archive "checkpoints/rotate_colab_budget_handoff_20261102_130712.zip" --convkb-archive "checkpoints/convkb_colab_budget_handoff_20261111_025759.zip" --out runs/final_repeat --device cuda
```

Resume by repeating the exact command with `--resume`. Model/data/source,
device/environment and batch/chunk settings must match. Each policy and seed
uses the same saved counts. Fixed settings are RotatE query batch 8/chunk
2048 and ConvKB batch 2/chunk 512; do not tune them using test results.
The self-contained `notebooks/Evaluation_Colab.ipynb` provides the GPU path.
Exact float32 ties are not guaranteed identical across devices or shapes.
No training command is needed or used for this contribution.

## Build the LaTeX previews

The official NeurIPS 2025 style file and its provenance are included. The
standard template is single-column. `preview.tex` is an explicitly adapted
two-column integration preview, as requested; it is not a conference-compliant
NeurIPS submission layout. `preview_neurips.tex` provides a single-column
alternative with the official style's typography and margins. The requested
two-column preview is two pages including references. The single-column
reference has two pages of contribution text and a references-only third page;
it is not a claim about the final combined document's page allocation.
The final team document is a separate [six-page PDF](../final_report.pdf);
these files remain contribution integration previews.

From `report/evaluation`, using Tectonic 0.17.0 (tested):

```sh
tectonic --keep-logs --keep-intermediates preview.tex
tectonic --keep-logs --keep-intermediates preview_neurips.tex
```

The compiler downloads TeX packages/fonts on first use; its source URL,
official asset digest and style hashes are recorded in
`style_and_compiler_provenance.json`. It is not bundled as an executable in Git.
Rendering/inspection additionally used the optional pinned
`requirements-preview.txt`; these packages are not required for numerical
reconstruction. See `VALIDATION.md` for actual commands, exit codes and limits.
