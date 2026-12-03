# Reproducibility audit

The active evaluation report lives in `report/evaluation`. Commands, generated
LaTeX identifiers and output-directory defaults use neutral names. The supplied
team PDF and the frozen model/data/result identities remain unchanged.

## Independent scenarios

| Scenario | Entry point | What it establishes |
| --- | --- | --- |
| Saved-result reconstruction | `python report/evaluation/generate.py --out runs/evaluation_materials` | Independent metrics, five seeds, tables and figures from saved B/T counts; no data, weights, PyTorch or GPU needed |
| Frozen-checkpoint scoring | `python audit_pipeline.py ... --device cpu --smoke-only` | Archive integrity, adapter compatibility, tests and validation-only integration |
| Full frozen test scoring | [CUDA command](../README.md#shared-evaluation-commands) / [Colab notebook](../notebooks/Evaluation_Colab.ipynb) | New scores for all 40,932 test queries per model; requires a suitable runtime |
| New training | [RotatE guide](ROTATE.md) / [ConvKB guide](CONVKB.md) | Separate experiment; not needed to evaluate the supplied frozen weights |

## Reconstruct in a clean environment

From the repository root:

```sh
python -m venv .venv-report
```

Activate it (`.venv-report\Scripts\Activate.ps1` in PowerShell, or
`source .venv-report/bin/activate` on Linux/macOS), then:

```sh
python -m pip install -r report/evaluation/requirements-report.txt
python report/evaluation/generate.py --out runs/evaluation_materials
python report/evaluation/check_artifacts.py --generated runs/evaluation_materials
```

These create and verify regenerated tables/figures under `runs/`, checking all
32 frozen artifact hashes and every reported metric without overwriting evidence.
The report generator also writes its own derived input manifest; this records the
current generator and neutral paths, rather than changing frozen reference hashes.

For the evaluator's aggregation workflow, always copy the immutable evidence:

```sh
python -c "import shutil; shutil.copytree('reports/final_audit', 'runs/recomputed')"
python audit.py aggregate runs/recomputed/rotate
python audit.py aggregate runs/recomputed/convkb
python audit.py table runs/recomputed/rotate runs/recomputed/convkb --out runs/recomputed
```

## Verify model integration separately

Create a separate environment using [the checked CPU/CUDA setup](../README.md#setup-and-environments).
CPU-only torch cannot run the CUDA commands. Download both exact packages using
[ARTIFACTS.md](ARTIFACTS.md), preserve their bytes and canonical local filenames,
then run:

```sh
python prepare_data.py
python audit_pipeline.py --rotate-archive "checkpoints/rotate_colab_budget_handoff_20261102_130712.zip" --convkb-archive "checkpoints/convkb_colab_budget_handoff_20261111_025759.zip" --out runs/checkpoint_smoke --device cpu --threads 4 --smoke-only
```

This verifies data, both ZIP/internal/model hashes, validation selection and
mappings, runs the test suite, checks both scoring directions and creates
validation pilots (16 queries per model). It does not score test or train models.

Training plumbing and deterministic resume are checked independently using the
small smoke presets. For interrupted runs, resume with the same config, source,
packages and device; do not treat smoke metrics as scientific results. Both
training guides document verification and explicit smoke-labelled exports.

## Build and inspect the previews

Install the optional inspection dependency in the report environment:

```sh
python -m pip install -r report/evaluation/requirements-preview.txt
```

With Tectonic 0.17.0 installed, run from `report/evaluation`:

```sh
tectonic --keep-logs --keep-intermediates preview.tex
tectonic --keep-logs --keep-intermediates preview_neurips.tex
```

These rebuild the two-column contribution preview and single-column alternative.
They are distinct from [the final team report](../report/final_report.pdf).
The style/compiler provenance is retained in
[style_and_compiler_provenance.json](../report/evaluation/style_and_compiler_provenance.json).

## Current execution record and history

The current execution results and explicit limits are maintained in
[the validation record](../report/evaluation/VALIDATION.md).
Original historical machine logs and check snapshots remain unchanged in
[the pre-migration Git revision](https://github.com/krutyaskii/Tie-Breaking-Audit/commit/9c1a96d6626284898acdc42792e8cb2cf8a18741).
They are historical evidence, not runnable paths in the current checkout.
The active tree contains the current portable commands and validation summary.

## Results of the 3 December audit

The entire available CPU workflow passed in a clean checkout and fresh
report/evaluation environments: reconstruction, aggregation, data/package
checks, benchmark-aware independent validation, 24 tests, both frozen
validation pilots, smoke training/resume/verification/export and preview builds.
Model, optimizer, sampler and RNG state after resume match uninterrupted smoke
training. Ten numerical/LaTeX outputs and all four generated figures match in
this environment. All 32 frozen evidence hashes are unchanged. The final team PDF retains its
scientific results, authorship and six-page layout. See [the detailed record](../report/evaluation/VALIDATION.md) and
[portable commands/results](../report/evaluation/checks/commands.json).

For exact tested package sets, use the
[report lock](../report/evaluation/checks/report-requirements-actual.txt) or
[CPU evaluation lock](../report/evaluation/checks/evaluation-requirements-actual.txt)
in a separate virtual environment. These include transitive versions; the
minimal bootstrap files remain suitable for the documented basic workflows.
Full CUDA scoring and budget training were not repeated because local CUDA
is unavailable. A validation pilot or B/T reconstruction is not a full scoring run.
