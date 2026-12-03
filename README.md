# Tie-Breaking Audit

Course project E2: evaluate RotatE and corrected ConvKB on FB15k-237 and measure
how optimistic, pessimistic and uniform random tie-breaking change ranking
metrics at fixed weights, following [Sun et al., ACL 2020](https://aclanthology.org/2020.acl-main.489/).

**Reconstructing saved results needs neither weights nor GPU. Evaluating frozen
checkpoints needs the two hosted archives, but no retraining. Training
new models is optional.**

| Scenario | What to run | Requirements |
| --- | --- | --- |
| A. Reconstruct saved results | [Reconstruction workflow](#reconstruct-saved-results) | No weights, PyTorch, dataset download or GPU |
| B. Repeat frozen-checkpoint scoring | [Shared evaluation workflow](#evaluate-both-frozen-checkpoints) | Both hosted handoff ZIPs, prepared data and CPU/CUDA evaluation environment |
| C. Train new models (optional) | [RotatE training](#train-rotate-optional) or [ConvKB training](#train-convkb-optional) | Training dependencies and data; CUDA for budget runs |

## Result and scope

The completed T4 audit scored **40,932 test queries per model** (head and tail
prediction for all 20,466 test triples):

| Model | Test MRR, expected random | Optimistic minus expected MRR | Queries with target ties |
| --- | ---: | ---: | ---: |
| RotatE | 0.282140868651 | 3.04409e-8 | 26 / 40,932 |
| Corrected ConvKB | 0.151383763405 | 6.30169e-11 | 3 / 40,932 |

Tie-breaking has negligible impact on these budget checkpoints. The large
ConvKB effect reported in the paper is not reproduced by this experiment.
See [evaluation report](reports/EVALUATION_REPORT.md),
[complete tables](reports/final_audit/main_table.md),
[independent validation](reports/final_audit/validation_report.json) and
[saved evidence](reports/final_audit/).

The [six-page team report](report/final_report.pdf) contains the final write-up;
its [provenance and artifact links](report/FINAL_REPORT.md) identify the supplied PDF.

## Navigation

- [Minimal quick start](#quick-start-saved-results)
- [Prepare shared data](#prepare-shared-data)
- [Train RotatE (optional)](#train-rotate-optional)
- [Train ConvKB (optional)](#train-convkb-optional)
- [Get the frozen checkpoints](#obtain-both-packages)
- [Evaluate both frozen checkpoints](#evaluate-both-frozen-checkpoints)
- [Reconstruct saved results](#reconstruct-saved-results)
- [Repository layout](#repository-layout)
- [Detailed instructions and limitations](#detailed-instructions-and-limitations)

## Quick start: saved results

The shortest path validates and regenerates saved results without PyTorch,
weights, data downloads or GPU. Start in a terminal:

```sh
git clone https://github.com/krutyaskii/Tie-Breaking-Audit.git
cd Tie-Breaking-Audit
python -m venv .venv
```

This creates a checkout and isolated environment. Activate it with
`.venv\Scripts\Activate.ps1` (PowerShell) or `source .venv/bin/activate`
(Linux/macOS). Use `python3` if that is your interpreter command. Use separate
environments for reconstruction and model work.

```sh
python -m pip install -r report/evaluation/requirements-report.txt
python report/evaluation/generate.py --out runs/saved_results
```

These install NumPy/matplotlib and create checked tables/figures under
`runs/saved_results`; frozen evidence is preserved. See
[reconstruction details](#reconstruct-saved-results) for outputs and scope.

## Setup and environments

| Operation | Dependencies / hardware | External inputs |
| --- | --- | --- |
| Reconstruct saved results | `report/evaluation/requirements-report.txt`; CPU, no PyTorch | None beyond checkout |
| Evaluate frozen models | `requirements-evaluation.txt`; CUDA recommended for full test, CPU for smoke | Both exact ZIPs below and prepared data |
| Train either model | `requirements-rotate.txt` (shared by both); CUDA for budget runs, CPU for smoke | Prepared data; no pretrained weights |

The checked local CPU evaluation environment is Windows, Python **3.13.15**,
PyTorch **2.11.0+cpu**, NumPy **2.3.3**, matplotlib **3.10.7**, psutil **7.2.2**.
To install this CPU build explicitly:

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.11.0+cpu" -r requirements-evaluation.txt
```

This installs CPU evaluation dependencies; **it does not enable CUDA**. For GPU
evaluation, first install CUDA-enabled PyTorch 2.11.0 compatible with your driver
using the [official PyTorch instructions](https://pytorch.org/get-started/locally/),
then install `requirements-evaluation.txt`. Check the actual build before running:

```sh
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()"
```

This prints the build and fails if CUDA is unavailable. The completed full audit
used a **Tesla T4**, Python **3.13.16**, PyTorch **2.11.0+cu130**, CUDA **13.0** and
the same NumPy/matplotlib/psutil pins. These are recorded environments, not a
guarantee for every Python/driver combination. Training uses broader bootstrap
requirements and saves its own exact direct-dependency lock; historical training
versions differ from evaluation. Colab training retains its installed CUDA torch.

## Reconstruct saved results

No dataset download, checkpoint, PyTorch or GPU is needed:

```sh
python -m pip install -r report/evaluation/requirements-report.txt
python report/evaluation/generate.py --out runs/saved_results
```

These install NumPy/matplotlib, then independently check committed per-query
evidence and create CSV/LaTeX tables, PDF/PNG figures, `numbers.tex`, input hashes
and `source_validation.json` in `runs/saved_results`. They do not rescore models
or overwrite frozen evidence. For `audit.py aggregate`, work on a **copy**:
see [reconstruction instructions](report/evaluation/REPRODUCE.md).


## Prepare shared data

```sh
python prepare_data.py
```

This standard-library-only command downloads a pinned upstream archive to
`raw/FB15k-237.zip`, verifies SHA-256, preserves original splits and IDs, and
creates `data/FB15k-237/` with shared dictionaries. It checks outputs against
[the committed manifest](reports/data_manifest.json). Repeated runs reuse the
verified local archive; the first download needs internet.

| Item | Count |
| --- | ---: |
| Entities | 14,541 |
| Relations | 237 |
| Training triples | 272,115 |
| Validation triples | 17,535 |
| Test triples | 20,466 |

There are no within-split duplicate rows or exact triple overlaps between splits.
Validation has 8 entities absent from training; test has 29. These rows remain.
See [data preparation, manual download and troubleshooting](docs/DATA.md).

## Evaluate both frozen checkpoints

### Obtain both packages

Both handoff ZIPs are hosted on [Hugging Face](https://huggingface.co/MariKarrp/tie-breaking-audit-checkpoints).
The exact URL comes from **Appendix C, page 6** of the
[team report](report/final_report.pdf); see [provenance](report/FINAL_REPORT.md).
Both downloads and their internal checksums were verified on **2 December 2026**
at hosting revision `9941fd9739e2b9979914db502a36e9098700e762`. These are downloadable
checkpoint packages, not an inference API. A checkout alone does not include them.

Download [RotatE ZIP](https://huggingface.co/MariKarrp/tie-breaking-audit-checkpoints/resolve/9941fd9739e2b9979914db502a36e9098700e762/rotate_colab_budget_handoff_20261102_130712.zip) and
[corrected ConvKB ZIP](https://huggingface.co/MariKarrp/tie-breaking-audit-checkpoints/resolve/9941fd9739e2b9979914db502a36e9098700e762/convkb_colab_budget_handoff_20261111_025759%20%281%29.zip). Create the ignored local directory:

```sh
python -c "from pathlib import Path; Path('checkpoints').mkdir(exist_ok=True)"
```

Save the files there using the canonical names in the table below. The hosted
ConvKB filename is `convkb_colab_budget_handoff_20261111_025759 (1).zip`;
rename it locally to remove ` (1)`, or pass its quoted original path to the CLI.
Renaming does not change archive bytes or hashes. The host currently provides
the two ZIPs without sidecars; sidecars are not required by the evaluator.

| Required ZIP | SHA-256 |
| --- | --- |
| `rotate_colab_budget_handoff_20261102_130712.zip` | `2c66eecac4fe499f8c3d695cb107d1c6025cda6758c875ea0461ba59421a0d1b` |
| `convkb_colab_budget_handoff_20261111_025759.zip` | `9008666f453d8306531b6cbf884cbd79b22d380198ba5124a205e47745065a5b` |

These match [RotatE run evidence](reports/rotate_colab_budget_run.json),
[its committed sidecar](reports/rotate_colab_budget_handoff_20261102_130712.zip.sha256),
[corrected ConvKB evidence](docs/CONVKB_HANDOFF.md) and pipeline constants.
Print the SHA-256 of every downloaded ZIP, then compare both values with the table:

```sh
python -c "import hashlib; from pathlib import Path; [print(hashlib.sha256(p.read_bytes()).hexdigest(), p.name) for p in sorted(Path('checkpoints').glob('*.zip'))]"
```

This only reads local files; the evaluator additionally rejects any ZIP, internal
file or model-hash mismatch before loading. See [download and automatic checksum
verification](docs/ARTIFACTS.md) for a complete standard-library script.
**The 8 November ConvKB archive is a legacy architecture and cannot substitute.**

Both packages completed 30,000 updates with training seed 42. Validation selected
RotatE step 30,000 and corrected ConvKB step 6,000. Training archives record zero
test queries; the completed shared test audit is separate. The pipeline checks
ZIP, internal and model hashes itself; sidecars are transfer checks, not CLI
inputs. Newly trained exports cannot replace these hash-pinned frozen inputs.

### Shared evaluation commands

Install evaluation dependencies as above and prepare data. Replace the quoted
paths if your files are elsewhere. With the canonical names in `checkpoints/`,
full test scoring requires a working CUDA environment
for this GPU command (T4 was used for the preserved run):

```sh
python audit_pipeline.py --rotate-archive "checkpoints/rotate_colab_budget_handoff_20261102_130712.zip" --convkb-archive "checkpoints/convkb_colab_budget_handoff_20261111_025759.zip" --out runs/final_audit --device cuda --threads 4
```

This verifies packages and validation selection, runs tests, compares validation
examples, checks repeatability, pilots both models, then scores all test queries.
It creates checks, logs, counts, metrics, tables and figures in `runs/final_audit/`,
and `runs/evaluation_validation_bundle.zip` with its `.zip.sha256` sidecar.
**Retraining is not required.** Full CPU scoring is supported but can take hours;
GPU duration depends on hardware and storage.

For a short **validation-only CPU integration check**:

```sh
python audit_pipeline.py --rotate-archive "checkpoints/rotate_colab_budget_handoff_20261102_130712.zip" --convkb-archive "checkpoints/convkb_colab_budget_handoff_20261111_025759.zip" --out runs/audit_smoke --device cpu --threads 4 --smoke-only
```

This creates tests/logs, validation checks and `rotate_pilot`/`convkb_pilot`
results (8 validation triples / 16 queries per model), plus a preliminary bundle.
It does not score test data and is not a scientific result. Both commands write
bundles beside their output directory; retain a copy before another run if needed.
Use fresh output directories, or repeat the exact command with `--resume`.
Resume requires matching data/source/environment/device/batch/chunk settings.

The self-contained [evaluation Colab notebook](notebooks/Evaluation_Colab.ipynb)
provides the T4 workflow with both uploaded ZIPs and optional Drive. See
[full run/resume instructions](docs/AUDIT_STATUS.md) and
[protocol](docs/EVALUATION.md). Ties use exact unrounded float32 equality;
cross-device validation tolerances do not redefine ties. CPU reruns need not
reproduce GPU tie counts exactly.

## Train RotatE (optional)

Upload [RotatE_Colab.ipynb](notebooks/RotatE_Colab.ipynb) to
[Google Colab](https://colab.research.google.com/), choose **T4 GPU**, and run
cells in order. It embeds source, prepares data, tests, trains/resumes, verifies
and exports. Enable Drive for persistent checkpoints; otherwise download outputs
before the VM disappears. No GitHub push is needed.

For local training, first install working CUDA PyTorch for GPU runs (or the CPU
environment above for smoke). Then:

```sh
python -m pip install -r requirements-rotate.txt
python prepare_data.py
python -m rotate.train --config configs/rotate_smoke.json --output runs/rotate_smoke --device cpu
```

These install dependencies, prepare verified data and create a **4-update CPU
plumbing test** in `runs/rotate_smoke/`. Its 8-triple validation is not a scientific
result. Train the real budget configuration separately:

```sh
python -m rotate.train --config configs/rotate_colab_budget.json --output runs/rotate_colab_budget --device cuda
```

This plans 30,000 updates with seed 42 and full-validation selection. The run
contains selected `best.pt`, resumable `latest.pt`, config/environment/source
records, exact direct-dependency versions, JSONL histories and `summary.json`.
Continue from the latest saved update with matching config/source/environment:

```sh
python -m rotate.train --config configs/rotate_colab_budget.json --output runs/rotate_colab_budget --device cuda --resume
```

This updates the same run. Verify and export the validation-selected model:

```sh
python -m rotate.verify --checkpoint runs/rotate_colab_budget/best.pt --device cuda --report runs/rotate_colab_budget/adapter_checks.json
python -m rotate.export --run runs/rotate_colab_budget --output artifacts/rotate_handoff --device cuda
```

Verification creates a JSON report with upstream scorer comparison, ID and
repeatability checks. Export creates `artifacts/rotate_handoff/`,
`artifacts/rotate_handoff.zip` and `artifacts/rotate_handoff.zip.sha256`, containing
selected weights, mappings, validation examples and provenance, without splits.
Use a fresh export path. See [training settings and limits](docs/ROTATE.md),
[handoff contract](docs/ROTATE_HANDOFF.md),
[experiment report](reports/ROTATE_REPORT.md) and
[verified run evidence](reports/rotate_colab_budget_run.json).

## Train ConvKB (optional)

Upload [ConvKB_Colab.ipynb](notebooks/ConvKB_Colab.ipynb) to Colab, choose
**T4 GPU**, and run cells in order. It embeds source, prepares the same verified
data, checks the implementation, trains/resumes, and downloads a ZIP with its
checksum. Drive is recommended for resume; VM-local files are temporary.
No pretrained weights are needed.

For local training, install working CUDA PyTorch for GPU runs (or the CPU
smoke environment above). The historically named `requirements-rotate.txt`
supplies dependencies for **both** training modules:

```sh
python -m pip install -r requirements-rotate.txt
python prepare_data.py
python -m convkb.train --config configs/convkb_smoke.json --output runs/convkb_smoke --device cpu
```

These install dependencies, prepare data, and create an **8-update CPU plumbing
test** in `runs/convkb_smoke/`. Its 8-triple validation is not a scientific result.
The corrected model uses `(3,1)` convolution on `[B,1,3,D]` to combine h/r/t
jointly at each coordinate, ReLU, and an `F*D` readout. Start budget training:

```sh
python -m convkb.train --config configs/convkb_colab_budget.json --output runs/convkb_colab_budget --device cuda
```

This plans 30,000 updates, seed 42, dimension 100, 128 filters, batch 256 and
10 negatives per positive. Full-validation analytic expected random filtered MRR
selects `best.pt`. `latest.pt` saves model/optimizer/sampler/RNG state for resume;
config, environment/versions, source hashes, histories and summary are also saved.
Continue from the latest saved update with matching config/source/environment:

```sh
python -m convkb.train --config configs/convkb_colab_budget.json --output runs/convkb_colab_budget --device cuda --resume
```

This updates the same run. Verify the selected checkpoint and export:

```sh
python -m convkb.verify --checkpoint runs/convkb_colab_budget/best.pt --device cuda --out runs/convkb_colab_budget/adapter_checks.json
python -m convkb.export --run runs/convkb_colab_budget --output artifacts/convkb_handoff --device cuda
```

Verification writes `adapter_checks.json` and
`convkb_validation_score_examples.npz` beside it. It checks mappings, finite
scores and repeatability in both prediction modes; independent coordinate/formula
checks are in the test suite. Export creates `artifacts/convkb_handoff/`,
`artifacts/convkb_handoff.zip` and `artifacts/convkb_handoff.zip.sha256`, with
selected weights, dictionaries, config/environment, logs, checks and validation
examples. It excludes dataset splits and resumable optimizer state. Choose a
fresh export path. See [ConvKB training guide](docs/CONVKB.md) and
[corrected handoff evidence and limitations](docs/CONVKB_HANDOFF.md).

## Repository layout

| Path | Purpose |
| --- | --- |
| [prepare_data.py](prepare_data.py), [docs/DATA.md](docs/DATA.md) | Verified data download and ID-preserving preparation |
| [rotate/](rotate/), [convkb/](convkb/) | Training, selected-checkpoint verification, raw-score adapters and export CLIs |
| [configs/](configs/) | Separate smoke, Colab-budget and paper presets for both models |
| [audit_pipeline.py](audit_pipeline.py), [audit.py](audit.py), [audit_bundle.py](audit_bundle.py) | Frozen-package checks, scoring, count aggregation and evidence ZIP |
| [notebooks/](notebooks/), [tools/](tools/) | Self-contained Colab workflows, notebook builders and independent validation |
| [tests/](tests/) | Formula, architecture, mapping, filtering and resume checks |
| [reports/final_audit/](reports/final_audit/) | Frozen B/T counts, environment, tables, figures and validation evidence |
| [reports/](reports/) | Data manifest and technical experiment reports |
| [report/final_report.pdf](report/final_report.pdf), [report/FINAL_REPORT.md](report/FINAL_REPORT.md) | Team submission PDF and its provenance |
| [report/evaluation/](report/evaluation/) | Evaluation contribution source, previews and saved-result generator |
| [docs/](docs/) | Setup, model training, handoff, evaluation, artifacts and documentation checks |
| [vendor/kg_reeval/](vendor/kg_reeval/) | Pinned upstream RotatE code, provenance and license |
| `checkpoints/`, `raw/`, `data/`, `runs/`, `artifacts/` | Ignored local downloads and generated outputs |

## Detailed instructions and limitations

- [Data guide](docs/DATA.md): provenance, checksums, IDs and manual setup.
- [Checkpoint downloads](docs/ARTIFACTS.md): exact hosted files, automatic SHA-256
  verification and selected-model hashes.
- [Reproducibility audit](docs/REPRODUCIBILITY.md): fresh environments, end-to-end
  CPU checks, training resume, artifact integrity and PDF builds.
- [Documentation checks](docs/DOCUMENTATION_CHECKS.md): external-link status,
  notebook source comparison and checks actually performed on 2 December 2026.
- [RotatE guide](docs/ROTATE.md) and [ConvKB guide](docs/CONVKB.md): presets,
  selection, resume and exports. Budget runs differ from the paper; smoke scores
  and new exports do not establish reproduction of Table 2.
- [Evaluation protocol](docs/EVALUATION.md) and [audit operations](docs/AUDIT_STATUS.md):
  filtering, ties, five evaluation seeds and independent validation. Evaluation
  seeds describe randomness at fixed weights, not independent training runs.
- [Evaluation contribution](report/evaluation/HANDOFF.md): insertable English LaTeX,
  [two-column preview](report/evaluation/preview.pdf),
  [single-column preview](report/evaluation/preview_neurips.pdf), tables and figures.
  See [reproduction](report/evaluation/REPRODUCE.md) and
  [historical validation record](report/evaluation/VALIDATION.md). These previews are
  individual contribution layouts; the [final team report](report/final_report.pdf)
  is a separate six-page PDF. A final presentation is not included in this checkout.

The 2 December documentation checks repeat saved-result reconstruction and the
shared validation-only CPU pipeline with the downloaded hosted ZIPs. Earlier
CPU checks on 26 November also covered training smoke/resume/verify/export for
both models. Full budget retraining and a new full CUDA audit were not run:
local CUDA is unavailable and long workloads are outside this update. Full-test
numbers come from preserved, independently validated T4 evidence, not smoke checks.

Datasets, ZIPs, checkpoints and runs stay out of Git. Versioned per-query B/T
evidence contains no weights, split text or raw score matrices. Train on
`train.txt`, select on `valid.txt`, evaluate on `test.txt`. Preserve IDs and use
one recorded scoring device per audit.

## Sources and licenses

Vendored RotatE code comes from the pinned kg-reeval revision recorded in
[SOURCE.json](vendor/kg_reeval/SOURCE.json), with its
[Apache-2.0 license](vendor/kg_reeval/LICENSE) retained. ConvKB is a PyTorch
adaptation attributed in [its scorer](convkb/model.py) to
[the public ConvKB implementation](https://github.com/daiquocnguyen/ConvKB);
this does not establish identical TensorFlow training. The repository has no
top-level project-wide license; the vendored license does not grant a blanket
license to every project artifact. Team authorship and AI use are stated in the
[final report](report/final_report.pdf). Evaluation source paths and LaTeX identifiers use neutral names.

## References

- Sun et al. (2020), [A Re-evaluation of Knowledge Graph Completion Methods](https://aclanthology.org/2020.acl-main.489/).
- [Pinned upstream code and data](https://github.com/svjan5/kg-reeval/tree/999b75e8a3ffa81973ea33bb22de17511b136bd1).
- [Upstream RotatE data loader](https://github.com/svjan5/kg-reeval/blob/999b75e8a3ffa81973ea33bb22de17511b136bd1/RotatE/codes/run.py).
