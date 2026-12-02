# ConvKB training and export

Training is optional for [frozen-checkpoint evaluation](AUDIT_STATUS.md).
See [README environment setup](../README.md#setup-and-environments) for CPU
versus CUDA installation; the shared `requirements-rotate.txt` supports both models.

## Colab workflow

Upload [ConvKB_Colab.ipynb](../notebooks/ConvKB_Colab.ipynb) to
[Colab](https://colab.research.google.com/), select **T4 GPU**, and run cells in
order. The notebook restores embedded source, keeps Colab's CUDA PyTorch,
prepares/checks data, runs tests and smoke training, then trains/resumes and
exports the selected preset. The default is `colab_budget`.

Drive mounting requires user sign-in. Keep the same persistent run directory
for resume. Without Drive, download outputs before the VM disappears. Changing
source, configuration or environment can prevent deterministic resume. No
notebook command pushes to GitHub.

## Local setup and CPU smoke

From the repository root, in an environment with suitable PyTorch:

```sh
python -m pip install -r requirements-rotate.txt
python prepare_data.py
python -m convkb.train --config configs/convkb_smoke.json --output runs/convkb_smoke --device cpu
python -m convkb.verify --checkpoint runs/convkb_smoke/best.pt --device cpu --out runs/convkb_smoke/adapter_checks.json
```

These install bootstrap dependencies, create verified `data/FB15k-237/`, train
8 updates with 8 validation triples, and verify the selected smoke checkpoint.
The run contains checkpoints, logs, summary and environment records. Verification
writes JSON and `convkb_validation_score_examples.npz` beside it. Smoke scores
are integration checks, never scientific results. The bootstrap requirements
are not a CUDA installer.

For a controlled resume test, use a new directory:

```sh
python -m convkb.train --config configs/convkb_smoke.json --output runs/convkb_resume_smoke --device cpu --stop-after 4
python -m convkb.train --config configs/convkb_smoke.json --output runs/convkb_resume_smoke --device cpu --resume
```

The first saves partial state; the second continues to 8 updates. `--stop-after`
is an absolute update cap, not extra updates.

## Budget training and resume

| Setting | `convkb_colab_budget.json` | `convkb_paper.json` |
| --- | ---: | ---: |
| Training seed | 42 | 42 |
| Embedding dimension | 100 | 100 |
| Filters | 128 | 128 |
| Batch size | 256 | 256 |
| Negatives per positive | 10 | 10 |
| Adam learning rate | 0.01 | 0.01 |
| L2 coefficient (readout only) | 0.0001 | 0.0001 |
| Planned updates | 30,000 | 150,000 |
| Validation interval | 3,000 | 10,000 |
| Validation triples | All 17,535 | All 17,535 |

```sh
python -m convkb.train --config configs/convkb_colab_budget.json --output runs/convkb_colab_budget --device cuda
python -m convkb.train --config configs/convkb_colab_budget.json --output runs/convkb_colab_budget --device cuda --resume
```

The first starts a fresh run; use the second after interruption. The directory
contains `best.pt` (selected weights), `latest.pt` (model, optimizer, sampler,
RNG), `config.json`, `environment.json`, `requirements-lock.txt`,
`source_provenance.json`, `training.jsonl`, `validation.jsonl`,
`validation_indices.json` and `summary.json`. Exact installed versions/device
are recorded; bootstrap ranges do not recreate historical training automatically.

Resume guards source, configuration, data and environment. A nonempty run
cannot be reused as fresh training. Use a separate directory for the `paper`
preset or other changed settings. Runtime depends on GPU and validation;
no fixed completion time is promised.

Strictly improved analytic expected random filtered validation MRR selects
`best.pt`, including a step-zero baseline. It need not be the last update.
The supplied corrected run completed 30,000 updates and selected 6,000; its
validation MRR is not a test result. Training computes no final test metrics.

## Verification and export

```sh
python -m convkb.verify --checkpoint runs/convkb_colab_budget/best.pt --device cuda --out runs/convkb_colab_budget/adapter_checks.json
python -m convkb.export --run runs/convkb_colab_budget --output artifacts/convkb_handoff --device cuda
```

Verification creates JSON checks and `convkb_validation_score_examples.npz`
beside it. It checks mappings, finite float32 scores and exact repeatability in
both modes. Independent hand-set coordinate/formula tests are in
`tests/test_convkb.py`; verification is not an upstream TensorFlow comparison.

Export creates `artifacts/convkb_handoff/`, `artifacts/convkb_handoff.zip` and
`artifacts/convkb_handoff.zip.sha256`. It includes selected `model.pt`, mappings,
configuration/environment, logs, source, checks, validation examples and internal
checksums. It excludes dataset splits, resumable optimizer state and test scores.
Share the ZIP and sidecar. Existing export directories/ZIPs are rejected.

To test export plumbing on a completed smoke run explicitly:

```sh
python -m convkb.export --run runs/convkb_smoke --output artifacts/convkb_smoke_handoff --device cpu --allow-smoke
```

This creates the same three smoke-labelled outputs. `--allow-partial` permits
unfinished training with `training_complete: false`, labelled preliminary.
Real exports reject smoke/untrained selected weights by default. New training
exports cannot replace the hash-pinned inputs to `audit_pipeline.py`.

## Architecture and limitations

The corrected `convkb_hrt_v1` uses `[B,1,3,D]` input, `(3,1)` convolution, ReLU
and an `F*D` readout. Each filter mixes h/r/t at one coordinate. The old
8 November `(1,3)` architecture processed them separately; it remains only for
explicit legacy diagnostics.

The objective is `softplus(-positive)+softplus(negative)` plus L2 on
`score_weight` only. Positives come from training and corrupted entity IDs are
sampled uniformly without rejecting known true triples. Selection uses validation;
ranking filters other known true answers from train + valid + test.
This budget PyTorch recipe is not established as identical to the original
TensorFlow training. The `paper` preset name alone does not establish numerical
reproduction of Table 2. See [historical evidence and limitations](CONVKB_HANDOFF.md)
and [evaluation protocol](EVALUATION.md).
