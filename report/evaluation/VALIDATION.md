# Reproducibility validation — 3 December 2026

The active report is `report/evaluation`. A clean candidate checkout and two
new Python environments were created for this audit. Scoring/model code and the
32 frozen numerical artifacts match the published base revision `9c1a96d`.
Commands and outcomes are recorded in [checks/commands.json](checks/commands.json)
and [checks/reproducibility.json](checks/reproducibility.json).

| Stage actually run | Result |
| --- | --- |
| Clean checkout before reconstruction | No data, raw archive, checkpoints or runs; report environment has no PyTorch |
| Saved-result reconstruction | PASS: all policies/scopes, five seeds, histograms and 32 evidence hashes verified |
| Generated artifact consistency | PASS: 10 numerical/LaTeX files and four PDF/PNG figures match in the same environment |
| Count aggregation on copied evidence | PASS for both models and joint table; originals untouched |
| Fresh data and public ZIP downloads | PASS: original splits/IDs and both archive/model hashes, all 33/40 internal checksums |
| Independent original-bundle validation | PASS: all 74 internal hashes, 28 source files, all targets and retained counts against the restored benchmark |
| Unit tests and frozen CPU pipeline | PASS: 24 tests, adapter checks and 16 validation queries per model; no test scoring |
| RotatE smoke/resume | PASS: four updates; model, optimizer, sampler, RNG and best metrics equal the uninterrupted run |
| ConvKB smoke/resume | PASS: eight updates; model, optimizer, sampler, RNG and best metrics equal the uninterrupted run |
| Selected-checkpoint verify/export | PASS for both models; smoke-labelled ZIP, sidecar and internal checksums verified |
| Preview compilation and inspection | PASS: two-column PDF has two pages; single-column PDF has three including references; no unresolved references, overfull boxes or margin violations |
| Clean checkout after execution | PASS: generated outputs are ignored; frozen evidence remains byte-identical |

## Exact environments

Tested platform: Windows 11 / Python 3.13.15. Report environment: NumPy 2.3.3,
matplotlib 3.10.7, optional PyMuPDF 1.26.6, no torch. Evaluation environment:
torch 2.11.0+cpu, NumPy 2.3.3, matplotlib 3.10.7 and psutil 7.2.2; CUDA is false.
The environments were installed fresh, with cached wheels where available.
Both `pip check` invocations passed.

Full package locks, including transitive dependencies:
[report](checks/report-requirements-actual.txt) and
[CPU evaluation](checks/evaluation-requirements-actual.txt).
Runtime records: [report](checks/report-environment.json) and
[evaluation](checks/evaluation-environment.json). A CPU lock does not enable CUDA.
Tectonic 0.17.0 rebuilt both previews; compiler/style provenance is in
[style_and_compiler_provenance.json](style_and_compiler_provenance.json).
The final team PDF retains its scientific results and six-page layout; current
editorial provenance is recorded in [FINAL_REPORT.md](../FINAL_REPORT.md).

## Limits and history

These checks establish the available CPU reproduction paths, not a new complete
GPU experiment or a repeated 30,000-update budget training run. Full CUDA test
scoring and full training were not rerun: no local CUDA is available. The final
scientific test numbers remain those of the preserved T4 run. CPU and CUDA can
differ in exact float32 ties; smoke validation must not replace that full result.
Rendering bytes depend on fonts/platform; numerical checks remain authoritative.

Current commands are in [REPRODUCE.md](REPRODUCE.md) and
[the project audit guide](../../docs/REPRODUCIBILITY.md).
Historical raw machine logs/check snapshots are preserved unchanged in
[the pre-migration revision](https://github.com/krutyaskii/Tie-Breaking-Audit/commit/9c1a96d6626284898acdc42792e8cb2cf8a18741).
They are historical evidence rather than portable paths in this checkout.
