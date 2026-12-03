# Documentation verification — 2 December 2026

This is the historical 2 December verification record. Runnable paths below use
the current neutral directory. The subsequent migration and fresh-environment
checks are recorded in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). Original machine
logs remain unchanged in the pre-migration Git revision `9c1a96d`.

## Scope and source

The GitHub connector resolved remote `main` to
`755a63f362d0b7651b59c6aea09bcdbac581da5c`, matching the local branch.
Existing uncommitted README/training-guide changes were preserved and extended.
No `AGENTS.md` was found in the repository or its ancestor directories.
This update changes documentation and adds the supplied team PDF; it does not
change models, checkpoints, frozen evidence, evaluation code or protocol.
This record covers local verification before publication. Subsequent commit,
push and GitHub About changes are separate from these numerical checks.

The original report's exact hosting URL was extracted from Appendix C, page 6,
including its PDF URI annotation. See [final report provenance](../report/FINAL_REPORT.md)
and [hosted artifact verification](ARTIFACTS.md). Both public ZIP downloads
passed complete ZIP, model and internal-manifest checks. Corrected ConvKB is
hosted with a ` (1)` suffix; canonical local filenames are documented explicitly.

## Checks executed

- Relative Markdown links, fragments, exact filename case and referenced paths
  in README, all current `docs/` guides, both technical reports and the evaluation
  handoff/reproduction/validation guides were checked locally: 151 links/anchors
  across 16 Markdown files.
- Both models' train/verify/export CLI help and evaluator help were executed;
  documented flags and configuration paths were compared with actual argparse
  definitions (57 documented command lines, eight CLI help invocations). In
  particular, RotatE verification uses `--report`, ConvKB uses `--out`.
- Data preparation reused the cached pinned archive and verified the data manifest.
- `report/evaluation/generate.py --out runs/documentation_saved_results` succeeded in
  the existing isolated report environment without PyTorch. It rechecked all
  32 frozen artifacts and independently reconstructed results and figures.
- The standard-library snippet in `ARTIFACTS.md` was executed using the freshly
  downloaded ZIPs at their canonical paths; both cached-file checksum checks passed.
- `audit_pipeline.py --device cpu --threads 4 --smoke-only` succeeded with both
  hosted packages. Its test invocation passed 24 tests; both adapters and
  validation pilots passed (16 validation queries per model). This scores no test
  queries and is not a new scientific result.
- `pip check` passed in the existing report and evaluation environments. Numerical
  pins and the CPU/CUDA distinction are documented in [README](../README.md#setup-and-environments).
- The final PDF is six pages, copied unchanged, and its SHA-256 matches
  [the provenance record](../report/FINAL_REPORT.md). Frozen evidence hashes
  and model/protocol files remain unchanged. `git diff --check` passes.

The report environment is Windows / Python 3.13.15, NumPy 2.3.3 and matplotlib
3.10.7, without torch. The CPU evaluator additionally uses torch 2.11.0+cpu and
psutil 7.2.2. These existing environments were reused, rather than newly installed
for this update. The historical T4 run used 23 tests; the current suite has 24
because an upstream ConvKB formula test was added subsequently.

## Notebook source comparison

All embedded ZIP members were compared against current repository files after
CRLF/LF normalization. Code cells were parsed as Python. The three builders
were inspected, without running a rebuild:
[RotatE builder](../tools/build_colab_notebook.py),
[ConvKB builder](../tools/build_convkb_notebook.py),
[evaluation builder](../tools/build_evaluation_notebook.py).

| Notebook | Code/config/data evidence | Documentation snapshot |
| --- | --- | --- |
| [RotatE_Colab.ipynb](../notebooks/RotatE_Colab.ipynb) | All embedded non-document files match current code, tests, configs, requirements and manifest | README and four guides predate these documentation edits; new guides are absent |
| [ConvKB_Colab.ipynb](../notebooks/ConvKB_Colab.ipynb) | All embedded non-document files match current code, tests, configs, requirements and manifest | Same documentation-only differences |
| [Evaluation_Colab.ipynb](../notebooks/Evaluation_Colab.ipynb) | All 31 embedded files match current repository files | No embedded README/docs |

There is no substantive model/evaluator-code divergence. Use this checkout's
README/docs for current downloads and status. Training notebooks default to
`colab_budget` and Drive persistence; the evaluation notebook defaults to local
VM storage with optional Drive. Its statement about GPU execution concerns the
local CPU preparation environment, not the subsequently completed historical
T4 experiment. Notebooks were not regenerated for documentation-only changes.

## External links

These checks establish reachability on 2 December 2026, not permanent availability.
HTTP downloads required authorized network access: the restricted attempt returned
`URLError: [WinError 10013]` (socket access forbidden). The web reader also
reported the Hugging Face URL as inaccessible; direct HTTPS retry succeeded.
No link remained unverified due to those sandbox errors.

| Link / group | Verification result |
| --- | --- |
| [GitHub project](https://github.com/krutyaskii/Tie-Breaking-Audit) | Connector fetched repository metadata and remote main; About description was empty at local preparation; publication verifies final metadata separately |
| [Hugging Face host](https://huggingface.co/MariKarrp/tie-breaking-audit-checkpoints) | HTTP 200; API lists both complete ZIPs |
| [RotatE and corrected ConvKB downloads](ARTIFACTS.md#hosting-and-exact-downloads) | Each HTTP 200; complete downloaded bytes match archive/model hashes and 33/40 internal checksums |
| [Sun et al. page](https://aclanthology.org/2020.acl-main.489/) and [PDF](https://aclanthology.org/2020.acl-main.489.pdf) | HTTP 200 for both; PDF reachability sampled |
| [ConvKB paper](https://aclanthology.org/N18-2053/) and [RotatE paper](https://arxiv.org/abs/1902.10197), linked from the final PDF | HTTP 200 for both |
| [Pinned kg-reeval tree](https://github.com/svjan5/kg-reeval/tree/999b75e8a3ffa81973ea33bb22de17511b136bd1) and [RotatE loader](https://github.com/svjan5/kg-reeval/blob/999b75e8a3ffa81973ea33bb22de17511b136bd1/RotatE/codes/run.py) | Both fetched successfully through GitHub connector |
| [Upstream ConvKB](https://github.com/daiquocnguyen/ConvKB) | Fetched successfully through GitHub connector |
| [Pinned data ZIP](https://raw.githubusercontent.com/svjan5/kg-reeval/999b75e8a3ffa81973ea33bb22de17511b136bd1/data_compressed/FB15k-237.zip) | HTTP 200 reachability sampled; full cached archive checked by data preparation |
| [PyTorch installation guide](https://pytorch.org/get-started/locally/) and [CPU wheel index](https://download.pytorch.org/whl/cpu) | HTTP 200 for both |
| [Colab](https://colab.research.google.com/) | HTTP 200; live GPU selection, sign-in and Drive interaction not exercised |
| [Course requirements](https://lukmanovr.github.io/dkr/project/index.html) and [topics](https://lukmanovr.github.io/dkr/project/topics.html#track-e-reproducibility-studies) | HTTP 200 for both; topic fragment checked in returned page |

## Limits and metadata prepared for review

No full training or new full CUDA audit was run; local CUDA is unavailable and
long runs are outside scope. No live Colab GPU/Drive flow was executed. A final
presentation and final-report LaTeX source are not included. Saved-result
reconstruction and downloading frozen weights do not require retraining.
The original evaluation result ZIP is separate from the model host; the compact
committed evidence suffices for reconstruction without that ZIP.

GitHub About description:

> Reproducible tie-breaking audit of RotatE and ConvKB on FB15k-237, with filtered ranking, exact tie analysis, and verified evaluation artifacts.

To set it, use an authenticated GitHub CLI with repository permissions:

```sh
gh repo edit krutyaskii/Tie-Breaking-Audit --description "Reproducible tie-breaking audit of RotatE and ConvKB on FB15k-237, with filtered ranking, exact tie analysis, and verified evaluation artifacts."
```

This changes GitHub metadata separately from local file validation. Verify the
actual repository description after applying it; editing README alone does not
change GitHub About.
