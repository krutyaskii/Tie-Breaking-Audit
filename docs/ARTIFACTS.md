# Frozen checkpoints and report artifacts

## Hosting and exact downloads

The [Hugging Face checkpoint repository](https://huggingface.co/MariKarrp/tie-breaking-audit-checkpoints)
is the URL embedded in **Appendix C, page 6** of the
[final team PDF](../report/final_report.pdf). See [PDF provenance](../report/FINAL_REPORT.md).
This hosts downloadable packages; it is not a deployed inference API.

On **2 December 2026**, both ZIPs were downloaded from hosting revision
`9941fd9739e2b9979914db502a36e9098700e762`, their complete SHA-256 values matched
`audit_pipeline.py` and the existing run evidence, and all internal checksums
passed (33 RotatE files, 40 corrected ConvKB files).

| Model | Hosted filename | Local canonical filename |
| --- | --- | --- |
| RotatE | [rotate_colab_budget_handoff_20261102_130712.zip](https://huggingface.co/MariKarrp/tie-breaking-audit-checkpoints/resolve/9941fd9739e2b9979914db502a36e9098700e762/rotate_colab_budget_handoff_20261102_130712.zip) | `rotate_colab_budget_handoff_20261102_130712.zip` |
| Corrected ConvKB | [convkb_colab_budget_handoff_20261111_025759 (1).zip](https://huggingface.co/MariKarrp/tie-breaking-audit-checkpoints/resolve/9941fd9739e2b9979914db502a36e9098700e762/convkb_colab_budget_handoff_20261111_025759%20%281%29.zip) | `convkb_colab_budget_handoff_20261111_025759.zip` |

The host contains ZIPs, not just standalone `model.pt` files. They are the exact
handoffs required by the frozen evaluator; no repackaging or hash bypass is
needed. It currently has no `.zip.sha256` sidecars. The pipeline does not require
them: it checks fixed ZIP and checkpoint hashes, internal manifests, dictionaries
and validation-selection evidence before scoring.

| Model | Archive SHA-256 | Selected `model.pt` SHA-256 |
| --- | --- | --- |
| RotatE | `2c66eecac4fe499f8c3d695cb107d1c6025cda6758c875ea0461ba59421a0d1b` | `5ec0bbc39e9568f6362ac38010cc752531dfbdba7aaea029661838707ce8b622` |
| Corrected ConvKB | `9008666f453d8306531b6cbf884cbd79b22d380198ba5124a205e47745065a5b` | `dfa921d625ae229320106a6321844991a385ca4f9a3cb87117eb29e212cbfe46` |

These agree with [RotatE run evidence](../reports/rotate_colab_budget_run.json),
[the RotatE sidecar](../reports/rotate_colab_budget_handoff_20261102_130712.zip.sha256),
[corrected ConvKB evidence](CONVKB_HANDOFF.md), the report's Appendix C, and
both models' `metadata.json` under [frozen results](../reports/final_audit/).
The 8 November ConvKB package has the legacy architecture and is excluded.

## Download and verify with the Python standard library

Run this Python snippet from the repository root, for example in an interactive
Python session or saved as a temporary script. It needs internet, but no PyTorch,
Hugging Face account, package installation or inference service. It creates the
ignored `checkpoints/` directory, downloads both original ZIPs, gives the ConvKB
copy its canonical local name, and raises on any checksum mismatch. Existing
files are verified and reused, never silently replaced.

```python
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

base = "https://huggingface.co/MariKarrp/tie-breaking-audit-checkpoints/resolve/"
base += "9941fd9739e2b9979914db502a36e9098700e762/"
packages = [
    ("rotate_colab_budget_handoff_20261102_130712.zip",
     "rotate_colab_budget_handoff_20261102_130712.zip",
     "2c66eecac4fe499f8c3d695cb107d1c6025cda6758c875ea0461ba59421a0d1b"),
    ("convkb_colab_budget_handoff_20261111_025759%20%281%29.zip",
     "convkb_colab_budget_handoff_20261111_025759.zip",
     "9008666f453d8306531b6cbf884cbd79b22d380198ba5124a205e47745065a5b"),
]
folder = Path("checkpoints")
folder.mkdir(exist_ok=True)
for hosted, local, expected in packages:
    path = folder / local
    if not path.exists():
        urlretrieve(base + hosted, path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}: {actual}")
    print("Verified:", path)
```

A download interrupted mid-file may leave a partial ZIP. Move that failed copy
aside and retry; do not change the expected hashes. Browser downloads are also
supported: use the exact links above, keep bytes unchanged, and rename ConvKB
locally or quote its original ` (1)` filename in commands.

## Score the downloaded packages

First install the appropriate CPU or CUDA evaluation environment as described
in [README](../README.md#setup-and-environments), then prepare the data:

```sh
python prepare_data.py
python audit_pipeline.py --rotate-archive "checkpoints/rotate_colab_budget_handoff_20261102_130712.zip" --convkb-archive "checkpoints/convkb_colab_budget_handoff_20261111_025759.zip" --out runs/hosted_validation --device cpu --threads 4 --smoke-only
```

These create verified data and a validation-only integration run (16 queries per
model), checks/logs and a preliminary evidence ZIP beside the output directory.
They do not train models or produce a new scientific test result. For complete
scoring, use [the full CUDA command](../README.md#shared-evaluation-commands)
with a fresh output directory and working CUDA. Training is unnecessary.
A new training export cannot replace the hash-pinned historical packages.

The original evaluation result bundle is a different artifact from these model
ZIPs. Its separately provided SHA-256 is
`88273c8dc37b838b9589cb3b6e43245535850d8125e47e121890477a8a481201`.
It is not listed at the checkpoint host. The committed compact evidence is
sufficient for [result reconstruction without weights or GPU](../README.md#reconstruct-saved-results).
