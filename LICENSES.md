# Third-party licenses

Checked Thu Dec 24, 2026, about 1:30 PM ET.

| Component | Where it is | License found | Evidence |
|---|---|---|---|
| Upstream ScrollPrize **villa** source (not vendored here; fetched by `scripts/setup_villa.sh`) | `repos/villa/vesuvius/src/` | **MIT**, "Copyright (c) 2024 Vesuvius Challenge" | Our local copy had no LICENSE file, because only `vesuvius/src` was copied and that folder is not a git repository. The public repo github.com/ScrollPrize/villa reports MIT through the GitHub API. Its LICENSE on `main` is saved as `licenses/villa_LICENSE_main.txt` and copied here to `third_party/villa-LICENSE`. All 929 copied files are byte-identical (git blob SHA-1) to ScrollPrize/villa `main` as fetched Dec 24, 2026. |
| Base model **stos-25.57m-linear-fs4.pt** | `data/models/` (not included yet) | **MIT** | Hugging Face `scrollprize/stos` model card: `license: mit`. The public SHA256SUMS lists `6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba`, which matches our file's recorded SHA-256. Saved: `licenses/hf_stos_README.md`, `licenses/hf_stos_SHA256SUMS`. |
| Base model **dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt** | `data/models/` (not included yet) | **MIT**, "Copyright (c) 2026 Scroll Prize / Vesuvius Challenge" | Hugging Face `scrollprize/dinovol_v2_ps8_with_paris4_352500`: card `license: mit`, README "MIT. See LICENSE". The download metadata of our copy records repo revision `6a8cccbafef191a966da815e22ff5c6eae075aae`, the same as the current HF revision. Saved: `licenses/hf_dinovol_README.md`; LICENSE copied to `weights/DINOVOL_LICENSE_MIT.txt`. |

## What this means
- MIT allows use, modification and redistribution, including commercially, as long as the copyright notice and permission notice are kept. A release that includes the villa source, or weights derived from stos or DINOVOL, should ship these MIT notices.
- The 3D Ink Detection Prize accepts open licenses, and non-commercial licenses such as CC BY-NC 4.0 are allowed. The progress prize terms say a winner must open-source the method under a permissive license to accept the prize.
- Our own code and weights are released under the MIT License (`LICENSE`). If pseudo-label data or checkpoints from pseudo-label training are released, check whether the prize rules require those to be CC BY-NC 4.0.
- Note: the upstream villa source includes other subpackages besides stos and DINOVOL. Only the MIT license of the repository as a whole was checked.

## Still to record
- License of the training data (the Vesuvius Challenge open data is described as CC BY-NC 4.0 on some model cards). Check before release if we redistribute any derived cubes.
