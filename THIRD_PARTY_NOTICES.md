# Third-party notices and licence scope

This is a summary for users of this repository, not legal advice. The original licence texts
govern. A longer review is in [docs/licensing_and_attribution.md](docs/licensing_and_attribution.md).

## What the MIT licence covers

The [MIT licence](LICENSE) applies to the **original source code** written for this project:
`src/`, `scripts/`, `tests/`, configuration files and the GitHub Actions workflows.

It does not apply to the items below.

| Item | Terms |
|---|---|
| Fusion 360 Gallery Dataset | Autodesk's Fusion 360 Gallery Dataset licence (see below). **Not included** in this repository. |
| Results computed on the dataset (`results/`: aggregate metrics, tables, plots) | Research results derived from the dataset, shared for **non-commercial research** with attribution to the Fusion 360 Gallery Dataset. They contain no dataset geometry or labels. |
| Trained model weights | **Not included.** They were learned from the dataset; their redistribution is not cleared. |
| Documentation, images, animation and the original mounting-bracket CAD model | © Yugendheran Kumaran Thirumurugan. The bracket and all images in `assets/` were made for this project and contain no dataset geometry. No separate licence has been granted for them yet. |
| Third-party Python packages | Installed by the user from PyPI or the PyTorch index; **not redistributed** here. Their own licences apply (table below). |

## Fusion 360 Gallery Dataset

- Source: <https://github.com/AutodeskAILab/Fusion360GalleryDataset> (Segmentation Dataset,
  s2.0.1). Download it from the official source with `scripts/download_dataset.py`.
- Licence: *Fusion 360 Gallery Dataset Public License* (shipped in the official archive).
  Use is limited to **non-commercial research**. The dataset must not be redistributed in
  its entirety. Portions or modifications may be shared only under the conditions of the
  licence. Autodesk trademarks are not licensed.
- What this repository does: it publishes **no** dataset files, **no** derived geometry,
  features or label stores, **no** renders of dataset parts and **no** bulk lists of
  dataset part identifiers. A few aggregate summaries mention individual part identifiers
  as examples.
- Attribution: this project uses the **Fusion 360 Gallery Dataset**. Please cite
  K. D. D. Willis et al., "Fusion 360 Gallery: A Dataset and Environment for Programmatic
  CAD Construction from Human Design Sequences", SIGGRAPH 2021 (arXiv:2010.02392), and
  J. G. Lambourne et al., "BRepNet: A topological message passing system for solid models",
  CVPR 2021 (arXiv:2104.00706).

## Third-party software

Declared licences from the installed package metadata (checked 2026-12-13).

| Package | Licence |
|---|---|
| PyTorch | BSD-style, with additional component licences |
| PyTorch Geometric | MIT |
| cadquery-ocp (OCP bindings) | Apache-2.0; bundles Open CASCADE Technology (LGPL-2.1 with an additional exception) |
| VTK | BSD |
| PyVista, pyvistaqt | MIT |
| PySide6-Essentials (Qt for Python) | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only |
| NumPy, pandas, scikit-learn | BSD-3-Clause |
| SciPy | BSD |
| Matplotlib | Matplotlib licence (PSF-based) |
| Pillow | MIT-CMU |
| PyYAML, tqdm, rich | MIT; MPL-2.0 AND MIT; MIT |
| MkDocs, Material for MkDocs (documentation site only) | BSD-2-Clause; MIT |
| FFmpeg (external tool, animation only; not bundled) | LGPL/GPL, depending on the build |

No third-party binaries are distributed in this repository.
