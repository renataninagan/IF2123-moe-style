# Moe Sprite Re-Stylizer
## Requirements

- Python 3.10 or newer
- [`numpy`](https://pypi.org/project/numpy/),
  [`opencv-python`](https://pypi.org/project/opencv-python/),
  [`Pillow`](https://pypi.org/project/Pillow/)

Tested with Python 3.14, numpy 2.5.5, opencv-python 5.1.0.95 and Pillow 13.0.0.

## Setup

Create a virtual environment and install the dependencies.

With the helper script:

```bash
bash setup.sh
```

Or manually:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

From the repository root:

```bash
.venv/bin/python code/make_head_preview.py
```

This processes every sprite in `test/` (PNG/WebP, ignoring `reference_*`) and
writes the full sprite with the new head stitched onto the original body:

```
output/<name>.png
```

## Folder structure

```
clean/front/        moe head kit layers, front view
clean/3per4/        moe head kit layers, three-quarter view
test/               input sprites (PNG/WebP)
test/overrides.json optional per-target corrections
output/             generated previews
code/
  make_head_preview.py  main pipeline (detection, traits, alignment, hue, output)
  subspace.py           PCA/SVD subspace (project / reconstruct / replace)
requirements.txt    Python dependencies
setup.sh            create the virtual environment and install dependencies
```

### Kit layers

Each view folder contains `back.png`, `head.png`, the eye variants
(`eye round normal.png`, `eye round half.png`, `eye square normal.png`,
`eye square half.png`, `eye closed.png`), the hair variants (`hair ...png`,
`bangs.png`, `no bangs.png`) and the expression layers (`neutral.png`,
`smile.png`, `happy.png`, `sad.png`). Layers are authored on a top-anchored
256x282 base canvas; long-hair documents use a 348x503 canvas with the base
placed at offset `(45, 22)`.