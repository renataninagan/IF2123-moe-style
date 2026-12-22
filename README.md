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

Then the result will be stored at:
```
output/<name>.png
```

## Folder structure

```
clean/front/        moe head kit layers, front view
clean/3per4/        moe head kit layers, three-quarter view
test/               input sprites (PNG/WebP)
test/overrides.json (optional) per-target corrections
output/             generated previews
code/
  make_head_preview.py  main pipeline (detection, traits, alignment, hue, output)
  subspace.py           PCA/SVD subspace (project / reconstruct / replace)
requirements.txt    Python dependencies
setup.sh            create the virtual environment and install dependencies
```
