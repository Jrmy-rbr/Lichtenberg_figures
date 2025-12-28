# Lichtenberg Figures

Browser + Python implementations for generating Lichtenberg-style trees.

## Quick start (web)
- Open `index.html` in a browser (or host the repo on GitHub Pages). It auto-generates a daily-seeded figure.
- Add `?debug` to the URL to see generation stats (vertex/edge counts and time).
- Use the “Download PNG/SVG” buttons to export the current render.
- Run `set_seed(<number>)` in the console to regenerate with a custom seed.

## Quick start (Python)
- Install deps (`pip install -r requirement.txt`).
- Run `python src/python/lichtenberg.py` to generate a matplotlib render using the same algorithm.

## Notes
- JS version lives in `JS/` (loaded by `index.html`). Python source sits in `src/python/` with the R*-tree in `src/python/spatial/`.
- Coordinates are normalized to [-1.1, 1.1]^2 and scaled to fit the canvas while preserving aspect ratio.
