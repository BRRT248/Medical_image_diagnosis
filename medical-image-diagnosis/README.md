
# Medical Image Diagnosis — CNN + Saliency (Synthetic)

Demonstrates medical image classification with a small **CNN** and **saliency maps** on synthetic images that imitate lesions.

## Run
```bash
python -m venv .venv && . .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
make simulate
make train
make figures
```

## Visuals
- ROC/PR curves
- Example predictions grid
- Saliency overlays for interpretability

---

**Engineering**: CI workflow, `pyproject.toml`, `pre-commit`, and minimal tests included.
