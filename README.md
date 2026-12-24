# Plant Disease Recognition from Leaf Images

Final project for **CV 4 — Computer Vision and Image Recognition** (Astana IT University, 2026–2027).

**Research question.** How well do models trained on lab-condition leaf images (PlantVillage)
generalize to in-field photos (PlantDoc), and which techniques reduce this domain gap?

> Status: week 1, setup. Results will be added as experiments complete.

## Data

| Dataset | Role | Source |
|---|---|---|
| PlantVillage (color + segmented) | train / val / in-domain test | [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset) (CC BY-SA 3.0 per the repo's HF card; to be verified) |
| PlantDoc | out-of-domain (field) test, few-shot fine-tuning | [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) (CC BY 4.0) |

## Setup

Requires Python 3.11 and an NVIDIA GPU (developed on an RTX 3060 Laptop, 6 GB).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python scripts/check_env.py       # GPU smoke test
python scripts/download_data.py   # ~2.5 GB, writes results/dataset_summary.csv
```

Downloaded data: PlantVillage 54,305 color / 54,306 segmented images in 38 classes;
PlantDoc 2,336 train (28 classes) / 236 test (27 classes). 87 PlantDoc file names contain
characters Windows forbids (e.g. `?`) and are renamed with `_` on export.

## Repository layout

```
configs/     experiment configs (one YAML per experiment)
data/        raw data (gitignored) and fixed split files (committed)
src/         datasets, models, training and evaluation code
scripts/     data download, environment check
notebooks/   EDA and result analysis
results/     metrics and figures
app/         Gradio demo
report/      report and slides
notes/       literature notes
```

## Experiments (plan)

| ID | Experiment |
|---|---|
| E1 | Linear baseline: HOG + color features → Logistic Regression / Linear SVM |
| E2 | CNN from scratch |
| E3 | Transfer learning: ResNet-50, EfficientNet-B0 (linear probe vs fine-tuning) |
| E4 | Regularization and optimization ablation |
| E5 | Cross-domain evaluation on PlantDoc + Grad-CAM |
| E6 | Closing the domain gap: augmentation, background removal, few-shot fine-tuning |
| E7 | Vision Transformer vs CNN (stretch) |
| E8 | Efficiency: params, FLOPs, latency (stretch) |
