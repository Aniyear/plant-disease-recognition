# Plant Disease Recognition from Leaf Images

Final project for **CV 4 — Computer Vision and Image Recognition** (Astana IT University, 2026–2027).

**Research question.** How well do models trained on lab-condition leaf images (PlantVillage)
generalize to in-field photos (PlantDoc), and which techniques reduce this domain gap?

**Author:** Aniyar Baibossyn

**Answer in short.** A fine-tuned EfficientNet-B0 reaches 99.0% on laboratory photos and only 16.8% on field photos.
Strong augmentation with random backgrounds raises the field accuracy to 27.3% without any field labels.

![The same six diseases in laboratory and field photos](results/figures/lab_field_samples.png)

| Read | File |
|---|---|
| Final report | [PDF](report/03_final_report.pdf) |
| Slides | [PDF](report/plant_disease_slides.pdf) |
| Demo notebook in Kazakh | [notebook](notebooks/interim_demo_kk.ipynb) |
| Problem and methodology | [PDF](report/01_problem_and_methodology.pdf), [short slides](report/01_slides.pdf) |
| Data and exploratory analysis | [PDF](report/02_data_and_eda.pdf), [notebook](notebooks/data_preparation_and_eda.ipynb) |

## Results

| Model | Lab (PlantVillage test) | Field (all 2,558 PlantDoc images) |
|---|---|---|
| HOG + colour, logistic regression | 88.5% | 3.9% |
| CNN from scratch, 4 blocks | 97.8% | 8.1% |
| EfficientNet-B0, fine-tuned (3 seeds) | 99.0% | 16.8% |
| + strong augmentation (3 seeds) | 99.2% | 20.3% |
| + wide zoom (3 seeds) | 99.3% | 23.2% |
| + random backgrounds (3 seeds) | 99.1% | 27.3% |
| DeiT-S, strong augmentation + random backgrounds | 99.0% | 28.8% |

Fine-tuning on 232 / 2,322 labelled field photos gives 53.7% / 70.9% on the 236 official PlantDoc
test images (37.4% without them). The two field scores use different images and must not be mixed.
All settings: `results/summary.csv`, one file per run: `results/runs/`.

`results/runs_v1_shear/` holds a discarded first series: its augmentation sheared the leaf when a
rotation met a single flip. It is kept for comparison only.

## Data

| Dataset | Role | Source |
|---|---|---|
| PlantVillage (color + segmented) | train / val / in-domain test | [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset) (CC BY-SA 3.0) |
| PlantDoc | out-of-domain (field) test, few-shot fine-tuning | [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) (CC BY 4.0) |

The datasets are not stored here. Example images in the figures, slides, notebooks and app come from these two datasets
and keep their licences; some are resized, masked or augmented.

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

## Data notebook

`notebooks/data_preparation_and_eda.ipynb` (also as `.html`) shows the raw and processed data, the quality check,
the split, the class distribution and the augmentation.

## Reproduce

```powershell
python -m src.data.prepare        # splits, 224x224 cache, leaf masks
python -m src.baselines           # HOG + colour, 8 border pixels
python -m src.train --all         # 51 runs, about 5 hours on an RTX 3060 Laptop
python -m src.data.quality        # quality check of the raw files, before/after figure
python -m src.eda                 # dataset statistics
python -m src.explain             # Grad-CAM
python -m src.figures             # tables and figures from results/
python -m src.errors              # errors on field photos
python -m src.mvp_eval            # settings and scores of the web app model
python -m app.app                 # web app, see below
```

Reports: `node report/03_final_report.js` (needs the npm package `docx`), slides: `node report/slides.js`
(needs `pptxgenjs`). Both read their numbers from `results/`.

## Web app (MVP)

![The web app: a tomato leaf photo, the answer and the heat map](report/assets/mvp_sure.png)

`run_app.bat` or `python -m app.app` opens a local page in Kazakh: upload a leaf photo and get the crop and disease,
the top 3 classes and a Grad-CAM map. Below 50% confidence the app says that it is not sure. It works offline.

The answer is a weighted average of six EfficientNet-B0 networks: three fine-tuned on field photos and the same three
before that step. It reaches 73.3% on the 236 PlantDoc test photos and 89.1% on laboratory photos
(`results/mvp.json`). The app needs `few_from_pv_f100_s*.pt` and `ft_effb0_strong_bg_s*.pt` in `checkpoints/`;
the weights are not stored here, `python -m src.train --all` creates them. Do not use the answers to choose a treatment.

## Repository layout

```
configs/     all experiments in one YAML file
data/        raw data and cache (gitignored), split files (committed)
src/         data pipeline, models, training, statistics, figures, Grad-CAM
scripts/     data download, environment check, latency
results/     metrics of every run, summary tables, figures
app/         web app (MVP) and its example photos
report/      three reports (docx, pdf), slides and their build scripts
notes/       literature notes
```

## Experiments

| ID | Experiment |
|---|---|
| E1 | HOG + colour with logistic regression / linear SVM; random forest on 8 border pixels |
| E2 | CNN from scratch with 3, 4 and 5 blocks |
| E3 | EfficientNet-B0 and ResNet-50, linear probe and fine-tuning |
| E4 | Ablation: augmentation, label smoothing, weight decay, optimizer |
| E5 | Random split against split by leaf |
| E6 | Strong augmentation, wide zoom (control), random backgrounds |
| E7 | DeiT-S against the CNNs |
| E8 | Fine-tuning on 10 to 100% of the PlantDoc training images |
