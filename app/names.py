"""Kazakh class names, shared with the slides and the report (report/names_kk.json)."""

import json

from app.predictor import CLASSES, ROOT

_KK = json.loads((ROOT / "report/names_kk.json").read_text(encoding="utf-8"))
_CROPS = {"Corn_(maize)": "Corn", "Pepper,_bell": "Pepper", "Cherry_(including_sour)": "Cherry"}
_DISEASES = {"Cercospora_leaf_spot Gray_leaf_spot": "gray leaf spot", "Spider_mites Two-spotted_spider_mite": "spider mites",
             "Tomato_Yellow_Leaf_Curl_Virus": "yellow leaf curl", "Tomato_mosaic_virus": "mosaic virus",
             "Haunglongbing_(Citrus_greening)": "greening", "Esca_(Black_Measles)": "esca",
             "Leaf_blight_(Isariopsis_Leaf_Spot)": "leaf blight"}


def kazakh(label: str) -> str:
    crop, disease = label.split("___")
    disease = _DISEASES.get(disease, disease.strip("_").replace("_", " ").lower())
    return f"{_KK['crops'][_CROPS.get(crop, crop)]}: {_KK['diseases'][disease]}"


NAMES = [kazakh(c) for c in CLASSES]
CROPS = sorted({n.split(": ")[0] for n in NAMES})
