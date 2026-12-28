"""Web app (MVP) in Kazakh: leaf photo -> crop and disease, top-3 classes and a Grad-CAM heat map.

    python -m app.app            # opens http://127.0.0.1:7860 in the browser, works offline
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage data leaves the computer

import gradio as gr
from PIL import Image

from app.names import CROPS, NAMES
from app.predictor import ROOT, THRESHOLD, Predictor

EXAMPLES = ROOT / "app/examples"
SAMPLES = json.loads((EXAMPLES / "examples.json").read_text(encoding="utf-8"))
SCORES = json.loads((ROOT / "results/mvp.json").read_text(encoding="utf-8"))
predictor = Predictor()

CSS = """
.gradio-container {max-width: 1120px !important; margin: 0 auto !important}
html, body, gradio-app {background: #F9FAFB !important}
#samples, #samples .gallery-container, #samples .grid-wrap {height: auto !important; min-height: 0 !important; max-height: none !important; overflow: visible !important}
#samples .grid-container {padding: 0 !important; align-items: start}
#samples .gallery-item, #samples .thumbnail-item {height: auto !important; aspect-ratio: auto !important}
#samples .thumbnail-item {box-shadow: none; border: 0; background: none}
#samples img {height: 92px !important; border-radius: 8px}
#samples .caption-label {position: static; display: block; max-width: 100%; margin: 0; padding: 4px 2px; border: 0; background: none; color: #1C2420; font-size: 13px; line-height: 1.25; white-space: normal; text-align: left; opacity: 1; transform: none}
.answer {border-radius: 12px; padding: 18px 22px; background: #E7F1EB; color: #1C2420}
.answer.unsure {background: #FCEBDD}
.answer h2 {margin: 0 0 6px; font-size: 26px; color: #0E6B45}
.answer.unsure h2 {color: #A84E0E}
.answer p {margin: 0; font-size: 17px; color: #1C2420}
"""


FONT = ["Segoe UI", "Helvetica Neue", "Arial", "sans-serif"]  # system fonts: the app must work offline
THEME = gr.themes.Soft(primary_hue="emerald", font=FONT, font_mono=FONT)


def percent(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%".replace(".", ",")


def card(title: str, body: str, unsure: bool = False) -> str:
    return f'<div class="answer{" unsure" if unsure else ""}"><h2>{title}</h2><p>{body}</p></div>'


WAITING = card("Сурет күтілуде", "Жапырақтың суретін жүктеңіз немесе төмендегі мысалдардың бірін таңдаңыз.")


def diagnose(image):
    if image is None:
        return WAITING, None, None
    probs, heat = predictor(image)
    order = probs.argsort()[::-1][:3]
    name, top = NAMES[order[0]], float(probs[order[0]])
    if top >= THRESHOLD:
        answer = card(name, f"Модельдің сенімділігі: {percent(top)}")
    else:
        answer = card("Модель сенімді емес",
                      f"Ең ықтимал жауап: {name} ({percent(top)}). Бір жапырақты жарық жерде, жақыннан қайта түсіріп "
                      "көріңіз. Суретте жапырақ болмаса, жауапты ескермеңіз.", unsure=True)
    return answer, {NAMES[i]: float(probs[i]) for i in order}, heat


def open_sample(event: gr.SelectData):
    image = Image.open(EXAMPLES / SAMPLES[event.index]["file"])
    return image, *diagnose(image)


field, lab = SCORES["field_test"], SCORES["lab_test"]
ABOUT = f"""
**Модель.** Алты EfficientNet-B0 желісі жауаптарының салмақталған орташасы: үшеуі далалық суреттермен қосымша оқытылған,
қалған үшеуі — сол желілердің қосымша оқытуға дейінгі нұсқалары.

**Дәлдігі.** Модель бұрын көрмеген {field["images"]} далалық суретте {percent(field["acc"])}, зертханалық суреттерде {percent(lab["acc"])}.
Модель сенімді болған далалық суреттерде дәлдік {percent(field["acc_sure"])}. Мұндай суреттердің үлесі {percent(field["share_sure"])}.

**Нені таниды.** {len(CROPS)} дақыл, {len(NAMES)} класс: {", ".join(CROPS).lower()}. Басқа өсімдіктерді танымайды.

**Ескерту.** Бұл — оқу жобасы. Өсімдікті емдеу туралы шешімді маманмен ақылдасып қабылдаңыз.
"""

with gr.Blocks(title="Өсімдік ауруларын тану") as demo:
    gr.Markdown("# Өсімдік ауруларын жапырақ суреті бойынша тану\n"
                "Жапырақтың суретін жүктеңіз. Модель дақыл мен ауруды анықтап, суреттің қай жеріне қарағанын көрсетеді.")
    with gr.Row(equal_height=False):
        with gr.Column():
            photo = gr.Image(type="pil", label="Жапырақ суреті", height=360, sources=["upload", "webcam", "clipboard"],
                             buttons=[], placeholder="Суретті осында сүйреп әкеліңіз немесе басып таңдаңыз")
            with gr.Row():
                clear = gr.Button("Тазалау")
                run = gr.Button("Анықтау", variant="primary")
            gr.Markdown("**Мысалдар.** Суретті басыңыз. Астында шын класы жазылған.")
            samples = gr.Gallery([(str(EXAMPLES / s["file"]), s["label"]) for s in SAMPLES], show_label=False, container=False,
                                 columns=4, height="auto", object_fit="cover", allow_preview=False, interactive=False, buttons=[], elem_id="samples")
        with gr.Column():
            answer = gr.HTML(WAITING)
            top3 = gr.Label(label="Ең ықтимал үш жауап", num_top_classes=3, show_heading=False)
            heat = gr.Image(label="Модель қай жерге қарады (Grad-CAM)", height=300, interactive=False, buttons=["fullscreen"])
    outputs = [answer, top3, heat]
    with gr.Accordion("Модель туралы", open=False):
        gr.Markdown(ABOUT)
    samples.select(open_sample, None, [photo, *outputs], api_visibility="private")
    run.click(diagnose, photo, outputs, api_name="diagnose")
    photo.upload(diagnose, photo, outputs, api_visibility="private")
    clear.click(lambda: (None, WAITING, None, None), None, [photo, *outputs], api_visibility="private")


if __name__ == "__main__":
    demo.launch(inbrowser="APP_NO_BROWSER" not in os.environ, footer_links=[], css=CSS, theme=THEME,
                js="() => document.body.classList.remove('dark')")
