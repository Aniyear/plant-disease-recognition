// Short slide deck for LMS assignment 1 (problem and methodology): report/01_slides.pptx
const { read } = require("./lib");
const e = read("results/eda.json"), n = (x) => x.toLocaleString("en-US");
const { pres, C, L, W, sec, slide, text, card, img, cell, hd, write } =
  require("./deck")("Plant Disease Recognition: Problem and Methodology", "Plant Disease Recognition: Problem and Methodology");
const badge = (s, t, x, y, d = 0.7) => s.addText(t, { shape: pres.ShapeType.ellipse, x, y, w: d, h: d, margin: 0, fill: { color: C.text2 }, color: C.background1, bold: true, fontSize: 16, align: "center", valign: "middle", objectName: `Badge ${t}` });
const table = (s, head, rows, colW, o = {}) => s.addTable([head.map((t) => hd(t)), ...rows.map((r) => r.map((t, i) => cell(t, i === 0 ? { bold: true, color: C.text2 } : {})))],
  { x: L, y: 1.5, w: W, colW, rowH: 0.6, objectName: "Table", ...o });

sec("Problem");
{
  const s = slide("Cover", "Plant Disease Recognition from Leaf Images", "This is the first stage of my project: the research problem, the goal, the methods and the plan.");
  s.addText([{ text: "Research problem and methodology", options: { breakLine: true, paraSpaceAfter: 12 } }, { text: "Aniyar Baibossyn", options: { bold: true, breakLine: true } },
    { text: "CV 4. Computer Vision and Image Recognition", options: { breakLine: true } }, { text: "Astana IT University, 25 December 2026" }], { placeholder: "body" });
  img(s, "assets/lab.png", 7.75, 0.75, 2.9, [1, 1], "Laboratory photo of a grape leaf with black rot");
  img(s, "assets/field.png", 9.85, 3.85, 2.9, [1, 1], "Field photo of a grape leaf with black rot");
}
{
  const s = slide("Title only", "A high benchmark score is not enough",
    "Diseases and pests take 17 to 30 percent of the yield of the main crops, so early diagnosis from a phone photo is useful. On the PlantVillage benchmark the task looks solved: 99.35 percent in 2016. But the same paper reports only 31.4 percent on images from online sources. And a classifier that sees only eight background pixels gets 49 percent. So the scientific problem is that the benchmark does not show whether a model works in the field.");
  [["99.35%", "accuracy on PlantVillage, laboratory photos (Mohanty et al., 2016)", C.accent1], ["31.4%", "the same study, images from online sources", C.accent2], ["49.0%", "on PlantVillage from only 8 background pixels (Noyan et al., 2022)", C.accent2]].forEach(([x, t, c], i) => {
    const xx = L + i * 4.14;
    card(s, xx, 1.6, 3.85, 2.9, `Fact ${i + 1}`);
    text(s, x, xx + 0.3, 1.8, 3.3, 1.0, { fontSize: 48, bold: true, color: c, valign: "middle" });
    text(s, t, xx + 0.3, 2.95, 3.3, 1.4);
  });
  text(s, [{ text: "Practical relevance: ", options: { bold: true } }, { text: "pests and diseases take 17 to 30% of the yield of major crops (Savary et al., 2019). A phone photo is a cheap early signal, if the model works outside the laboratory.", options: { breakLine: true } },
    { text: "Scientific relevance: ", options: { bold: true } }, { text: "the benchmark hides how models behave on photos from another source." }], L, 4.85, W, 1.8, { paraSpaceAfter: 8 });
}
{
  const s = slide("Title only", "Goal, object and subject of research",
    "The goal is to measure how accurate laboratory models are on field photos and to find training methods that raise this accuracy. The object is recognition of plant diseases from leaf images. The subject is generalisation from laboratory to field photos. The four hypotheses below are tested in the experiments.");
  [["Goal", "Determine how accurately models trained on laboratory photos recognise diseases on field photos, and raise this accuracy"], ["Object", "Automatic recognition of plant diseases from leaf images with machine learning"], ["Subject", "Generalisation of image classifiers from laboratory to field photos and methods that improve it"]].forEach(([h, t], i) => {
    const x = L + i * 4.14;
    card(s, x, 1.5, 3.85, 2.55, h);
    text(s, h, x + 0.3, 1.65, 3.3, 0.45, { fontSize: 22, bold: true, color: C.text2 });
    text(s, t, x + 0.3, 2.2, 3.3, 1.75, { fontSize: 16 });
  });
  [["H1", "In the laboratory: pretrained networks > CNN from scratch > linear models"], ["H2", "Every model loses a large part of its accuracy in the field"], ["H3", "Part of the laboratory accuracy comes from the background"], ["H4", "Augmentation, random backgrounds and a few field photos reduce the gap"]].forEach(([k, t], i) => {
    const x = L + (i % 2) * 6.2, y = 4.4 + Math.floor(i / 2) * 1.15;
    badge(s, k, x, y);
    text(s, t, x + 0.95, y - 0.05, 4.85, 0.8, { fontSize: 16, valign: "middle" });
  });
}
{
  const s = slide("Title only", "Seven tasks lead to the goal", "The tasks follow each other. First the literature and the data, then baselines, networks, the analysis of the gap, methods to reduce it, and the presentation of results.");
  [["T1", "Review related work, define the problem and hypotheses"], ["T2", "Collect two datasets, check quality, map classes, split by leaf"], ["T3", "Build baselines: linear models and a test of background bias"], ["T4", "Train CNNs from scratch, pretrained CNNs and a vision transformer"],
    ["T5", "Measure the gap between laboratory and field, find its causes"], ["T6", "Test augmentation, random backgrounds and training on field photos"], ["T7", "Present a report, slides and a demo application"]].forEach(([k, t], i) => {
    const y = 1.5 + i * 0.77;
    badge(s, k, L, y, 0.6);
    text(s, t, L + 0.95, y, 11, 0.6, { valign: "middle", fontSize: 20 });
  });
}
sec("Methodology");
{
  const s = slide("Title only", "Laboratory photos for training, field for testing", "PlantVillage is the laboratory set and PlantDoc is the field set. They share 27 classes. PlantVillage has several photos of one leaf, so I split it by leaf, not by image. Otherwise 97 percent of test images would share a leaf group with training.");
  img(s, "../results/figures/lab_field_samples.png", L, 1.5, 7.3, [1380, 532], "Six leaf diseases in laboratory photos (top) and field photos (bottom)");
  s.addTable([[hd(""), hd("PlantVillage", { align: "right" }), hd("PlantDoc", { align: "right" })], ...[["Images", n(e.plantvillage.images), n(e.plantdoc.images)], ["Classes", "38", "27"], ["Crops", "14", "13"], ["Format", "JPEG", "JPEG, PNG"], ["Size", "256×256", `${n(e.plantdoc.n_sizes)} sizes`]]
    .map((r) => r.map((t, i) => cell(t, { align: i ? "right" : "left" })))], { x: 8.3, y: 1.5, w: 4.43, colW: [1.23, 1.6, 1.6], rowH: 0.47, objectName: "Dataset table" });
  [["Split by leaf", `PlantVillage: ${n(e.plantvillage.split.train)} training, ${n(e.plantvillage.split.val)} validation, ${n(e.plantvillage.split.test)} test images`], ["Field test", `All ${n(e.plantdoc.images)} PlantDoc images, or its ${e.plantdoc.split.test} official test images after training on field photos`]].forEach(([h, t], i) => {
    const x = L + i * 6.2;
    card(s, x, 4.85, 5.93, 1.75, h);
    text(s, h, x + 0.3, 5.0, 5.3, 0.4, { fontSize: 20, bold: true, color: C.text2 });
    text(s, t, x + 0.3, 5.5, 5.3, 1.0, { fontSize: 16 });
  });
}
{
  const s = slide("Title only", "Each method answers one question", "Every method has a reason. Linear models show the lower bound. The CNN from scratch shows what learning gives without pretraining. EfficientNet is the main model because it fits my GPU and allows repeated runs. ResNet and DeiT check that conclusions do not depend on one architecture. PyTorch gives access to gradients, which I need for Grad-CAM.");
  table(s, ["Choice", "Reason"], [["HOG + colour, linear models", "Lower bound with hand-crafted features"], ["CNN from scratch, 3 to 5 blocks", "Shows what learned features give without pretraining"], ["EfficientNet-B0", "Main model: 4 M parameters, allows repeated runs on a 6 GB GPU"], ["ResNet-50, DeiT-S", "Check that conclusions hold for another CNN and for a transformer"],
    ["Random backgrounds, augmentation", "Remove the background cue and vary light and scale"], ["Grad-CAM, masked images", "Show whether the model uses the leaf or the background"], ["PyTorch, timm, scikit-learn", "Full control of training, ready ImageNet weights, tested metrics"]], [4.6, 7.53]);
}
{
  const s = slide("Title only", "Results are judged by criteria set per task", "Accuracy allows comparison with earlier work. Macro-F1 gives small classes the same weight. The gap between laboratory and field accuracy answers the research question. A method counts as useful only if the 95 percent interval of its improvement lies above zero.");
  table(s, ["Expected result", "Criterion"], [["Clean data, fixed split", "No unreadable or unlabelled file; no leaf in two parts of the split"], ["Comparison of models", "Accuracy, top-3 accuracy and macro-F1 in the laboratory and in the field; 3 seeds for main settings"], ["Size and causes of the gap", "Laboratory accuracy minus field accuracy; accuracy without background; Grad-CAM inside the leaf"], ["Methods that help", "95% interval of the improvement on field photos lies above zero"], ["Report, slides, demo", "Every number can be traced to a saved run"]], [4.0, 8.13], { rowH: 0.78 });
}
sec("Plan");
{
  const s = slide("Title only", "Plan: experiments done, defence ahead", "This is the plan with real dates. The data, baselines and training are complete. The final report and slides exist as a draft and will be finalised two or three days before the exam. The main risk was training time on one laptop GPU. I am ready for questions.");
  table(s, ["Stage", "Work", "Depends on", "Date", "Status"], [["S1", "Problem, reading list, hypotheses, plan", "–", "17 December", "Done"], ["S2", "Data: download, cleaning, split, EDA", "S1", "17–24 December", "Done"], ["S3", "Baselines and the 8-pixel test", "S2", "24 December", "Done"], ["S4", "Training of all networks, 51 runs", "S2", "24–25 December", "Done"], ["S5", "Statistics, Grad-CAM, error analysis", "S3, S4", "25 December", "Done"],
    ["S6", "Reports 1 and 2 in the LMS", "S1, S2", "25 December", "Due"], ["S7", "Final report, slides, demo", "S5", "2–3 days before the exam", "Draft ready"], ["S8", "Rehearsal and defence", "S7", "Exam day", "Planned"]], [0.9, 5.0, 1.5, 3.03, 1.7], { rowH: 0.56 });
}
write("01_slides.pptx");
