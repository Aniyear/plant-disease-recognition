// Builds report/plant_disease_slides.pptx; every number comes from results/.
//   PPTX_SKILL_SCRIPTS must point to the folder that holds apply_theme.js
const path = require("path"), fs = require("fs");
const pptxgen = require("pptxgenjs");
const { read, summary } = require("./lib");
const { applyTheme } = require(path.join(process.env.PPTX_SKILL_SCRIPTS, "apply_theme.js"));

const S = summary(), a = read("results/analysis.json"), b = read("results/baselines.json");
const cam = read("results/gradcam_focus.json"), e = read("results/eda.json");
const base = "ft_effb0", bg = "ft_effb0_strong_bg", LAB = "pv_test.acc", ALL = "pd_all.acc", LEAF = "pv_test_leaf.acc";
const f1 = (x) => (100 * x).toFixed(1), v = (r, m) => f1(S[r][m]), num = (x) => +(100 * x).toFixed(1);
const cmp = (x, y) => a.comparisons[`${x} -> ${y}`], n = (x) => x.toLocaleString("en-US");
const camMean = (r) => f1([0, 1, 2].reduce((s, i) => s + cam[`${r}_s${i}`].cam_inside_leaf, 0) / 3);
const co = a.comparisons.coarse, X = a.extras, few = a.few_shot;

const THEME = { name: "Leaf", headFontFace: "Calibri", bodyFontFace: "Calibri", colors: {
  dk1: "1C2420", lt1: "FFFFFF", dk2: "0E6B45", lt2: "E7F1EB", accent1: "0E6B45", accent2: "DF6F1C", accent3: "5B7FD9",
  accent4: "A3A9A5", accent5: "5C6661", accent6: "8FBFA6", hlink: "0E6B45", folHlink: "5C6661" } };
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Plant Disease Recognition from Leaf Images";
pres.author = "Aniyar Baibossyn";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, GRID = THEME.colors.lt2;
const L = 0.6, W = 12.13; // left margin and content width, inches

const footer = [{ text: { text: "Plant Disease Recognition from Leaf Images", options: { x: L, y: 7.0, w: 8, h: 0.3, margin: 0, fontSize: 11, color: C.accent5, valign: "top" } } }];
const number = { x: 12.23, y: 7.0, w: 0.5, h: 0.3, margin: 0, align: "right", valign: "top", fontSize: 11, color: C.accent5 };
const ph = (name, type, x, y, w, h, o) => ({ placeholder: { options: { name, type, x, y, w, h, margin: 0, ...o }, text: "" } });
const titlePh = ph("title", "title", L, 0.45, W, 0.8, { fontSize: 36, bold: true, color: C.text1, align: "left", valign: "middle" });
pres.defineSlideMaster({ title: "Cover", background: { color: C.text2 }, objects: [
  ph("title", "title", L, 1.7, 6.6, 2.4, { fontSize: 44, bold: true, color: C.background1, align: "left", valign: "bottom" }),
  ph("body", "body", L, 4.35, 6.6, 1.5, { fontSize: 20, color: C.background2, align: "left", valign: "top" })] });
pres.defineSlideMaster({ title: "Title only", background: { color: C.background1 }, objects: [...footer, titlePh], slideNumber: number });
pres.defineSlideMaster({ title: "Chart and comment", background: { color: C.background1 }, objects: [...footer, titlePh,
  ph("body", "body", 8.75, 1.6, 3.98, 5.0, { fontSize: 18, color: C.text1, align: "left", valign: "top" })], slideNumber: number });
pres.defineSlideMaster({ title: "Closing", background: { color: C.text2 }, objects: [
  ph("title", "title", L, 0.6, W, 0.9, { fontSize: 36, bold: true, color: C.background1, align: "left", valign: "middle" })] });

let section = "";
const sec = (t) => { section = t; pres.addSection({ title: t }); };
const slide = (master, title, notes) => {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  return s;
};
const text = (s, t, x, y, w, h, o = {}) => s.addText(t, { isTextBox: true, x, y, w, h, margin: 0, fontSize: 18, color: C.text1, valign: "top", align: "left", ...o });
const card = (s, x, y, w, h, name, color = C.background2) => s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08, fill: { color }, line: { color, width: 0 }, objectName: name });
const img = (s, file, x, y, w, size, altText) => s.addImage({ path: path.join(__dirname, file), x, y, w, h: w * size[1] / size[0], altText });
const paras = (items, gap = 12) => items.flatMap((t, i) => (Array.isArray(t) ? t : [t]).map((r, k, arr) => {
  const run = typeof r === "string" ? { text: r, options: {} } : { text: r.b, options: { bold: true } };
  if (k === 0) run.options.paraSpaceAfter = gap;
  if (k === arr.length - 1 && i < items.length - 1) run.options.breakLine = true;
  return run;
}));
const axis = () => ({ catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  catAxisLabelFontSize: 14, valAxisLabelFontSize: 14, dataLabelFontSize: 14, legendFontSize: 14, catAxisLabelColor: C.text1, valAxisLabelColor: C.accent5,
  dataLabelColor: C.text1, legendColor: C.text1, valGridLine: { color: GRID, size: 1 }, catGridLine: { style: "none" }, valAxisLineShow: false });

// ---------------------------------------------------------------- Introduction
sec("Introduction");
{
  const s = slide("Cover", "Plant Disease Recognition from Leaf Images",
    "Good afternoon. My project is about recognising plant diseases from a photo of a leaf. The task looks solved on the standard benchmark. I wanted to know what happens when the photo is not taken in a laboratory.");
  s.addText([{ text: "From laboratory accuracy to field photos", options: { breakLine: true, paraSpaceAfter: 12 } },
    { text: "Aniyar Baibossyn", options: { bold: true, breakLine: true } }, { text: "CV 4. Computer Vision and Image Recognition", options: { breakLine: true } },
    { text: "Astana IT University, 2026" }], { placeholder: "body" });
  img(s, "assets/lab.png", 7.75, 0.75, 2.9, [1, 1], "Laboratory photo of a grape leaf with black rot");
  img(s, "assets/field.png", 9.85, 3.85, 2.9, [1, 1], "Field photo of a grape leaf with black rot");
}
{
  const s = slide("Title only", `${(100 * S[base][LAB]).toFixed(0)}% in the laboratory, ${(100 * S[base][ALL]).toFixed(0)}% in the field`,
    `This is the main result. The same EfficientNet-B0 recognises ${v(base, LAB)} percent of laboratory photos and ${v(base, ALL)} percent of field photos. Both pictures show the same disease, black rot of grape. In the rest of the talk I explain where the accuracy goes and how much of it can be recovered: better training gives ${v(bg, ALL)} percent, and labelled field photos raise the score on the official test set to ${few.pv.acc[4].toFixed(0)} percent.`);
  [["assets/lab.png", v(base, LAB), "PlantVillage: one leaf, plain background", C.accent1, "Grape black rot, laboratory photo"],
    ["assets/field.png", v(base, ALL), "PlantDoc: photos collected from the web", C.accent2, "Grape black rot, field photo"]].forEach(([f, x, t, c, alt], i) => {
    const x0 = L + i * 6.25;
    card(s, x0, 1.6, 5.88, 3.5, `Card ${i + 1}`);
    img(s, f, x0 + 0.3, 1.9, 2.9, [1, 1], alt);
    text(s, `${x}%`, x0 + 3.4, 2.2, 2.4, 1.0, { fontSize: 54, bold: true, color: c, valign: "middle" });
    text(s, t, x0 + 3.4, 3.4, 2.3, 1.3);
  });
  text(s, [{ text: "Better training on laboratory photos: ", options: {} }, { text: `${v(bg, ALL)}%`, options: { bold: true } }, { text: " in the field.", options: { breakLine: true } },
    { text: `With ${n(few.pv.n[4])} labelled field photos: ` }, { text: `${few.pv.acc[4].toFixed(1)}%`, options: { bold: true } }, { text: " on the official PlantDoc test set." }], L, 5.45, W, 1.1, { fontSize: 20, paraSpaceAfter: 8 });
}
{
  const s = slide("Title only", "What survives outside the laboratory?",
    "The research question has two parts: how well do laboratory models generalise, and what reduces the gap. I wrote four hypotheses before the experiments. H1 is about the order of models in the laboratory. H2 says that every model loses a lot in the field. H3 says that part of the laboratory accuracy comes from the background. H4 is about three remedies.");
  text(s, "How well do models trained on laboratory leaf images generalise to field photos, and which techniques reduce the gap?", L, 1.45, W, 0.9, { fontSize: 20 });
  [["H1", "In the laboratory: pretrained networks > CNN from scratch > linear models"], ["H2", "Every model loses a large part of its accuracy in the field"],
    ["H3", "Part of the laboratory accuracy comes from the background"], ["H4", "Augmentation, random backgrounds and a few field photos each reduce the gap"]].forEach(([k, t], i) => {
    const x = L + (i % 2) * 6.2, y = 2.65 + Math.floor(i / 2) * 2.05;
    card(s, x, y, 5.93, 1.8, `Hypothesis ${k}`);
    s.addText(k, { shape: pres.ShapeType.ellipse, x: x + 0.3, y: y + 0.45, w: 0.9, h: 0.9, margin: 0, fill: { color: C.text2 }, color: C.background1, bold: true, fontSize: 20, align: "center", valign: "middle", objectName: `Label ${k}` });
    text(s, t, x + 1.5, y + 0.2, 4.2, 1.4, { valign: "middle" });
  });
}

// ---------------------------------------------------------------- Data and method
sec("Data and method");
{
  const s = slide("Title only", "Two datasets share 27 classes",
    "PlantVillage is the laboratory set: about 54 thousand images, 38 classes. PlantDoc is the field set: about 2,500 photos from the web, and it covers 27 of the same classes. PlantVillage has several photos of the same leaf. In a random split 97 percent of test images share a leaf group with training, so I split by leaf.");
  img(s, "../results/figures/lab_field_samples.png", L, 1.5, 7.6, [1380, 532], "Six leaf diseases in laboratory photos (top) and field photos (bottom)");
  text(s, "Same six classes: laboratory (top), field (bottom)", L, 4.5, 7.6, 0.3, { fontSize: 12, color: C.accent5 });
  const cell = (t, o = {}) => ({ text: t, options: { fontSize: 16, color: C.text1, valign: "middle", border: [{ type: "none" }, { type: "none" }, { type: "solid", pt: 1, color: THEME.colors.lt2 }, { type: "none" }], ...o } });
  const hd = (t, o) => cell(t, { bold: true, fill: { color: C.background2 }, ...o });
  s.addTable([[hd(""), hd("PlantVillage", { align: "right" }), hd("PlantDoc", { align: "right" })],
    ...[["Images", n(e.plantvillage.images), n(e.plantdoc.images)], ["Classes", "38", "27"], ["Train", n(e.plantvillage.split.train), n(e.plantdoc.split.train)], ["Validation", n(e.plantvillage.split.val), "–"], ["Test", n(e.plantvillage.split.test), n(e.plantdoc.split.test)]]
      .map((r) => r.map((t, i) => cell(t, { align: i ? "right" : "left" })))], { x: 8.6, y: 1.5, w: 4.13, colW: [1.33, 1.5, 1.3], rowH: 0.5, objectName: "Dataset table" });
  card(s, L, 5.2, W, 1.35, "Split note");
  text(s, "97%", L + 0.35, 5.3, 1.9, 1.15, { fontSize: 44, bold: true, color: C.accent2, valign: "middle" });
  text(s, "of test images share a leaf group with training images in a random split. The results here use a split by leaf.", L + 2.35, 5.3, 9.4, 1.15, { fontSize: 20, valign: "middle" });
}
{
  const s = slide("Chart and comment", "Eight border pixels already reach 53%",
    `This is a check of the data, not a model for use. A random forest sees only eight pixels at the border of a laboratory image: four corners and four edge midpoints. It still reaches ${f1(b.eight_pixels.pv_test.acc)} percent. Eight pixels cannot describe a disease, so the background and the light carry information about the class. Noyan and co-authors reported 49 percent with a similar test. So a high score on PlantVillage alone is weak evidence.`);
  s.addChart(pres.ChartType.bar, [{ name: "Laboratory accuracy, %", labels: ["Always the largest class", "8 border pixels", "HOG + colour, logistic regression"], values: [b.majority, b.eight_pixels, b.logreg].map((m) => num(m.pv_test.acc)) }],
    { x: L, y: 1.5, w: 7.8, h: 5.2, barDir: "col", ...axis(), chartColors: [C.accent1], barGapWidthPct: 60, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 100, valAxisHidden: true, valGridLine: { style: "none" }, showLegend: false, showTitle: true, title: "Accuracy on PlantVillage test images, %", titleFontSize: 14, titleColor: C.accent5, titleFontFace: "+mn-lt", altText: "Bar chart of three simple baselines" });
  s.addText(paras(["The pixels are four corners and four edge midpoints.", "They cannot describe a disease. The background gives the class away.", "Consequence: test the models with the background or the leaf blacked out, and train with random backgrounds."]), { placeholder: "body" });
}
{
  const s = slide("Title only", "One protocol for 51 training runs",
    "All models use the same split files and one configuration file. I compare linear models, a CNN trained from scratch, EfficientNet-B0, ResNet-50 and the vision transformer DeiT-S. The main settings use three random seeds. Models that never saw PlantDoc are tested on all 2,558 field photos. Models fine-tuned on PlantDoc are tested only on its 236 official test images. These are two different scores, and the official test images are easier. Hyper-parameters were fixed before I saw test results; one control was added later.");
  const cols = [["Models", ["Linear models on HOG and colour", "CNN from scratch, 3 to 5 blocks", "EfficientNet-B0, ResNet-50", "Vision transformer DeiT-S"]],
    ["Training", ["ImageNet weights, 4 epochs", "AdamW, cosine learning rate", "Three augmentation levels", "Then 232 to 2,322 field photos"]],
    ["Testing", ["Laboratory: 7,960 images", "Field: all 2,558 PlantDoc images", "After field training: 236 official test images", "3 seeds for main settings, 95% bootstrap intervals"]]];
  cols.forEach(([h, items], i) => {
    const x = L + i * 4.14;
    card(s, x, 1.6, 3.85, 4.9, h);
    s.addText(String(i + 1), { shape: pres.ShapeType.ellipse, x: x + 0.3, y: 1.9, w: 0.65, h: 0.65, margin: 0, fill: { color: C.text2 }, color: C.background1, bold: true, fontSize: 18, align: "center", valign: "middle", objectName: `Step ${i + 1}` });
    text(s, h, x + 1.15, 1.9, 2.5, 0.65, { fontSize: 24, bold: true, valign: "middle" });
    text(s, paras(items, 14), x + 0.3, 2.95, 3.3, 3.4);
  });
}
{
  const s = slide("Title only", "The loss pushes only where the model is wrong",
    "The network gives a logit z for each class, softmax turns logits into probabilities p. The loss is cross-entropy with a smoothed target q. If we differentiate, the gradient for each logit is simply p minus q. So a confident correct answer gives almost no update, and mistakes dominate. This also explains the shortcut: if the background is enough to make p close to q, nothing forces the network to learn the disease. With background replacement the pixels outside the leaf become random noise, so they stop helping.");
  [["Cross-entropy with label smoothing", "assets/eq_loss.png", [1418, 338], 4.6, "q is the target: 0.9 for the true class, the other 0.1 spread over all 38 classes."],
    ["Gradient for each logit", "assets/eq_grad.png", [552, 156], 2.1, "Once the background makes p close to q, the gradient vanishes and nothing forces the network to learn the disease."],
    ["Random background", "assets/eq_bg.png", [1297, 136], 4.4, "m is the leaf mask, T a geometric transform, b random colour noise. The background no longer predicts the class."]].forEach(([h, f, size, w, t], i) => {
    const y = 1.5 + i * 1.8;
    card(s, L, y, W, 1.6, h);
    text(s, h, L + 0.3, y + 0.12, 5, 0.35, { fontSize: 16, bold: true, color: C.text2 });
    const hh = w * size[1] / size[0];
    img(s, f, L + 0.3, y + 0.5 + (1.05 - hh) / 2, w, size, `Equation: ${h}`);
    text(s, t, 6.2, y + 0.15, 6.2, 1.3, { valign: "middle" });
  });
}

// ---------------------------------------------------------------- Results
sec("Results");
{
  const rows = [["Logistic regression", b.logreg.pv_test.acc, b.logreg.pd_all.acc], ["CNN from scratch, 5 blocks", S.scratch_d5[LAB], S.scratch_d5[ALL]],
    ["EfficientNet-B0", S[base][LAB], S[base][ALL]], ["ResNet-50", S.ft_r50[LAB], S.ft_r50[ALL]], ["DeiT-S", S.ft_deit_s[LAB], S.ft_deit_s[ALL]]];
  const s = slide("Chart and comment", "Every model loses most of its accuracy",
    `Green bars are laboratory photos, orange bars are field photos. In the laboratory the networks are almost equal, around 98 to 99 percent. Even a CNN from scratch reaches ${v("scratch_d5", LAB)}. In the field they are very different: the scratch CNN falls to ${v("scratch_d5", ALL)} percent, the pretrained networks keep 17 to 21. So the benefit of ImageNet pretraining is almost invisible on PlantVillage, but clear in the field. Results other than EfficientNet-B0 have one seed.`);
  s.addChart(pres.ChartType.bar, [{ name: "Laboratory", labels: rows.map((r) => r[0]), values: rows.map((r) => num(r[1])) }, { name: "Field", labels: rows.map((r) => r[0]), values: rows.map((r) => num(r[2])) }],
    { x: L, y: 1.5, w: 7.8, h: 5.2, barDir: "col", ...axis(), chartColors: [C.accent1, C.accent2], barGapWidthPct: 50, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 110, valAxisHidden: true, valGridLine: { style: "none" }, showLegend: true, legendPos: "b", altText: "Laboratory and field accuracy of five models" });
  s.addText(paras(["Accuracy in %, basic augmentation, 2,558 field photos.", ["The laboratory no longer separates good models: ", { b: "98 to 99%" }, " for all fully trained networks shown."],
    ["The field does. ImageNet pretraining keeps ", { b: "17 to 21%" }, `, training from scratch only ${v("scratch_d5", ALL)}%.`]]), { placeholder: "body" });
}
{
  const s = slide("Chart and comment", "Models from the laboratory lean on the background",
    `Here I black out the background of laboratory test images and keep only the leaf. If the model used only the leaf, accuracy would stay the same. The basic model drops from ${v(base, LAB)} to ${v(base, LEAF)} percent. After training with random backgrounds it keeps ${v(bg, LEAF)}. Two cautions: the leaf-only result of the basic model varies a lot between the three seeds, and a black background is itself unusual for the network, so the drop overstates the effect a little.`);
  const rows = [["Basic augmentation", base], ["Strong augmentation", "ft_effb0_strong"], ["Random backgrounds", bg]];
  s.addChart(pres.ChartType.bar, [{ name: "Complete image", labels: rows.map((r) => r[0]), values: rows.map((r) => num(S[r[1]][LAB])) }, { name: "Leaf only", labels: rows.map((r) => r[0]), values: rows.map((r) => num(S[r[1]][LEAF])) }],
    { x: L, y: 1.5, w: 7.8, h: 5.2, barDir: "col", ...axis(), chartColors: [C.accent1, C.accent3], barGapWidthPct: 60, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 110, valAxisHidden: true, valGridLine: { style: "none" }, showLegend: true, legendPos: "b", altText: "Accuracy on complete and leaf-only laboratory images" });
  s.addText(paras(["EfficientNet-B0 on laboratory test images, accuracy in %.", ["Without the background the basic model loses ", { b: `${(100 * (S[base][LAB] - S[base][LEAF])).toFixed(0)} points` }, "."],
    ["Trained with random backgrounds, it loses only ", { b: `${(100 * (S[bg][LAB] - S[bg][LEAF])).toFixed(1)}` }, "."], `Caution: the basic model varies by ±${f1(S[base][LEAF + "_std"])} points between seeds, and a black background is itself unusual.`]), { placeholder: "body" });
}
{
  const s = slide("Title only", "Random backgrounds move attention to the leaf",
    `Grad-CAM shows which regions support the predicted class. I measured it on about 1,500 laboratory images where the leaf mask is known. With basic augmentation ${camMean(base)} percent of the map is inside the leaf, with random backgrounds ${camMean(bg)}. The leaf covers about 48 percent of the image. Look at the fifth column: both models look at the leaf and still call apple rust a grape disease. Looking at the right place is necessary, but not sufficient.`);
  img(s, "../results/figures/gradcam.png", L, 1.45, 8.75, [1613, 964], "Grad-CAM maps of two models on two laboratory and four field images");
  [[camMean(base), "of the map is inside the leaf, basic augmentation", C.accent5], [camMean(bg), "with random backgrounds", C.accent2]].forEach(([x, t, c], i) => {
    card(s, 9.65, 1.5 + i * 1.85, 3.08, 1.65, `Focus ${i + 1}`);
    text(s, `${x}%`, 9.9, 1.55 + i * 1.85, 2.7, 0.8, { fontSize: 36, bold: true, color: c, valign: "middle" });
    text(s, t, 9.9, 2.35 + i * 1.85, 2.7, 0.75, { fontSize: 14 });
  });
  text(s, "The leaf covers 48% of the image. Green titles are correct predictions, red are wrong.", 9.65, 5.35, 3.08, 1.2, { fontSize: 14, color: C.accent5 });
}
{
  const c = cmp(base, bg), steps = [base, "ft_effb0_strong", "ft_effb0_strong_zoom", bg];
  const s = slide("Chart and comment", `Better training adds ${c.diff.toFixed(1)} points without field labels`,
    `Now the remedies that need no field labels. Strong augmentation adds ${cmp(steps[0], steps[1]).diff.toFixed(1)} points, a wider zoom range ${cmp(steps[1], steps[2]).diff.toFixed(1)}, and random backgrounds ${cmp(steps[2], steps[3]).diff.toFixed(1)}. The zoom step is a control experiment. Background replacement also changed the scale, and without the control I would have credited all seven points to the backgrounds. In each step all three seeds are above the seeds of the previous step. ResNet-50 and DeiT-S also improve and end at ${v("ft_r50_strong_bg", ALL)} and ${v("ft_deit_s_strong_bg", ALL)} percent, so the recipe matters more than the architecture.`);
  s.addChart(pres.ChartType.bar, [{ name: "Field accuracy, %", labels: ["Basic", "+ strong augmentation", "+ wide zoom", "+ random backgrounds"], values: steps.map((k) => num(S[k][ALL])) }],
    { x: L, y: 1.5, w: 7.8, h: 5.2, barDir: "col", ...axis(), chartColors: [C.accent2], barGapWidthPct: 60, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 35, valAxisHidden: true, valGridLine: { style: "none" }, showLegend: false, showTitle: true, title: "EfficientNet-B0, accuracy on 2,558 field photos, %", titleFontSize: 14, titleColor: C.accent5, titleFontFace: "+mn-lt", altText: "Field accuracy after each training change" });
  s.addText(paras([["Total ", { b: `+${c.diff.toFixed(1)}` }, ` points, 95% interval ${c.ci[0].toFixed(1)} to ${c.ci[1].toFixed(1)}, mean of 3 seeds.`],
    ["The zoom control matters: ", { b: `${cmp(steps[1], steps[2]).diff.toFixed(1)}` }, ` of the last ${(cmp(steps[1], steps[2]).diff + cmp(steps[2], steps[3]).diff).toFixed(1)} points come from scale, not from backgrounds.`],
    `Other networks end close: ResNet-50 ${v("ft_r50_strong_bg", ALL)}%, DeiT-S ${v("ft_deit_s_strong_bg", ALL)}% (one seed each).`]), { placeholder: "body" });
}
{
  const s = slide("Chart and comment", "Field photos help more after laboratory training",
    `The third remedy uses labelled field photos. The green line starts from my best laboratory model, the blue line from plain ImageNet weights. With ${few.pv.n[1]} photos, about nine per class, the laboratory start gives ${few.pv.acc[1].toFixed(1)} percent, and the ImageNet start ${few.imagenet.acc[0].toFixed(1)}. With all photos the lines come closer: ${few.pv.acc[4].toFixed(1)} against ${few.imagenet.acc[3].toFixed(1)}. There is a price: laboratory accuracy falls from ${v(bg, LAB)} to ${v("few_from_pv_f100", LAB)} percent, mainly on classes that PlantDoc does not contain. This chart uses the 236 official test images, so it starts at ${few.pv.acc[0].toFixed(1)}, not at ${v(bg, ALL)}.`);
  const xs = few.pv.n, at = (d) => xs.map((q) => { const i = d.n.indexOf(q); return i < 0 ? null : +d.acc[i].toFixed(1); });
  s.addChart(pres.ChartType.scatter, [{ name: "Field photos", values: xs }, { name: "Start: laboratory model", values: at(few.pv) }, { name: "Start: ImageNet", values: at(few.imagenet) }],
    { x: L, y: 1.5, w: 7.8, h: 5.2, ...axis(), chartColors: [C.accent1, C.accent3], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 9, valAxisMinVal: 0, valAxisMaxVal: 80, valAxisMajorUnit: 20, catAxisMinVal: 0, catAxisMaxVal: 2500, catAxisMajorUnit: 500, showLegend: true, legendPos: "t",
      showCatAxisTitle: true, catAxisTitle: "Labelled field photos used for training", catAxisTitleFontSize: 14, catAxisTitleColor: C.accent5, catAxisTitleFontFace: "+mn-lt", showValAxisTitle: true, valAxisTitle: "Accuracy on 236 test photos, %", valAxisTitleFontSize: 14, valAxisTitleColor: C.accent5, valAxisTitleFontFace: "+mn-lt", altText: "Accuracy by number of field photos for two starting points" });
  s.addText(paras([[{ b: `${few.pv.n[1]} photos` }, `: ${few.pv.acc[1].toFixed(1)}% from the laboratory model, ${few.imagenet.acc[0].toFixed(1)}% from ImageNet.`],
    [{ b: `${n(few.pv.n[4])} photos` }, `: ${few.pv.acc[4].toFixed(1)}% against ${few.imagenet.acc[3].toFixed(1)}%.`],
    ["The price is forgetting: laboratory accuracy falls from ", { b: `${v(bg, LAB)} to ${v("few_from_pv_f100", LAB)}%` }, "."]]), { placeholder: "body" });
}
{
  const s = slide("Title only", "In the field the model often misses the crop itself",
    `What do the errors look like? The best EfficientNet-B0 names even the right crop in only ${f1(co[bg].crop)} percent of field photos. ${f1(X[bg].predicted_leaf_scorch)} percent of field photos are called strawberry leaf scorch, a class that does not exist in PlantDoc. And healthy leaves look sick to the model: only ${f1(X[bg].recall["Tomato: healthy"])} percent of healthy tomato photos are recognised. After training on field photos the crop is right in ${f1(co.few_from_pv_f100.crop)} percent of the official test images.`);
  [[f1(co[bg].crop), "of field photos get the right crop"], [f1(X[bg].predicted_leaf_scorch), "are called strawberry leaf scorch, a class that PlantDoc does not contain"], [f1(X[bg].recall["Tomato: healthy"]), "of healthy tomato photos are recognised as healthy"]].forEach(([x, t], i) => {
    const xx = L + i * 4.14;
    card(s, xx, 1.6, 3.85, 3.1, `Error ${i + 1}`);
    text(s, `${x}%`, xx + 0.3, 1.8, 3.3, 1.1, { fontSize: 54, bold: true, color: C.accent2, valign: "middle" });
    text(s, t, xx + 0.3, 3.05, 3.3, 1.4);
  });
  text(s, [{ text: "EfficientNet-B0 with random backgrounds, 2,558 field photos, mean of 3 seeds.", options: { breakLine: true, color: C.accent5, fontSize: 14, paraSpaceAfter: 14 } },
    { text: "After training on all field photos the crop is right in " }, { text: `${f1(co.few_from_pv_f100.crop)}%`, options: { bold: true } }, { text: " of the 236 official test images." }], L, 5.0, W, 1.4, { fontSize: 20 });
}

// ---------------------------------------------------------------- Conclusion
sec("Conclusion");
{
  const s = slide("Title only", "Three hypotheses hold, H1 only mostly",
    `H1 is mostly supported. Fine-tuned EfficientNet-B0 is the best of the three groups, but the five-block CNN from scratch is on a par with ResNet-50. H2, H3 and H4 are supported. The main limits: PlantDoc comes from the web and is noisy, the official test set has only 236 images, and several models were trained with one seed. I also want to mention an error I found: my first augmentation code sheared some leaves. I fixed it and repeated the whole series, and all numbers here are from the corrected runs.`);
  const rows = [["H1", "Pretrained > scratch > linear in the laboratory", "Mostly", `${v(base, LAB)} > ${v("scratch_d4", LAB)} > ${f1(b.logreg.pv_test.acc)}%, but a 5-block CNN matches ResNet-50`],
    ["H2", "Large loss in the field", "Yes", "74 to 91 points for all networks, basic augmentation"], ["H3", "Accuracy partly from the background", "Yes", `8 pixels give ${f1(b.eight_pixels.pv_test.acc)}%; leaf only costs ${(100 * (S[base][LAB] - S[base][LEAF])).toFixed(0)} points`],
    ["H4", "Three remedies reduce the gap", "Yes", `+${cmp(base, "ft_effb0_strong").diff.toFixed(1)} augmentation, +${cmp("ft_effb0_strong_zoom", bg).diff.toFixed(1)} backgrounds, +${cmp(bg, "few_from_pv_f10").diff.toFixed(1)} with ${few.pv.n[1]} photos (official test)`]];
  const cell = (t, o = {}) => ({ text: t, options: { fontSize: 16, color: C.text1, valign: "middle", border: [{ type: "none" }, { type: "none" }, { type: "solid", pt: 1, color: THEME.colors.lt2 }, { type: "none" }], ...o } });
  s.addTable([["", "Hypothesis", "Holds?", "Evidence"].map((t) => cell(t, { bold: true, fill: { color: C.background2 } })),
    ...rows.map((r) => r.map((t, i) => cell(t, i === 0 || i === 2 ? { bold: true, color: C.text2 } : {})))], { x: L, y: 1.5, w: W, colW: [0.8, 4.6, 1.2, 5.53], rowH: 0.58, objectName: "Hypotheses" });
  text(s, "Limits", L, 4.85, 3, 0.4, { fontSize: 20, bold: true });
  text(s, ["PlantDoc comes from the web: label noise, some studio and stock photos", "The official field test set has only 236 images", "ResNet-50, DeiT-S and the scratch CNNs have one seed; no tuning per model"].map((t, i, r) => ({ text: t, options: { bullet: true, breakLine: i < r.length - 1, paraSpaceAfter: 6 } })), L, 5.3, W, 1.4, { fontSize: 16 });
}
{
  const s = slide("Closing", "Test a model where it will be used",
    "To conclude. First, 99 percent on PlantVillage says little about the field. Second, random backgrounds and strong augmentation are cheap and should be used. Third, collect labelled photos in the real conditions, even a few per class. The next step is training on laboratory and field photos together, so that the model does not forget. Thank you. I am ready for your questions, and I can show a short demo.");
  [["1", `${(100 * S[base][LAB]).toFixed(0)}% on PlantVillage says little about the field`, `The same model reaches ${v(base, ALL)}% on field photos.`],
    ["2", "Use strong augmentation and random backgrounds", `They add ${cmp(base, bg).diff.toFixed(1)} points and need no field labels.`],
    ["3", "Collect labelled photos in real conditions", `${few.pv.n[1]} photos add ${cmp(bg, "few_from_pv_f10").diff.toFixed(1)} points on the official test set.`]].forEach(([k, h, t], i) => {
    const y = 1.85 + i * 1.3;
    s.addText(k, { shape: pres.ShapeType.ellipse, x: L, y: y + 0.05, w: 0.8, h: 0.8, margin: 0, fill: { color: C.background1 }, color: C.text2, bold: true, fontSize: 24, align: "center", valign: "middle", objectName: `Point ${k}` });
    text(s, [{ text: h, options: { bold: true, fontSize: 24, breakLine: true } }, { text: t, options: { fontSize: 18 } }], L + 1.15, y, 10.9, 1.0, { color: C.background1 });
  });
  text(s, [{ text: "Next step: ", options: { bold: true } }, { text: "train on laboratory and field photos together, so the model does not forget the laboratory classes." }], L, 5.95, W, 0.7, { fontSize: 18, color: C.background2 });
}

(async () => {
  const out = path.join(__dirname, "plant_disease_slides.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("written", path.basename(out), fs.statSync(out).size);
})();
