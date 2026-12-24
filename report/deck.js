// Shared theme, layouts and helpers for both slide decks (pptxgenjs).
//   PPTX_SKILL_SCRIPTS must point to the folder that holds apply_theme.js
const path = require("path"), fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(path.join(process.env.PPTX_SKILL_SCRIPTS, "apply_theme.js"));

module.exports = function createDeck(title, footerText) {
const THEME = { name: "Leaf", headFontFace: "Calibri", bodyFontFace: "Calibri", colors: {
  dk1: "1C2420", lt1: "FFFFFF", dk2: "0E6B45", lt2: "E7F1EB", accent1: "0E6B45", accent2: "DF6F1C", accent3: "5B7FD9",
  accent4: "A3A9A5", accent5: "5C6661", accent6: "8FBFA6", hlink: "0E6B45", folHlink: "5C6661" } };
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = title;
pres.author = "Aniyar Baibossyn";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, GRID = THEME.colors.lt2;
const L = 0.6, W = 12.13; // left margin and content width, inches

const footer = [{ text: { text: footerText, options: { x: L, y: 7.0, w: 8, h: 0.3, margin: 0, fontSize: 11, color: C.accent5, valign: "top" } } }];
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
// Table cell with a thin rule below; `hd` is a header cell.
const cell = (t, o = {}) => ({ text: t, options: { fontSize: 16, color: C.text1, valign: "middle", border: [{ type: "none" }, { type: "none" }, { type: "solid", pt: 1, color: THEME.colors.lt2 }, { type: "none" }], ...o } });
const hd = (t, o) => cell(t, { bold: true, fill: { color: C.background2 }, ...o });
async function write(name) {
  const out = path.join(__dirname, name);
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("written", name, fs.statSync(out).size);
}
return { pres, C, THEME, L, W, sec, slide, text, card, img, paras, axis, cell, hd, write };
};
