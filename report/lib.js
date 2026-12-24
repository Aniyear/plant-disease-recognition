// Shared docx-js helpers for all course reports (A4, one style for every document).
const fs = require("fs");
const path = require("path");
const D = require("docx");

const ROOT = path.join(__dirname, "..");
const FONT = "Calibri", GREEN = "0E6B45", MUTED = "5C6661", WIDTH = 9356; // text width, DXA
const read = (f) => JSON.parse(fs.readFileSync(path.join(ROOT, f), "utf8"));

// results/summary.csv -> summary().run["metric"]
function summary() {
  const [head, ...rows] = fs.readFileSync(path.join(ROOT, "results/summary.csv"), "utf8").trim().split(/\r?\n/).map((l) => l.split(","));
  return Object.fromEntries(rows.map((r) => [r[0], Object.fromEntries(r.slice(1).map((v, i) => [head[i + 1], v === "" ? null : +v]))]));
}

// "**bold**" and "_italic_" inside a string become runs.
function runs(text, base = {}) {
  return text.split(/(\*\*[^*]+\*\*|__[^_]+__)/).filter(Boolean).map((t) =>
    t.startsWith("**") ? new D.TextRun({ ...base, text: t.slice(2, -2), bold: true })
      : t.startsWith("__") ? new D.TextRun({ ...base, text: t.slice(2, -2), italics: true })
        : new D.TextRun({ ...base, text: t }));
}
const p = (t, o = {}) => new D.Paragraph({ children: runs(t), spacing: { after: 120, line: 271 }, ...o });
const h1 = (t) => new D.Paragraph({ text: t, heading: D.HeadingLevel.HEADING_1 });
const h2 = (t) => new D.Paragraph({ text: t, heading: D.HeadingLevel.HEADING_2 });
const list = (ref) => (items) => items.map((t) => new D.Paragraph({
  children: runs(t), numbering: { reference: ref, level: 0 }, spacing: { after: 70, line: 264 } }));
const bullets = list("bullets");
const refs = list("refs");

let nFig = 0, nTab = 0, nEq = 0;
const caption = (t, keepNext) => new D.Paragraph({
  children: runs(t, { size: 19, color: MUTED }), keepNext,
  spacing: { before: keepNext ? 160 : 60, after: keepNext ? 80 : 200 } });

function figure(file, text, widthPx, alt) {
  const buf = fs.readFileSync(path.join(ROOT, "results/figures", file));
  const [w, h] = [buf.readUInt32BE(16), buf.readUInt32BE(20)];
  return [new D.Paragraph({ keepNext: true, spacing: { before: 120 }, alignment: D.AlignmentType.CENTER,
    children: [new D.ImageRun({ type: "png", data: buf, altText: { title: file, description: alt || text, name: file },
      transformation: { width: widthPx, height: Math.round(widthPx * h / w) } })] }),
  caption(`**Figure ${++nFig}.** ${text}`)];
}

// widths are relative; `right` lists the right-aligned column numbers.
function table(text, head, rows, widths, { right = [], size = 19 } = {}) {
  const sum = widths.reduce((a, b) => a + b, 0);
  const w = widths.map((x) => Math.round((x / sum) * WIDTH));
  w[w.length - 1] += WIDTH - w.reduce((a, b) => a + b, 0);
  const line = { style: D.BorderStyle.SINGLE, size: 4, color: "D5DAD7" };
  const none = { style: D.BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const keep = rows.length < 14; // short tables stay on one page
  const cell = (t, i, isHead, last) => new D.TableCell({
    width: { size: w[i], type: D.WidthType.DXA }, margins: { top: 50, bottom: 50, left: 90, right: 90 },
    verticalAlign: D.VerticalAlign.CENTER, borders: { top: line, bottom: line, left: none, right: none },
    shading: isHead ? { type: D.ShadingType.CLEAR, fill: "E7F1EB", color: "auto" } : undefined,
    children: [new D.Paragraph({ keepNext: keep && !last, alignment: right.includes(i) ? D.AlignmentType.RIGHT : D.AlignmentType.LEFT,
      children: runs(String(t), { size, bold: isHead || undefined }) })] });
  return [caption(`**Table ${++nTab}.** ${text}`, true),
    new D.Table({ width: { size: WIDTH, type: D.WidthType.DXA }, columnWidths: w,
      rows: [new D.TableRow({ tableHeader: true, cantSplit: true, children: head.map((t, i) => cell(t, i, true)) }),
        ...rows.map((r, k) => new D.TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false, k === rows.length - 1)) }))] }),
    new D.Paragraph({ children: [new D.TextRun({ text: "", size: 2 })], spacing: { after: 120, line: 20, lineRule: "exact" } })];
}

// Code listing: one shaded paragraph per line, kept together.
const code = (text) => text.split("\n").map((t, i, a) => new D.Paragraph({
  keepNext: i < a.length - 1, keepLines: true, shading: { type: D.ShadingType.CLEAR, fill: "F3F6F4", color: "auto" },
  spacing: { before: 0, after: i === a.length - 1 ? 160 : 0, line: 240 },
  children: [new D.TextRun({ text: t || " ", font: "Consolas", size: 17 })] }));

// Equations: E(...parts) with a number on the right.
const r = (t) => new D.MathRun(t);
const arr = (x) => (Array.isArray(x) ? x : [x]).map((y) => (typeof y === "string" ? r(y) : y));
const M = {
  r, frac: (a, b) => new D.MathFraction({ numerator: arr(a), denominator: arr(b) }),
  sub: (a, b) => new D.MathSubScript({ children: arr(a), subScript: arr(b) }),
  sup: (a, b) => new D.MathSuperScript({ children: arr(a), superScript: arr(b) }),
  subsup: (a, b, c) => new D.MathSubSuperScript({ children: arr(a), subScript: arr(b), superScript: arr(c) }),
  sum: (body, lo, hi) => new D.MathSum({ children: arr(body), subScript: arr(lo), superScript: hi ? arr(hi) : undefined }),
  sqrt: (a) => new D.MathRadical({ children: arr(a) }),
};
const eq = (...parts) => new D.Paragraph({
  spacing: { before: 80, after: 160 },
  tabStops: [{ type: D.TabStopType.CENTER, position: WIDTH / 2 }, { type: D.TabStopType.RIGHT, position: WIDTH }],
  children: [new D.TextRun({ children: [new D.Tab()] }), new D.Math({ children: arr(parts) }),
    new D.TextRun({ children: [new D.Tab(), `(${++nEq})`] })] });

function titleBlock(kicker, title, lines) {
  return [
    new D.Paragraph({ children: [new D.TextRun({ text: kicker, color: MUTED, size: 21 })], spacing: { after: 60 } }),
    new D.Paragraph({ text: title, heading: D.HeadingLevel.TITLE }),
    ...lines.map((t, i) => new D.Paragraph({ children: runs(t, { size: 21 }),
      spacing: { after: i === lines.length - 1 ? 240 : 30 } }))];
}

async function save(name, footer, children) {
  const heading = (size, before, after, color = GREEN) => ({
    run: { font: FONT, size, bold: true, color }, paragraph: { spacing: { before, after }, keepNext: true } });
  const doc = new D.Document({
    creator: "Aniyar Baibossyn", title: footer, description: footer,
    styles: { default: { document: { run: { font: FONT, size: 22 } }, title: heading(40, 0, 160, "1C2420"),
      heading1: heading(30, 300, 120), heading2: heading(24, 200, 80, "1C2420") } },
    numbering: { config: [
      { reference: "bullets", levels: [{ level: 0, format: D.LevelFormat.BULLET, text: "•", alignment: D.AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 460, hanging: 260 } } } }] },
      { reference: "refs", levels: [{ level: 0, format: D.LevelFormat.DECIMAL, text: "[%1]", alignment: D.AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 560, hanging: 560 } } } }] }] },
    sections: [{ properties: { page: { size: { width: 11906, height: 16838 },
      margin: { top: 1275, bottom: 1275, left: 1275, right: 1275 } } },
    footers: { default: new D.Footer({ children: [new D.Paragraph({
      tabStops: [{ type: D.TabStopType.RIGHT, position: WIDTH }],
      children: [new D.TextRun({ text: footer, size: 18, color: MUTED }),
        new D.TextRun({ children: [new D.Tab(), D.PageNumber.CURRENT], size: 18, color: MUTED })] })] }) },
    children: children.flat() }] });
  fs.writeFileSync(path.join(__dirname, name), await D.Packer.toBuffer(doc));
  console.log("written", name);
}

module.exports = { p, h1, h2, bullets, refs, figure, table, code, eq, M, titleBlock, save, read, summary };
