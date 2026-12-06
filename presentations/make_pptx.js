// Render deck-spec.json into talk.pptx with pptxgenjs as a structured deck (theme, layouts, sections).
// The spec is the single description of every slide; this file adds only theme, layouts and sections.
// Usage: node make_pptx.js [spec.json] [out.pptx]
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const SKILL = process.env.PPTX_SKILL || "";
const { applyTheme } = require(path.join(SKILL, "scripts/apply_theme.js"));

const here = __dirname;
const spec = JSON.parse(fs.readFileSync(process.argv[2] || path.join(here, "deck-spec.json"), "utf8"));
const out = process.argv[3] || path.join(here, "talk.pptx");
const THEME = {
  name: "ODE-FFN talk", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1E2329", lt1: "FFFFFF", dk2: "363E47", lt2: "EEF3F7", accent1: "2D6492", accent2: "007E78",
            accent3: "B55B21", accent4: "363E47", accent5: "CADCFC", accent6: "E8A87C", hlink: "2D6492", folHlink: "007E78" },
};
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.title = spec.slides[0].title;
pres.author = "Zhizhe Zhang";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const SCHEME = { "1E2329": C.text1, "363E47": C.text2, FFFFFF: C.background1, EEF3F7: C.background2,
                 "2D6492": C.accent1, "007E78": C.accent2, B55B21: C.accent3, CADCFC: C.accent5, E8A87C: C.accent6 };
const col = (hex) => SCHEME[hex] || hex;

// Layouts: the title placeholder carries position, font and color; slide numbers sit on the layout.
const number = (color) => ({ x: 8.9, y: 5.2, w: 0.6, h: 0.25, fontSize: 11, color, align: "right", margin: 0 });
pres.defineSlideMaster({ title: "CONTENT", background: { color: C.background1 }, slideNumber: number(C.text2),
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.56, w: 9.0, h: 0.5, fontSize: 28,
    bold: true, color: C.text1, valign: "top", margin: 0, fontFace: "+mj-lt" }, text: "" } }] });
const specialLayouts = {
  title: { name: "COVER", y: 1.35, h: 1.4, size: 40 },
  conclusion: { name: "CLOSING", y: 0.55, h: 1.0, size: 28 },
};
for (const [id, layout] of Object.entries(specialLayouts)) {
  const dark = spec.slides.find(slide => slide.id === id)?.layout === "dark";
  pres.defineSlideMaster({ title: layout.name, background: { color: dark ? C.text1 : C.background1 },
    ...(id === "conclusion" ? { slideNumber: number(dark ? C.accent5 : C.text2) } : {}),
    objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.5, y: layout.y, w: 9.0, h: layout.h,
      fontSize: layout.size, bold: true, color: dark ? C.background1 : C.text1, valign: "top", margin: 0,
      fontFace: "+mj-lt" }, text: "" } }] });
}

const PT = 72;
function runs(e) {
  const out = [];
  e.runs.forEach((para, i) => {
    para.forEach((r, j) => {
      const o = { bold: r.bold ?? e.bold, color: col(r.color || e.color) };
      if (r.size) o.fontSize = r.size;
      if (j === 0 && e.bullets) o.bullet = { code: "25A0", indent: 18 };
      if (j === para.length - 1 && i < e.runs.length - 1) o.breakLine = true;
      out.push({ text: r.text, options: o });
    });
  });
  return out;
}
function addText(slide, e, i) {
  const opts = { x: e.x, y: e.y, w: e.w, h: e.h, fontSize: e.size, align: e.align, valign: e.valign || "top",
    margin: (e.pad || 0) * PT, paraSpaceAfter: e.space_after || 0, lineSpacingMultiple: 1.0, isTextBox: true,
    objectName: `${e.role || e.type}-${i}`, fit: "none" };
  if (e.char_spacing) opts.charSpacing = e.char_spacing;
  if (e.type === "round_rect") {
    Object.assign(opts, { shape: pres.shapes.ROUNDED_RECTANGLE, fill: { color: col(e.fill) }, rectRadius: 0.08,
                          line: { type: "none" } });
    delete opts.isTextBox;
  }
  slide.addText(runs(e), opts);
}
function addTable(slide, e, i) {
  const rows = e.rows.map((row, r) => row.map((cell, c) => {
    const st = e.styles[`${r},${c}`] || {};
    const head = e.header && r === 0;
    const line = head ? { pt: 1, color: "1E2329" } : { pt: 0.5, color: "C9D2DA" };
    return { text: cell, options: { bold: st.bold ?? head, color: col(st.color || (head ? "363E47" : "1E2329")),
      align: e.col_align[c], border: [{ type: "none" }, { type: "none" }, line, { type: "none" }] } };
  }));
  slide.addTable(rows, { x: e.x, y: e.y, w: e.w, colW: e.col_widths, rowH: e.row_heights, fontSize: e.size,
    margin: [0.04 * PT, 0.07 * PT, 0.04 * PT, 0.07 * PT], valign: "top", objectName: `table-${i}` });
}

let section = null;
for (const s of spec.slides) {
  if (s.section !== section) { pres.addSection({ title: s.section }); section = s.section; }
  const master = specialLayouts[s.id]?.name || "CONTENT";
  const slide = pres.addSlide({ masterName: master, sectionTitle: s.section });
  s.elements.forEach((e, i) => {
    if (e.role === "title") {
      slide.addText(e.runs.map((p, k) => ({ text: p.map((r) => r.text).join(""),
        options: k < e.runs.length - 1 ? { breakLine: true } : {} })), { placeholder: "title" });
    } else if (e.type === "text" || e.type === "round_rect") addText(slide, e, i);
    else if (e.type === "image") slide.addImage({ path: path.join(here, e.path), x: e.x, y: e.y, w: e.w, h: e.h,
      altText: path.basename(e.path, ".png"), objectName: `image-${i}` });
    else if (e.type === "table") addTable(slide, e, i);
    else throw new Error(`unknown element type ${e.type}`);
  });
  if (s.notes) slide.addNotes(s.notes);
}
(async () => {
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log(`wrote ${path.basename(out)}: ${spec.slides.length} slides`);
})();
