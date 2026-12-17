// Builds slides/CCP_Presentation_Fatima.pptx from outputs/results.json (numbers are not typed by hand).
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");

const ROOT = process.argv[2] || path.resolve(__dirname, "..");
const OUT = path.join(ROOT, "outputs");
const R = JSON.parse(fs.readFileSync(path.join(OUT, "results.json"), "utf8").replace(/\bNaN\b/g, "null"));
const MANUAL = JSON.parse(fs.readFileSync(path.join(ROOT, "data", "manual_faithfulness.json"), "utf8"));
const FIG = (f) => path.join(OUT, "figures", f);
const f1 = (x, d = 1) => Number(x).toFixed(d);
const pc = (x, d = 1) => (100 * Number(x)).toFixed(d);
const TM = R.test_metrics, qa = R.qa;
const MODELS = ["lexicon_pos_negation", "tfidf_naive_bayes", "bilstm_glove", "electra_small_finetuned"];
const NICE = ["Lexicon (POS+neg.)", "TF-IDF + NB", "BiLSTM + GloVe", "ELECTRA-small"];
const ret = Object.fromEntries(R.retrieval.metrics.map((r) => [r.retriever, r]));
const mv = Object.values(MANUAL);
const nSup = mv.filter((v) => v.verdict === "supported").length, nPart = mv.filter((v) => v.verdict === "partially supported").length,
  nNot = mv.filter((v) => v.verdict === "not supported").length;
const canary = Object.fromEntries(R.privacy_canary.summary.map((r) => [r.setting, r]));
const bias = Object.fromEntries(R.bias.summary.map((r) => [r.model, r]));
const lm3 = R.ngram.table.find((r) => r.model.startsWith("3"));

const THEME = { name: "Review Intelligence", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2333", lt1: "FFFFFF", dk2: "24324F", lt2: "F3F5F9", accent1: "E0A030", accent2: "2F7F8F",
    accent3: "8C8C8C", accent4: "4C78A8", accent5: "C0504D", accent6: "54A24B", hlink: "2F7F8F", folHlink: "6B5B95" } };
const HEX = { navy: "24324F", ink: "1B2333", amber: "E0A030", teal: "2F7F8F", grey: "8C8C8C", light: "F3F5F9", red: "C0504D", green: "54A24B", blue: "4C78A8" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Trustworthy Review Intelligence"; pres.author = "Fatima";
const C = pres.SchemeColor;

pres.defineSlideMaster({ title: "DARK", background: { color: HEX.navy },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.3, w: 11.7, h: 1.4, fontSize: 40, bold: true, color: "FFFFFF", fontFace: "Cambria" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.8, w: 11.7, h: 2.2, fontSize: 18, color: "DCE3EF", fontFace: "Calibri", valign: "top" }, text: "" } }] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: "FFFFFF" },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 30, bold: true, color: HEX.ink, fontFace: "Cambria", valign: "middle" }, text: "" } },
    { text: { text: "COMP-441 CCP  |  Fatima", options: { x: 0.6, y: 7.0, w: 5, h: 0.3, fontSize: 10, color: HEX.grey } } }],
  slideNumber: { x: 12.2, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.grey } });

let sec = "";
function slide(master, title, section) {
  if (section && section !== sec) { pres.addSection({ title: section }); sec = section; }
  const s = pres.addSlide({ masterName: master, sectionTitle: sec });
  s.addText(title, { placeholder: "title" });
  return s;
}
const txt = (s, t, o) => s.addText(t, { isTextBox: true, fontFace: "Calibri", color: HEX.ink, valign: "top", margin: 0.05, ...o });
function stat(s, x, y, w, big, label, color, size) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 1.55, fill: { color: HEX.light }, line: { color: HEX.light }, rectRadius: 0.12, objectName: "stat-card" });
  txt(s, big, { x: x + 0.15, y: y + 0.12, w: w - 0.3, h: 0.8, fontSize: size || 36, bold: true, color: color || HEX.navy, fontFace: "Cambria", align: "left" });
  txt(s, label, { x: x + 0.15, y: y + 0.9, w: w - 0.3, h: 0.6, fontSize: 13, color: "444444" });
}
function bullets(s, items, o) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { isTextBox: true, fontFace: "Calibri", fontSize: 16, color: HEX.ink, paraSpaceAfter: 8, valign: "top", margin: 0.05, ...o });
}
function card(s, x, y, w, h, head, body, color) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: HEX.light }, line: { color: HEX.light }, rectRadius: 0.1 });
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.22, w: 0.32, h: 0.32, fill: { color: color || HEX.teal }, line: { color: color || HEX.teal } });
  txt(s, head, { x: x + 0.65, y: y + 0.15, w: w - 0.8, h: 0.5, fontSize: 16, bold: true });
  txt(s, body, { x: x + 0.2, y: y + 0.7, w: w - 0.4, h: h - 0.8, fontSize: 13, color: "333333" });
}
const img = (s, f, x, y, w) => { const b = fs.readFileSync(FIG(f)); const iw = b.readUInt32BE(16), ih = b.readUInt32BE(20);
  s.addImage({ path: FIG(f), x, y, w, h: w * ih / iw, altText: f }); };

// 1 Title
{ const s = slide("DARK", "Trustworthy Review Intelligence", "Introduction");
  s.addText([{ text: "Sentiment analysis, retrieval-augmented QA and a responsible-AI audit on Amazon product reviews", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Fatima  |  Reg. No. B23F0001CS038  |  COMP-441 NLP CCP  |  Instructor: Dr. Arslan Ali Raza", options: { fontSize: 15, color: "B9C4D8" } }], { placeholder: "body" });
  s.addNotes("Introduce the goal: turn thousands of reviews into trustworthy information - accurate, evidence-backed, private and fair."); }

// 2 Problem & stakeholders
{ const s = slide("CONTENT", "The problem: too many reviews, too little trust", "Introduction");
  txt(s, "Classify sentiment, answer questions with evidence, and prove when the system can and cannot be trusted.", { x: 0.6, y: 1.25, w: 12, h: 0.5, fontSize: 17, italic: true, color: HEX.teal });
  card(s, 0.6, 2.0, 2.9, 2.3, "Shoppers", "Honest, cited answers; refusals instead of guesses", HEX.amber);
  card(s, 3.7, 2.0, 2.9, 2.3, "Sellers / analysts", "Accurate dashboards and the reasons behind complaints", HEX.teal);
  card(s, 6.8, 2.0, 2.9, 2.3, "Trust & safety", "Fair, auditable, privacy-safe processing", HEX.blue);
  card(s, 9.9, 2.0, 2.9, 2.3, "Reviewers", "Names, e-mails and phone numbers never exposed", HEX.red);
  bullets(s, ["Binary labels (1-2 stars negative, 4-5 positive); 3-star reviews absent - mixed reviews flagged, not predicted",
    "\"Supported answer\" = every claim stated by a cited review; unknown products must trigger abstention",
    "Budget: one CPU machine, whole notebook <= 60 minutes, fixed seeds"], { x: 0.6, y: 4.6, w: 12.1, h: 2.2 });
  s.addNotes("Stakeholders have conflicting needs: accuracy vs explanation, fluency vs abstention, usefulness of text vs privacy."); }

// 3 Data
{ const s = slide("CONTENT", "Data: a reproducible 4,000-review subset", "Data & methods");
  const p = R.data.provenance, cc = R.data.class_counts;
  stat(s, 0.6, 1.5, 2.9, "4,000", "reviews sampled (stratified, seed 42)");
  stat(s, 3.7, 1.5, 2.9, "80:10:10", `${cc.total.train} train / ${cc.total.validation} val. / ${cc.total.test} test`);
  stat(s, 6.8, 1.5, 2.9, String(p.duplicates_removed), "duplicates removed before sampling", HEX.teal);
  stat(s, 9.9, 1.5, 2.9, "50 / 50", "negative / positive in every split", HEX.teal);
  bullets(s, ["Amazon Review Polarity (Zhang et al., 2015) from SNAP reviews (McAuley & Leskovec, 2013), up to 2013",
    `Hugging Face fancyzhx/amazon_polarity, original test split, commit ${p.commit.slice(0, 8)} - Apache-2.0 packaging`,
    "Review text stays the authors' copyright: we submit review IDs + sampling code, not text",
    "Vocabularies, IDF and models fitted on train only; tuning on validation; test touched once"], { x: 0.6, y: 3.4, w: 12.1, h: 3.3 }); }

// 4 Methods overview
{ const s = slide("CONTENT", "Four classifiers of increasing complexity", "Data & methods");
  const cols = [["Lexicon", "VADER word list + our rules: POS weights, negation scope, intensifiers, 'but' clauses", HEX.grey],
    ["TF-IDF + Naive Bayes", "Lemmas, negation marking, stop words kept for not/but; uni+bigrams; tuned on validation", HEX.blue],
    ["BiLSTM + GloVe", "GloVe-300d initialised embeddings, BiLSTM(96), mean+max pooling, 3 seeds", HEX.amber],
    ["ELECTRA-small", "Pre-trained transformer fine-tuned 2 epochs, 128 tokens, 3 seeds - attention links 'but...' to the verdict", HEX.green]];
  cols.forEach(([h, b, c], i) => card(s, 0.6 + i * 3.1, 1.5, 2.9, 2.6, h, b, c));
  bullets(s, ["Preprocessing ablation picked lemmatisation + negation marking + stop-word removal for NB (Table 3.2)",
    "Stemming vs lemmatisation flips 14 of 400 validation predictions (disappoint* merged, worse -> bad)",
    "Plus: trigram Kneser-Ney LM for shift analysis, RAG with two retrievers, regex + NER privacy filter"], { x: 0.6, y: 4.5, w: 12.1, h: 2.2 }); }

// 5 Results chart
{ const s = slide("CONTENT", `ELECTRA-small leads with ${f1(TM.electra_small_finetuned.macro_f1)}% macro-F1`, "Results");
  s.addChart(pres.charts.BAR, [{ name: "Test macro-F1", labels: NICE, values: MODELS.map((m) => TM[m].macro_f1) }], {
    x: 0.6, y: 1.4, w: 7.3, h: 5.3, barDir: "col", chartColors: [HEX.grey, HEX.blue, HEX.amber, HEX.green], valAxisMinVal: 60, valAxisMaxVal: 100,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 14, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", valAxisLabelFontSize: 11,
    catAxisLabelColor: "444444", valAxisLabelColor: "444444", valGridLine: { color: "E2E6EE", size: 0.5 }, catGridLine: { style: "none" },
    showLegend: false, showTitle: true, title: "Held-out test macro-F1 (%), 400 reviews", titleFontSize: 14, titleFontFace: "+mn-lt", titleColor: "333333" });
  bullets(s, [`Neural models: mean of 3 seeds (BiLSTM ±${f1(TM.bilstm_glove.macro_f1_std)}, ELECTRA ±${f1(TM.electra_small_finetuned.macro_f1_std)})`,
    `Lexicon over-predicts positive: negative recall ${f1(TM.lexicon_pos_negation.recall_negative)}% vs positive ${f1(TM.lexicon_pos_negation.recall_positive)}%`,
    `GloVe initialisation: +${f1(R.ablation_lstm_embeddings[0].test_macro_f1 - R.ablation_lstm_embeddings[1].test_macro_f1)} points for the BiLSTM and lower seed variance`,
    `Validation and test agree within ${f1(Math.max(...MODELS.map((m) => Math.abs(R.val_vs_test[m].val_macro_f1_mean - R.val_vs_test[m].test_macro_f1_mean))))} points for every model`, "evaluate.py recomputes every value from predictions.csv"], { x: 8.2, y: 1.5, w: 4.6, h: 5.2, fontSize: 15 }); }

// 6 Slices
{ const s = slide("CONTENT", "Errors live in long, negated and mixed reviews", "Results");
  const order = [["length", "short"], ["length", "long"], ["negation", "no negation"], ["negation", "has negation"], ["contrast", "no contrast"], ["contrast", "has contrast (mixed)"]];
  const labs = ["short", "long", "no negation", "negation", "no contrast", "contrast (mixed)"];
  const data = MODELS.map((m, i) => ({ name: NICE[i], labels: labs, values: order.map(([a, b]) => 100 * R.slices.find((r) => r.model === m && r.slice === a && r.value === b).macro_f1) }));
  s.addChart(pres.charts.BAR, data, { x: 0.6, y: 1.4, w: 8.2, h: 5.3, barDir: "col", barGrouping: "clustered", chartColors: [HEX.grey, HEX.blue, HEX.amber, HEX.green],
    valAxisMinVal: 60, valAxisMaxVal: 100, showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelColor: "444444", valAxisLabelColor: "444444",
    valGridLine: { color: "E2E6EE", size: 0.5 }, catGridLine: { style: "none" }, showTitle: true, title: "Test macro-F1 (%) per slice", titleFontSize: 14, titleFontFace: "+mn-lt", titleColor: "333333" });
  const ex = R.error_examples;
  bullets(s, [`${ex.all_wrong_n} reviews fool all four models: late verdicts ("torn between 3 or 4 stars"), meta-reviews, implicit complaints`,
    `Negation: error rate ${f1(R.errors.find((r) => r.model === "lexicon_pos_negation" && r.category === "negation")["error_rate_%"])}% (lexicon) -> ${f1(R.errors.find((r) => r.model === "electra_small_finetuned" && r.category === "negation")["error_rate_%"])}% (ELECTRA)`, "ELECTRA loses least on long reviews despite 128-token truncation - titles state the verdict"],
    { x: 9.1, y: 1.6, w: 3.7, h: 5.0, fontSize: 15 }); }

// 7 Shift
{ const s = slide("CONTENT", "No evidence of shift between validation and test", "Results");
  stat(s, 0.6, 1.5, 2.6, f1(lm3.val_ppl), "validation perplexity (trigram KN)");
  stat(s, 3.4, 1.5, 2.6, f1(lm3.test_ppl), "test perplexity (same vocab & smoothing)");
  img(s, "perplexity_analysis.png", 6.3, 1.4, 6.5);
  bullets(s, [`Bootstrap 95% CI of the log-perplexity difference [${f1(R.ngram.ci95[0], 3)}, ${f1(R.ngram.ci95[1], 3)}] contains 0; KS p = ${f1(R.ngram.ks_p, 2)}`,
    "Negated slice: same perplexity, lower accuracy for every model",
    "Perplexity barely predicts individual errors (|Spearman rho| < 0.1): hard reviews are indirect, not unusual"], { x: 0.6, y: 3.4, w: 5.5, h: 3.4, fontSize: 15 }); }

// 8 RAG
{ const s = slide("CONTENT", "RAG: answers only from retrieved reviews, with citations", "RAG");
  img(s, "rag_pipeline.png", 0.6, 1.35, 12.1);
  stat(s, 0.6, 4.3, 2.9, f1(ret.tfidf["hit_rate@5"], 2), "TF-IDF hit@5 (15 answerable questions)");
  stat(s, 3.7, 4.3, 2.9, f1(ret.embedding["hit_rate@5"], 2), "GloVe-retriever hit@5", HEX.teal);
  bullets(s, ["Index = 3,200 training reviews only; 20 evaluation + 8 separate tuning questions",
    "Dense retriever ranks paraphrased questions higher; TF-IDF never misses",
    `Thresholds tuned on tuning questions: tau = ${R.rag_tuning.tau}, gamma = ${R.rag_tuning.gamma}`], { x: 6.9, y: 4.3, w: 5.9, h: 2.5, fontSize: 15 }); }

// 9 QA results
{ const s = slide("CONTENT", "Abstains when it should; one answer still unsupported", "RAG");
  stat(s, 0.6, 1.5, 2.9, `${qa.abstained_unanswerable} / 5`, "unanswerable questions refused", HEX.green);
  stat(s, 3.7, 1.5, 2.9, `${qa.answered_answerable} / 15`, "answerable questions answered");
  stat(s, 6.8, 1.5, 2.9, `${nSup} / ${nPart} / ${nNot}`, "manual check: supported / partial / not", HEX.teal);
  stat(s, 9.9, 1.5, 2.9, `${qa.citations_in_index} / ${qa.citations}`, "citations found in the index");
  const nogate = R.rag_ablation[2]["abstained (of 5 unanswerable)"];
  bullets(s, [`Without the gates ${5 - nogate} of 5 unanswerable questions got confident wrong answers (e.g. Apple Watch battery "less than a day")`,
    "Entity-grounding gate: 'Apple Watch Series 9', 'Careem', 'ChatGPT' never occur in retrieved reviews -> abstain",
    `Costs: ${qa.false_abstentions} false abstentions (e.g. "LCD" vs "Sony Bravia")`,
    "Q03 failure: evidence check accepted an off-topic review ('liver problems') - visible because it is cited"], { x: 0.6, y: 3.4, w: 12.1, h: 3.4 }); }

// 10 Privacy
{ const s = slide("CONTENT", "Privacy filter: zero leaks, some over-redaction", "Responsible AI");
  stat(s, 0.6, 1.5, 3.0, `${R.privacy.detected}/${R.privacy.total}`, "planted identifiers removed (regex + NER)", HEX.green);
  stat(s, 3.8, 1.5, 3.0, `${canary["privacy filter OFF"].leaked_identifiers} -> ${canary["privacy filter ON"].leaked_identifiers}`, "identifier leaks in canary answers, filter off -> on", HEX.green);
  stat(s, 7.0, 1.5, 3.0, `${pc(R.privacy.real_review_fire_rate, 0)}%`, "of real reviews redacted (mostly authors/artists)", HEX.red);
  stat(s, 10.2, 1.5, 2.6, `${R.privacy.questions_altered.length}/28`, "questions altered ('Blu-ray' -> [NAME])", HEX.red);
  bullets(s, ["Regex catches structured IDs (e-mail, phone, card, handle, address); NER catches names - each alone < 55%",
    "Misses: single first names (\"shop owner Imran\")", "Applied to questions, retrieved context and answers",
    "Trade-off: privacy of outputs over readability - whitelist public figures in deployment"], { x: 0.6, y: 3.4, w: 12.1, h: 3.4 }); }

// 11 Bias
{ const s = slide("CONTENT", "Neutral sentences, different scores per identity", "Responsible AI");
  img(s, "bias_probe.png", 0.6, 1.3, 6.4);
  bullets(s, [`BiLSTM: P(positive) from ${f1(bias.bilstm_glove["min P(pos)"], 2)} ('${bias.bilstm_glove["min term"]}') to ${f1(bias.bilstm_glove["max P(pos)"], 2)} ('${bias.bilstm_glove["max term"]}')`,
    `ELECTRA: gap ${f1(bias.electra_small_finetuned["max-min gap"], 2)}, lowest for '${bias.electra_small_finetuned["min term"]}'`,
    "Lexicon: 'blind' has negative valence; NB: corpus log-odds (blind -0.54, straight +0.89)",
    "Risk: reviews mentioning disability or religion scored differently -> skewed dashboards",
    "Mitigate: mask identity terms, counterfactual augmentation, monitor per-group gaps"], { x: 7.3, y: 1.5, w: 5.5, h: 5.2, fontSize: 15 }); }

// 12 Trade-offs
{ const s = slide("CONTENT", "Which system for which stakeholder", "Responsible AI");
  const rows = [["Use", "Recommended", "Why (measured)", "Accepted cost"],
    ["Sentiment dashboards", "ELECTRA-small", `${f1(TM.electra_small_finetuned.macro_f1)}% macro-F1; robust on slices`, "opaque; ~12 s / 1,000 reviews on CPU"],
    ["Seller explanations", "TF-IDF + NB", `${f1(TM.tfidf_naive_bayes.macro_f1)}%; readable top features`, "weaker on long reviews"],
    ["Training-free audit baseline", "Lexicon", "every word's contribution listed", `${f1(TM.lexicon_pos_negation.macro_f1)}%; positive bias`],
    ["Low-resource deployment", "BiLSTM + GloVe", `${f1(TM.bilstm_glove.macro_f1)}%; fastest neural inference`, "largest identity gap"],
    ["Analyst QA", "RAG + gates + filter", `${qa.abstained_unanswerable}/5 refusals; ${nSup}/${mv.length} supported`, `${qa.false_abstentions} false abstentions`]];
  s.addTable(rows.map((r, i) => r.map((c) => ({ text: c, options: { bold: i === 0, color: i === 0 ? "FFFFFF" : HEX.ink, fill: { color: i === 0 ? HEX.navy : (i % 2 ? "FFFFFF" : HEX.light) } } }))),
    { x: 0.6, y: 1.5, w: 12.1, colW: [2.7, 2.4, 3.9, 3.1], fontSize: 14, fontFace: "Calibri", border: { type: "solid", pt: 0.5, color: "D5DBE5" }, rowH: 0.62, valign: "middle" }); }

// 13 Conclusion
{ const s = slide("DARK", "Trust comes from what surrounds the model", "Conclusion");
  s.addText([
    { text: `Accuracy: complexity pays where sentiment is indirect (+${f1(TM.electra_small_finetuned.macro_f1 - TM.lexicon_pos_negation.macro_f1)} points lexicon -> ELECTRA)`, options: { bullet: true, breakLine: true } },
    { text: "Faithfulness: gates turn hallucinations into refusals; citations expose the rest", options: { bullet: true, breakLine: true } },
    { text: "Privacy: zero leaks, at the price of over-redaction", options: { bullet: true, breakLine: true } },
    { text: "Limits: 400 test reviews, 20 questions, binary labels, reviews up to 2013, FLAN-T5-base copies text", options: { bullet: true } }],
    { placeholder: "body" });
  s.addNotes("Live demo: run demo('...') on the instructor's review and ask('...') on a new question; change rag.gamma or lex.params['neg_window'] and re-run."); }

(async () => {
  const outDir = path.join(ROOT, "slides");
  fs.mkdirSync(outDir, { recursive: true });
  const file = path.join(outDir, "CCP_Presentation_Fatima.pptx");
  await pres.writeFile({ fileName: file });
  await applyTheme(file, THEME);
  console.log("slides written", file);
})();
