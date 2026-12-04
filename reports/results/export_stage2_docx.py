"""Export the Stage 2 report to DOCX (same content as stage2_report.tex/pdf)."""

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


def main() -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

    def add_center(text, bold=False, size=11, space_after=6):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.bold = bold
        run.font.name = "Times New Roman"
        run.font.size = Pt(size)
        p.paragraph_format.space_after = Pt(space_after)
        return p

    def add_heading_custom(text, level=1):
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(12 if level == 1 else 11)
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(6)
        return p

    def add_body(text, first_indent=True):
        p = doc.add_paragraph()
        if first_indent:
            p.paragraph_format.first_line_indent = Inches(0.3)
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(text)
        run.font.name = "Times New Roman"
        run.font.size = Pt(11)
        return p

    def add_bullet(text):
        p = doc.add_paragraph(style="List Bullet")
        p.clear()
        run = p.add_run(text)
        run.font.name = "Times New Roman"
        run.font.size = Pt(11)
        return p

    def add_numbered(text, num):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(f"{num}. {text}")
        run.font.name = "Times New Roman"
        run.font.size = Pt(11)
        return p

    def set_cell(cell, text, bold=False, center=False):
        cell.text = ""
        p = cell.paragraphs[0]
        if center:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.bold = bold
        run.font.name = "Times New Roman"
        run.font.size = Pt(10)

    def add_table(headers, rows, caption):
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(caption)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        table = doc.add_table(rows=1 + len(rows), cols=len(headers))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, header in enumerate(headers):
            set_cell(table.rows[0].cells[i], header, bold=True, center=True)
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                set_cell(table.rows[ri + 1].cells[ci], str(val), center=(ci > 0))
        doc.add_paragraph()

    add_center(
        "Emotion Detection and Intensity Estimation",
        bold=True,
        size=16,
        space_after=12,
    )
    add_center(
        "[Mykyta Botvinov, Danylo Ovcharenko, Galata Waqwaya Gichile]", size=11
    )
    add_center(
        "[Institute of Artificial Intelligence, Technical University of Kosice]",
        size=11,
    )
    add_center(
        "[mykyta.botvinov@student.tuke.sk, danylo.ovcharenko@student.tuke.sk,",
        size=10,
        space_after=0,
    )
    add_center("galata.waqwaya.gichile@student.tuke.sk]", size=10, space_after=12)

    add_heading_custom("Abstract")
    add_body(
        "This project investigates multilabel emotion detection and intensity "
        "estimation in English text for SemEval-2025 Task 11. Stage 1 established "
        "an auditable XLM-RoBERTa-large reference suite with English test "
        "macro-F1 0.6978 (Track A), mean Pearson 0.6982 (Track B), and "
        "macro-F1 0.4191 (Track C). Stage 2 evaluates the controlled extensions "
        "promised in the Stage 1 plan: ModernBERT and BiLSTM on English Track A, "
        "a development-selected probability ensemble, GoEmotions training "
        "enrichment, and a joint presence+intensity ModernBERT compared with "
        "separate heads on the same paired A+B frames. On the locked English "
        "Track A holdout, ModernBERT reaches macro-F1 0.6914 (near the Stage 1 "
        "baseline), BiLSTM 0.4848, and GoEmotions-enriched ModernBERT 0.6847. "
        "Without an exported Stage 1 XLM-RoBERTa checkpoint, the ensemble "
        "reduces to ModernBERT+/-BiLSTM; development selection keeps ModernBERT "
        "alone. On joint A+B data, a shared-encoder joint model scores test "
        "joint-score 0.6424 (macro-F1 0.6809, Pearson 0.6040), essentially tied "
        "with separately trained presence and intensity models (0.6443). All "
        "checkpoint selection used development data only; held-out test sets "
        "were scored once after selection was frozen.",
        first_indent=False,
    )

    p = doc.add_paragraph()
    r = p.add_run("Index Terms—")
    r.italic = True
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)
    r2 = p.add_run(
        "Emotion recognition, intensity estimation, multilabel classification, "
        "ModernBERT, ensemble learning, multi-task learning, SemEval-2025."
    )
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(11)

    add_heading_custom("I. Introduction and Objectives")
    add_heading_custom("A. Problem and Motivation", level=2)
    add_body(
        "Customer feedback and social media generate large volumes of text that "
        "are difficult to examine manually. Multilabel emotion classification "
        "preserves distinctions such as anger, fear, and sadness rather than "
        "collapsing them into a single polarity label, and intensity estimation "
        "further grades how strongly each emotion is expressed. SemEval-2025 "
        "Task 11 provides English Tracks A (presence) and B (intensity 0-3) "
        "with a small development set of 115 examples after leakage-controlled "
        "preparation, which constrains model selection and motivates careful "
        "holdout discipline."
    )

    add_heading_custom("B. Stage 2 Goals", level=2)
    add_body(
        "Stage 1 retained an independently initialized XLM-RoBERTa-large "
        "reference and recorded English scores for Tracks A/B/C. Stage 2 tests "
        "the goals stated in Sections I-B and VII-B of that report as separate "
        "changes under consistent partitions, labels, and development-based "
        "selection:"
    )
    add_numbered(
        "architecture comparison with ModernBERT and a BiLSTM on English Track A;",
        1,
    )
    add_numbered(
        "GoEmotions enrichment with Ekman-style remapping and leakage filtering;",
        2,
    )
    add_numbered(
        "probability ensembles with development-only membership and threshold selection;",
        3,
    )
    add_numbered(
        "joint presence and intensity prediction versus separate task models "
        "on the same paired examples.",
        4,
    )
    add_body(
        "Track C remains an auxiliary Stage 1 cross-lingual result and is cited "
        "rather than re-run. Official English Track B ModernBERT on reference B "
        "splits was not required by the Stage 2 plan; intensity is evaluated "
        "through the joint A+B protocol."
    )

    add_heading_custom("C. Contributions", level=2)
    add_body(
        "This report records the Stage 2 implementation and locked results, "
        "documents deviations (notably the ensemble without XLM-RoBERTa "
        "weights), and interprets the architecture, enrichment, ensemble, and "
        "joint-versus-separate comparisons against the Stage 1 baseline."
    )

    add_heading_custom("II. Stage 1 Baseline Recap")
    add_body(
        "The Stage 1 English suite "
        "(reference-suite-20261025T012304769102Z-4ebe31a1) used "
        "FacebookAI/xlm-roberta-large with independently initialized A/B/C "
        "heads, development-only checkpoint selection, and one-shot held-out "
        "testing. Recorded English test scores were macro-F1 0.6978 (A), mean "
        "Pearson 0.6982 (B), and macro-F1 0.4191 (C). On Track A, anger was the "
        "weakest label (F1 0.5611, precision 0.4413). Locally, the suite retains "
        "Track A metrics and reports; exported model weights for ensemble reuse "
        "were not present in the working tree during Stage 2 ensemble "
        "construction (the public results archive likewise omits checkpoints). "
        "All Stage 2 Track A comparisons therefore use the saved Stage 1 scores "
        "as the baseline, not a freshly loaded RoBERTa checkpoint."
    )

    add_heading_custom("III. Data and Preparation")
    add_heading_custom("A. English Track A Reference Splits", level=2)
    add_body(
        "Stage 2 Track A experiments reuse the prepared English reference A "
        "frames (release semeval2025-posteval-44ddc04d, preparation variant "
        "official-a-leakage-controlled-v1): 2,762 / 115 / 2,767 train/dev/test "
        "rows after overlap removals. Labels are anger, fear, joy, sadness, "
        "and surprise. Development and test fingerprints match those recorded "
        "in Stage 1 English A runs."
    )

    add_heading_custom("B. GoEmotions Enrichment", level=2)
    add_body(
        "An optional training-only enrichment downloads the pinned GoEmotions "
        "train TSV, maps fine-grained labels onto the five English emotions "
        "with an Ekman-style grouping, drops neutral and disgust, removes "
        "lowercased text collisions against prepared A train/dev/test, and "
        "appends a deterministic subset of 4,000 examples (seed 42). Enriched "
        "training has 6,762 rows; development and test partitions are unchanged "
        "from the official prepared A splits."
    )

    add_heading_custom("C. Joint English A+B Frames", level=2)
    add_body(
        "Joint experiments read prepared data/processed/{train,dev,test}.parquet "
        "(2,754 / 115 / 2,755). Each row pairs Track A presence with Track B "
        "intensity for the same text identity. Presence and intensity are never "
        "forced to agree; presence_intensity_consistent is retained as a "
        "diagnostic (zero mismatches in the prepared English joint tables used "
        "here). These frames are separate from official reference Track A/B "
        "inputs used by the Stage 1 XLM-RoBERTa suite."
    )

    add_heading_custom("IV. Methods")
    add_heading_custom("A. Shared English Experiment Runner", level=2)
    add_body(
        "A dedicated English runner loads prepared reference data, fits "
        "registered models on train+dev only, selects checkpoints with "
        "track-appropriate monitors (macro-F1 for A; Pearson for B when "
        "supported), and optionally scores the held-out test set once without "
        "overwriting existing artifacts. Seeds, fit/test durations, device, and "
        "software versions are recorded in run metadata."
    )

    add_heading_custom("B. ModernBERT (Track A)", level=2)
    add_body(
        "We fine-tune answerdotai/ModernBERT-base (revision 8949b909...) for "
        "multilabel presence with binary cross-entropy and positive-class "
        "weights estimated on training labels. Defaults mirror the "
        "memory-conscious Stage 1 recipe where applicable: max length 256, "
        "microbatch 2, gradient accumulation 4, learning rate 1e-5, early "
        "stopping patience 3 on development macro-F1, seed 42, CPU FP32 in "
        "these runs. ModernBERT-base is smaller than XLM-RoBERTa-large; the "
        "comparison is architecture and efficiency evidence, not matched "
        "capacity."
    )

    add_heading_custom("C. BiLSTM (Track A)", level=2)
    add_body(
        "A train-vocabulary BiLSTM with attention pooling provides a "
        "non-Transformer multilabel baseline on the same A splits, monitors, "
        "and artifacts. It trains much faster on CPU (~94 s fit) and supplies "
        "development probabilities for the ensemble step."
    )

    add_heading_custom("D. Probability Ensemble", level=2)
    add_body(
        "Aligned per-emotion sigmoid probabilities are averaged with equal "
        "weights. Thresholds are chosen on development data over a fixed grid. "
        "BiLSTM is retained only if ModernBERT+BiLSTM development macro-F1 "
        "strictly exceeds ModernBERT alone. Anger false-positive/false-negative "
        "overlaps are recorded on development. Deviation: the Stage 1 plan "
        "specified RoBERTa+ModernBERT+/-BiLSTM. Because no exported "
        "XLM-RoBERTa Track A checkpoint was available, Stage 2 ran "
        "ModernBERT+/-BiLSTM only and documents that limitation explicitly."
    )

    add_heading_custom("E. GoEmotions Condition", level=2)
    add_body(
        "The same ModernBERT recipe is trained with and without enrichment. "
        "Selection remains development macro-F1; evaluation partitions are "
        "identical to the unenriched run."
    )

    add_heading_custom("F. Joint Presence and Intensity", level=2)
    add_body(
        "A shared ModernBERT encoder feeds a binary presence head (BCE) and a "
        "four-way intensity head per emotion (cross-entropy). The default "
        "development monitor is joint_score = 0.5*macro-F1 + 0.5*Pearson. "
        "Single-head variants (--objective presence|intensity) reuse the same "
        "frames and hyperparameters for a fair separate-model baseline. A "
        "read-only report joint comparison scores joint versus combined "
        "separate predictions on development and aggregates existing one-shot "
        "test artifacts when present."
    )

    add_heading_custom("V. Experimental Protocol")
    add_body(
        "Unless noted, Stage 2 neural runs use seed 42, CPU, FP32, and early "
        "stopping with patience 3. Development selection never uses test "
        "labels. After the best development checkpoint is exported, each "
        "system is scored once on its matching held-out partition (evaluate "
        "english, evaluate ensemble, or evaluate joint). Existing test "
        "artifacts are never overwritten. Organizers' English baselines from "
        "the task overview (A 0.708, B 0.641, C 0.375) are cited only "
        "descriptively."
    )

    add_heading_custom("VI. Results")
    add_heading_custom("A. English Track A Aggregate Comparison", level=2)
    add_body(
        "Table I summarizes development selection scores and one-shot test "
        "macro-F1. ModernBERT nearly matches the Stage 1 XLM-RoBERTa-large "
        "baseline on test (0.6914 vs. 0.6978) despite smaller capacity. "
        "BiLSTM lags substantially (0.4848). GoEmotions enrichment improves "
        "the small development set (0.7236 vs. 0.7160) but does not improve "
        "the locked test score (0.6847 vs. 0.6914), consistent with the risk "
        "of overfitting a 115-example development monitor when adding "
        "out-of-domain training text."
    )
    add_table(
        ["System", "Dev macro-F1", "Test macro-F1"],
        [
            ["XLM-RoBERTa-large (Stage 1)", "-", "0.6978"],
            ["ModernBERT-base", "0.7160", "0.6914"],
            ["BiLSTM", "0.5091", "0.4848"],
            ["ModernBERT + GoEmotions", "0.7236", "0.6847"],
            ["Ensemble (selected: ModernBERT)", "0.7160", "0.6914"],
        ],
        "TABLE I. English Track A macro-F1. Development scores are selection "
        "monitors; test scores are one-shot after freezing the checkpoint.",
    )

    add_heading_custom("B. Per-Emotion Track A Test Scores", level=2)
    add_body(
        "Table II reports per-emotion test F1 for the Stage 1 baseline and "
        "Stage 2 systems. Anger remains difficult across Transformer models. "
        "ModernBERT improves anger F1 relative to Stage 1 (0.5793 vs. 0.5611) "
        "while remaining slightly below Stage 1 on fear and sadness. BiLSTM is "
        "weakest on anger (0.3048)."
    )
    add_table(
        ["System", "Anger", "Fear", "Joy", "Sadness", "Surprise"],
        [
            ["XLM-R (Stage 1)", "0.5611", "0.7966", "0.7100", "0.7247", "0.6968"],
            ["ModernBERT", "0.5793", "0.7911", "0.7101", "0.6984", "0.6780"],
            ["BiLSTM", "0.3048", "0.6277", "0.4431", "0.4845", "0.5640"],
            ["ModernBERT+GoEmotions", "0.5661", "0.7877", "0.7024", "0.6971", "0.6704"],
        ],
        "TABLE II. English Track A held-out per-emotion F1.",
    )

    add_heading_custom("C. Ensemble and Error Overlap", level=2)
    add_body(
        "On development data, ModernBERT alone scores macro-F1 0.7160 at "
        "threshold 0.5. ModernBERT+BiLSTM scores 0.6932 and is therefore "
        "rejected by the strict-improvement rule. The selected ensemble is "
        "ModernBERT-only; its one-shot test score equals the ModernBERT run "
        "(0.6914). Development anger error overlap between ModernBERT and "
        "BiLSTM is limited (4 shared errors out of unions 17 FP / 11 FN), but "
        "BiLSTM's higher absolute error count does not yield an aggregate gain "
        "when averaged in. This does not evaluate the originally planned "
        "RoBERTa+ModernBERT mixture."
    )

    add_heading_custom("D. Runtime", level=2)
    add_body(
        "Approximate CPU fit times were: BiLSTM ~1.6 min, ModernBERT ~1.9 h, "
        "joint ModernBERT ~1.8 h, presence-only ~2.0 h, intensity-only ~1.4 h, "
        "GoEmotions-enriched ModernBERT ~7.1 h (larger training set). Peak GPU "
        "memory is undefined for these CPU runs."
    )

    add_heading_custom("E. Joint Presence and Intensity", level=2)
    add_body(
        "Table III compares the shared-encoder joint model with separately "
        "trained presence and intensity ModernBERT models on the same joint "
        "frames. Separate training is slightly ahead on development joint-score "
        "(0.6819 vs. 0.6770) and essentially tied on the locked test comparison "
        "(0.6443 vs. 0.6424). The joint model is stronger on development "
        "Pearson; separate presence is stronger on development macro-F1. These "
        "results do not support a large multi-task gain under the fixed "
        "equal-weight monitor and single-seed CPU recipe."
    )
    add_table(
        [
            "System",
            "Dev joint-score",
            "Dev F1 / r",
            "Test joint-score",
            "Test F1 / r",
        ],
        [
            ["Joint (shared)", "0.6770", "0.7031 / 0.6508", "0.6424", "0.6809 / 0.6040"],
            ["Separate", "0.6819", "0.7320 / 0.6319", "0.6443", "0.6819 / 0.6066"],
            ["Delta (joint-sep.)", "-0.0050", "-", "-0.0018", "-"],
        ],
        "TABLE III. Joint A+B ModernBERT versus separately trained presence "
        "and intensity heads on identical joint frames.",
    )
    add_body(
        "For context, Stage 1 official Track B mean Pearson was 0.6982 on "
        "reference B splits. Joint-frame Pearson values here (~0.60-0.65) are "
        "not directly interchangeable with that baseline because the example "
        "sets and training regimes differ."
    )

    add_heading_custom("VII. Discussion")
    add_body(
        "ModernBERT is a competitive Stage 2 Track A encoder relative to the "
        "Stage 1 large RoBERTa-family baseline under matched English "
        "preparation and one-shot testing. The BiLSTM confirms that a much "
        "cheaper recurrent model underperforms the Transformers on this "
        "multilabel task and does not help the equal-weight ensemble under "
        "the stated selection rule. GoEmotions helps the noisy development "
        "monitor but not the holdout, so enrichment is not retained as a "
        "test-set improvement. Joint multi-task learning neither clearly wins "
        "nor clearly loses against separate heads; with one seed and a small "
        "development set, the observed deltas are within a narrow band and "
        "should not be over-interpreted. The missing XLM-RoBERTa checkpoint "
        "prevents a fair test of the Stage 1 ensemble promise; restoring "
        "exported Track A weights would be required before claiming "
        "RoBERTa-ModernBERT complementarity."
    )

    add_heading_custom("VIII. Limitations")
    for item in [
        "Development has only 115 English examples after preparation; selection variance is high.",
        "Held-out test data were inspected during Stage 1 reporting; Stage 2 avoids retuning on test scores but cannot claim an untouched public leaderboard holdout.",
        "Each Stage 2 system uses a single seed (42); no confidence intervals are reported.",
        "Ensemble results omit XLM-RoBERTa because exported weights were unavailable.",
        "Error-overlap analysis focuses on anger; surprise and other labels were not given the same treatment.",
        "Joint intensity results are on paired A+B frames, not a reimplementation of official reference Track B with ModernBERT.",
        "All Stage 2 neural timings reported here are CPU FP32 and are not GPU throughput claims.",
    ]:
        add_bullet(item)

    add_heading_custom("IX. Reproducibility")
    add_body(
        "Commands are available through emotion / python -m emotion_detection "
        "(Python 3.12, locked dependencies). Representative Stage 2 invocations "
        "include train english --model modernbert|bilstm --track a, train "
        "english --enrichment goemotions, ensemble english, train joint with "
        "--objective joint|presence|intensity, and report joint. Artifacts "
        "live under output/runs/ with non-overwriting test files. Numerical "
        "claims in this report are taken from those saved metrics JSON files."
    )

    add_heading_custom("X. Conclusion")
    add_body(
        "Stage 2 completed the planned architecture, enrichment, ensemble, and "
        "joint-versus-separate experiments under development-only selection and "
        "one-shot testing. ModernBERT approaches the Stage 1 XLM-RoBERTa-large "
        "English Track A score; BiLSTM and GoEmotions enrichment do not improve "
        "the locked holdout; the available ensemble collapses to ModernBERT; "
        "and joint multi-task learning ties separate heads on joint A+B data. "
        "Together with the Stage 1 baseline, these results provide a "
        "reproducible comparison of controlled extensions rather than a claim "
        "of a new state-of-the-art system."
    )

    add_heading_custom("Appendix A. Use of LLMs and AI Agents")
    add_body("AI tools assisted several parts of Stage 2:", first_indent=False)
    add_bullet(
        "Cursor (Composer / agentic IDE) assisted implementation of the English "
        "experiment runner, ModernBERT and BiLSTM models, ensemble and "
        "GoEmotions pipelines, joint A+B training/evaluation, synthetic tests, "
        "and drafting of this Stage 2 report from saved run artifacts."
    )
    add_bullet(
        "ChatGPT-family models assisted high-level planning discussion earlier "
        "in the project (as disclosed in Stage 1)."
    )
    add_body(
        "These uses are development and writing assistance, not additional "
        "emotion-classification models evaluated in the reported experiments. "
        "Numerical claims are grounded in saved run artifacts under "
        "output/runs/. AI assistance does not itself establish the correctness "
        "of generated code, interpretations, or citations. Responsibility for "
        "reviewing the final submission remains with the project team."
    )

    add_heading_custom("References")
    refs = [
        "[1] S. H. Muhammad, N. Ousidhoum, I. Abdulmumin et al., BRIGHTER: BRIdging the gap in human-annotated textual emotion recognition datasets for 28 languages, in Proc. ACL, 2025, pp. 8895-8916.",
        "[2] S. H. Muhammad et al., SemEval-2025 task 11: Bridging the gap in text-based emotion detection, in Proc. SemEval, 2025, pp. 2558-2569.",
        "[3] Y. Liu et al., RoBERTa: A robustly optimized BERT pretraining approach, arXiv:1907.11692, 2019.",
        "[4] A. Conneau et al., Unsupervised cross-lingual representation learning at scale, in Proc. ACL, 2020, pp. 1525-1534.",
        "[5] B. Warner et al., Smarter, better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference, in Proc. ACL, 2025, pp. 2526-2547.",
        "[6] L. I. Kuncheva and C. J. Whitaker, Measures of diversity in classifier ensembles and their relationship with the ensemble accuracy, Machine Learning, vol. 51, pp. 181-207, 2003.",
        "[7] D. Demszky et al., GoEmotions: A dataset of fine-grained emotions, in Proc. ACL, 2020, pp. 4040-4054.",
        "[8] B. Felbo et al., Using millions of emoji occurrences to learn any-domain representations for detecting emotion, irony and sarcasm, in Proc. EMNLP, 2017, pp. 1615-1625.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(ref)
        run.font.name = "Times New Roman"
        run.font.size = Pt(10)

    out_dir = Path(__file__).resolve().parent
    for name in ("stage2_report.docx", "bare_jrnl.docx"):
        path = out_dir / name
        doc.save(path)
        print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
