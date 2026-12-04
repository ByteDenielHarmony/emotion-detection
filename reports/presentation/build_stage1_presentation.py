"""Build a short Stage 1 course presentation from the submitted project report."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
FIG = (
    ROOT
    / "reports"
    / "figures"
    / "reference-suite-20261025T012304769102Z-4ebe31a1"
)
OUT = Path(__file__).resolve().parent / "Stage1_Emotion_Detection_minimal.pptx"

W = Inches(13.333333)
H = Inches(7.5)

NAVY = RGBColor(0x0E, 0x27, 0x44)
NAVY_DEEP = RGBColor(0x0A, 0x1C, 0x33)
INK = RGBColor(0x1A, 0x23, 0x32)
SLATE = RGBColor(0x4E, 0x5B, 0x6B)
MUTED = RGBColor(0x8A, 0x93, 0x9E)
LINE = RGBColor(0xE4, 0xE7, 0xEC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEAL = RGBColor(0x0E, 0x6B, 0x64)
TEAL_SOFT = RGBColor(0xE7, 0xF2, 0xF1)
GOLD = RGBColor(0xA6, 0x84, 0x3D)
BLUE = RGBColor(0x1A, 0x4E, 0x8A)
BROWN = RGBColor(0x8A, 0x62, 0x32)
SOFT = RGBColor(0xF6, 0xF7, 0xF8)

FONT = "Calibri"
SLIDE_NO = {"n": 0}


def _set_typeface(run, name: str) -> None:
    run.font.name = name
    r_pr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        element = r_pr.find(qn(tag))
        if element is None:
            element = r_pr.makeelement(qn(tag), {})
            r_pr.append(element)
        element.set("typeface", name)


def add_run(paragraph, text, size, color, bold=False, italic=False):
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    _set_typeface(run, FONT)
    return run


def rect(slide, l, t, w, h, fill, line=None, radius=None):
    shape = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    box = slide.shapes.add_shape(shape, l, t, w, h)
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    if line is None:
        box.line.fill.background()
    else:
        box.line.color.rgb = line
        box.line.width = Pt(1)
    if radius:
        box.adjustments[0] = radius
    box.shadow.inherit = False
    return box


def textbox(slide, l, t, w, h, paragraphs, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(l, t, w, h)
    frame = box.text_frame
    frame.word_wrap = True
    frame.auto_size = None
    frame.margin_left = Inches(0.02)
    frame.margin_right = Inches(0.02)
    frame.margin_top = Inches(0.0)
    frame.margin_bottom = Inches(0.0)
    body = frame._txBody.bodyPr
    body.set("anchor", {MSO_ANCHOR.TOP: "t", MSO_ANCHOR.MIDDLE: "ctr", MSO_ANCHOR.BOTTOM: "b"}[anchor])
    for index, spec in enumerate(paragraphs):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[
            spec.get("align", "left")
        ]
        paragraph.space_before = Pt(spec.get("before", 0))
        paragraph.space_after = Pt(spec.get("after", 0))
        runs = spec.get("runs")
        if runs is None:
            runs = [spec]
        for item in runs:
            add_run(
                paragraph,
                item.get("text", ""),
                item.get("size", 18),
                item.get("color", INK),
                bold=item.get("bold", False),
                italic=item.get("italic", False),
            )
    return box


def new_slide(prs, dark=False):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    rect(slide, 0, 0, W, H, NAVY_DEEP if dark else WHITE)
    SLIDE_NO["n"] += 1
    return slide


def chrome(slide, kicker, title):
    rect(slide, 0, 0, W, Inches(0.045), GOLD)
    textbox(
        slide,
        Inches(0.7),
        Inches(0.32),
        Inches(10.5),
        Inches(0.28),
        [{"text": kicker.upper(), "size": 13, "bold": True, "color": TEAL}],
    )
    textbox(
        slide,
        Inches(0.68),
        Inches(0.58),
        Inches(12.0),
        Inches(0.7),
        [{"text": title, "size": 32, "bold": True, "color": NAVY}],
    )
    textbox(
        slide,
        Inches(11.6),
        Inches(7.08),
        Inches(1.1),
        Inches(0.28),
        [{"text": str(SLIDE_NO["n"]), "size": 12, "color": MUTED, "align": "right"}],
    )


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def pill(slide, l, t, w, label):
    rect(slide, l, t, w, Inches(0.4), TEAL_SOFT, radius=0.5)
    textbox(
        slide,
        l,
        t,
        w,
        Inches(0.4),
        [{"text": label, "size": 14, "bold": True, "color": TEAL, "align": "center"}],
        anchor=MSO_ANCHOR.MIDDLE,
    )


def build():
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H
    prs.core_properties.title = "Emotion Detection and Intensity Estimation — Stage 1"
    prs.core_properties.author = "Mykyta Botvinov, Danylo Ovcharenko, Galata Waqwaya Gichile"
    prs.core_properties.subject = "Stage 1 baseline, SemEval-2025 Task 11"

    title_slide(prs)
    project_slide(prs)
    goals_slide(prs)
    data_slide(prs)
    experiment_slide(prs)
    results_slide(prs)
    development_slide(prs)
    emotion_slide(prs)
    comparison_slide(prs)
    next_slide(prs)
    conclusion_slide(prs)
    questions_slide(prs)

    try:
        prs.save(OUT)
        saved = OUT
    except PermissionError:
        saved = OUT.with_name(OUT.stem + "_minimal" + OUT.suffix)
        prs.save(saved)
    print(f"Saved {saved}")
    print(f"Slides: {SLIDE_NO['n']}")


def title_slide(prs):
    slide = new_slide(prs, dark=True)
    rect(slide, 0, 0, Inches(0.1), H, GOLD)
    textbox(
        slide,
        Inches(0.85),
        Inches(1.55),
        Inches(11.5),
        Inches(2.0),
        [
            {"text": "Emotion Detection", "size": 48, "bold": True, "color": WHITE, "after": 0},
            {"text": "and Intensity Estimation", "size": 48, "bold": True, "color": WHITE},
        ],
    )
    rect(slide, Inches(0.88), Inches(3.75), Inches(1.7), Inches(0.03), GOLD)
    textbox(
        slide,
        Inches(0.85),
        Inches(4.0),
        Inches(11.0),
        Inches(0.9),
        [
            {"text": "Stage 1  ·  Baseline", "size": 22, "color": RGBColor(0xE7, 0xED, 0xF4), "after": 4},
            {
                "text": "SemEval-2025 Task 11  ·  English",
                "size": 16,
                "color": RGBColor(0xB7, 0xC3, 0xD1),
            },
        ],
    )
    textbox(
        slide,
        Inches(0.85),
        Inches(6.15),
        Inches(11.2),
        Inches(0.85),
        [
            {
                "text": "Mykyta Botvinov   ·   Danylo Ovcharenko   ·   Galata Waqwaya Gichile",
                "size": 16,
                "color": WHITE,
                "after": 4,
            },
            {
                "text": "Technical University of Košice   ·   25 October 2026",
                "size": 14,
                "color": RGBColor(0xB7, 0xC3, 0xD1),
            },
        ],
    )
    notes(
        slide,
        "Stage 1 is the proposal and the baseline. One English XLM-RoBERTa-large suite for SemEval-2025 Task 11.",
    )


def project_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Project", "Real reactions are more specific than sentiment.")
    textbox(
        slide,
        Inches(0.7),
        Inches(1.7),
        Inches(11.5),
        Inches(0.8),
        [
            {
                "text": "Reviews and online posts are too many to read one by one.",
                "size": 22,
                "color": INK,
            }
        ],
    )
    points = [
        ("01", "Summarize what keeps coming up", "Recurring complaints and reactions, without sampling posts by hand."),
        ("02", "Separate different reactions", "Anger, fear, and sadness can all sit under one “negative” label."),
        ("03", "Judge the strength", "A mild complaint and a strong one are different signals."),
    ]
    for index, (number, title, body) in enumerate(points):
        top = Inches(2.8 + index * 1.15)
        textbox(
            slide,
            Inches(0.7),
            top,
            Inches(1.1),
            Inches(0.9),
            [{"text": number, "size": 18, "bold": True, "color": GOLD}],
            anchor=MSO_ANCHOR.MIDDLE,
        )
        textbox(
            slide,
            Inches(1.9),
            top,
            Inches(10.2),
            Inches(0.95),
            [
                {"text": title, "size": 22, "bold": True, "color": NAVY, "after": 2},
                {"text": body, "size": 16, "color": SLATE},
            ],
            anchor=MSO_ANCHOR.MIDDLE,
        )
    notes(
        slide,
        "Motivation only. Customer feedback and social media. One text can carry several emotions. "
        "Predictions describe emotion perceived in the wording. Dataset and label set come on the data slide.",
    )


def goals_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Goals", "Stage 1 fixes the baseline.")
    textbox(
        slide,
        Inches(0.7),
        Inches(1.7),
        Inches(6.3),
        Inches(0.3),
        [{"text": "THIS STAGE", "size": 13, "bold": True, "color": TEAL}],
    )
    textbox(
        slide,
        Inches(0.7),
        Inches(2.15),
        Inches(6.2),
        Inches(2.4),
        [
            {
                "text": "A reproducible XLM-RoBERTa-large reference for English presence, intensity, and cross-lingual transfer.",
                "size": 26,
                "bold": True,
                "color": NAVY,
            }
        ],
    )
    textbox(
        slide,
        Inches(0.7),
        Inches(4.8),
        Inches(6.2),
        Inches(1.4),
        [
            {
                "text": "The task’s own reference family. The recorded run is the comparator for everything after it.",
                "size": 16,
                "color": SLATE,
            }
        ],
    )
    textbox(
        slide,
        Inches(8.0),
        Inches(1.7),
        Inches(4.5),
        Inches(0.3),
        [{"text": "LATER", "size": 13, "bold": True, "color": GOLD}],
    )
    later = ["ModernBERT", "BiLSTM", "Ensemble", "GoEmotions", "Joint presence and intensity"]
    for index, item in enumerate(later):
        textbox(
            slide,
            Inches(8.0),
            Inches(2.25 + index * 0.75),
            Inches(4.6),
            Inches(0.6),
            [{"text": item, "size": 22, "color": INK}],
        )
    notes(
        slide,
        "None of the later items has been run. The baseline is a proof of concept and a comparison point. "
        "A score close to the published figure is a descriptive check, separate from exact reproduction.",
    )


def data_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Data", "BRIGHTER, from the task organizers.")
    textbox(
        slide,
        Inches(0.7),
        Inches(1.55),
        Inches(11.5),
        Inches(0.4),
        [
            {
                "text": "The emotion dataset behind SemEval-2025 Task 11.",
                "size": 18,
                "color": SLATE,
            }
        ],
    )
    labels = [
        (0.7, 1.25, "Anger"),
        (2.1, 1.4, "Disgust"),
        (3.65, 1.05, "Fear"),
        (4.85, 0.9, "Joy"),
        (5.9, 1.4, "Sadness"),
        (7.45, 1.55, "Surprise"),
    ]
    for left, width, label in labels:
        pill(slide, Inches(left), Inches(2.2), Inches(width), label)
    textbox(
        slide,
        Inches(0.7),
        Inches(2.8),
        Inches(11.5),
        Inches(0.4),
        [
            {
                "text": "Disgust is annotated in every language except English.",
                "size": 16,
                "color": SLATE,
            }
        ],
    )
    rows = [
        (TEAL, "A", "Presence", "Is it there?", "Macro-F1"),
        (BLUE, "B", "Intensity", "How strong?  0–3", "Mean Pearson"),
        (BROWN, "C", "Cross-lingual", "Train on other languages", "Macro-F1"),
    ]
    for index, (color, mark, name, question, metric) in enumerate(rows):
        top = Inches(3.45 + index * 1.05)
        rect(slide, Inches(0.7), top, Inches(0.08), Inches(0.78), color)
        textbox(
            slide,
            Inches(1.05),
            top,
            Inches(1.0),
            Inches(0.78),
            [{"text": mark, "size": 28, "bold": True, "color": color}],
            anchor=MSO_ANCHOR.MIDDLE,
        )
        textbox(
            slide,
            Inches(2.15),
            top,
            Inches(4.5),
            Inches(0.78),
            [
                {"text": name, "size": 22, "bold": True, "color": NAVY, "after": 0},
                {"text": question, "size": 15, "color": SLATE},
            ],
            anchor=MSO_ANCHOR.MIDDLE,
        )
        textbox(
            slide,
            Inches(8.2),
            top,
            Inches(4.2),
            Inches(0.78),
            [{"text": metric, "size": 20, "color": INK, "align": "right"}],
            anchor=MSO_ANCHOR.MIDDLE,
        )
    notes(
        slide,
        "BRIGHTER was introduced by the same group that organized SemEval-2025 Task 11. "
        "Six emotions in the collection. English omits disgust. Afrikaans omits surprise. "
        "Our reported run is English: anger, fear, joy, sadness, surprise. "
        "Track C trains without English labels.",
    )


def experiment_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Experiment", "Three fine-tunes of XLM-RoBERTa-large.")
    textbox(
        slide,
        Inches(0.7),
        Inches(1.6),
        Inches(12.0),
        Inches(0.9),
        [
            {
                "text": "Each track starts from the pretrained weights.",
                "size": 20,
                "color": INK,
            },
        ],
    )
    rows = [
        (TEAL, "A", "Five sigmoids", "Threshold 0.5"),
        (BLUE, "B", "Four classes per emotion", "Argmax gives 0–3"),
        (BROWN, "C", "Masked loss, six outputs", "English score uses five"),
    ]
    for index, (color, mark, title, detail) in enumerate(rows):
        left = Inches(0.7 + index * 4.15)
        rect(slide, left, Inches(3.0), Inches(3.9), Inches(0.06), color)
        textbox(
            slide,
            left,
            Inches(3.25),
            Inches(3.9),
            Inches(1.5),
            [
                {"text": mark, "size": 14, "bold": True, "color": color, "after": 4},
                {"text": title, "size": 22, "bold": True, "color": NAVY, "after": 4},
                {"text": detail, "size": 16, "color": SLATE},
            ],
        )
    textbox(
        slide,
        Inches(0.7),
        Inches(5.3),
        Inches(12.0),
        Inches(1.3),
        [
            {
                "text": "Seed 42    ·    10 epochs    ·    BF16    ·    RTX 5060 Ti",
                "size": 18,
                "color": INK,
                "after": 8,
            },
            {
                "text": "Kept epoch   A 4    ·    B 10    ·    C 8",
                "size": 20,
                "bold": True,
                "color": NAVY,
            },
        ],
    )
    notes(
        slide,
        "Development chooses the checkpoint. Test is scored once after that checkpoint is restored. "
        "A stopped after epoch 7. B and C ran to epoch 10. Thresholds were fixed at 0.5. "
        "This is a modified reference: longer training, development selection, and masked Track C labels.",
    )


def results_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Results", "Held-out English test.")
    scores = [
        (TEAL, "0.6978", "Track A", "Macro-F1"),
        (BLUE, "0.6982", "Track B", "Mean Pearson"),
        (BROWN, "0.4191", "Track C", "Macro-F1"),
    ]
    for index, (color, score, track, metric) in enumerate(scores):
        left = Inches(0.7 + index * 4.15)
        rect(slide, left, Inches(2.15), Inches(1.15), Inches(0.07), color)
        textbox(
            slide,
            left,
            Inches(2.45),
            Inches(3.9),
            Inches(2.5),
            [
                {"text": score, "size": 48, "bold": True, "color": NAVY, "after": 6},
                {"text": track, "size": 18, "bold": True, "color": color, "after": 0},
                {"text": metric, "size": 16, "color": SLATE},
            ],
        )
    textbox(
        slide,
        Inches(0.7),
        Inches(5.7),
        Inches(12.0),
        Inches(0.9),
        [
            {
                "text": "Development   0.740    ·    0.720    ·    0.745",
                "size": 20,
                "color": INK,
                "after": 4,
            },
            {
                "text": "The 0.745 is source-development macro-F1. It is a separate score from the English test.",
                "size": 15,
                "color": SLATE,
            },
        ],
    )
    notes(
        slide,
        "Exact development scores: A 0.7396, B 0.7199, C 0.7453. "
        "Test drops are 0.0418 for A and 0.0217 for B. One seed. A and B were selected on 115 development texts.",
    )


def development_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Results", "Chosen on development data.")
    image = Image.open(FIG / "development_progress.png")
    # Drop the reference-suite id printed above the three panels.
    cropped = image.crop((0, 120, image.width, image.height))
    buffer = BytesIO()
    cropped.save(buffer, format="PNG")
    buffer.seek(0)
    slide.shapes.add_picture(buffer, Inches(0.45), Inches(1.55), width=Inches(12.4))
    textbox(
        slide,
        Inches(0.7),
        Inches(5.85),
        Inches(12.0),
        Inches(0.7),
        [
            {
                "text": "A peaks at epoch 4 and stops after 7.  B keeps epoch 10.  C keeps epoch 8.",
                "size": 16,
                "color": SLATE,
            }
        ],
    )
    notes(
        slide,
        "Figure rounds the selected scores to 0.740, 0.720, and 0.745. Curves are development only. "
        "C’s curve is source development, across six emotions and other languages.",
    )


def emotion_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Results", "The average hides the weak emotions.")
    slide.shapes.add_picture(str(FIG / "test_per_emotion.png"), Inches(0.4), Inches(1.45), width=Inches(12.5))
    textbox(
        slide,
        Inches(0.7),
        Inches(6.35),
        Inches(12.0),
        Inches(0.55),
        [
            {
                "text": "Weakest: anger on A, anger on B, surprise on C.",
                "size": 16,
                "color": SLATE,
            }
        ],
    )
    notes(
        slide,
        "A anger F1 0.561 with precision 0.441 and recall 0.770. Fear on A is 0.797. "
        "B surprise intensity 3 is never predicted, 37 gold cases. "
        "C fear recall is 0.198, with 1,239 missed positives.",
    )


def comparison_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Results", "Comparison with the original English baseline.")
    slide.shapes.add_picture(
        str(FIG / "performance_comparison.png"), Inches(0.55), Inches(1.45), width=Inches(12.2)
    )
    notes(
        slide,
        "Published test scores are 0.708, 0.641, and 0.375. Same pretrained model, different schedule, "
        "selection, preparation, and Track C protocol. The gap is descriptive. "
        "Leading English Track A systems reached macro-F1 0.823.",
    )


def next_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Next", "Three comparisons, then a combination.")
    items = [
        (TEAL, "ModernBERT", "A newer encoder, on the same data and metric."),
        (BLUE, "BiLSTM", "A recurrent model, set against both encoders."),
        (BROWN, "Ensemble", "Average their probabilities. Weights come from development data."),
    ]
    for index, (color, title, body) in enumerate(items):
        left = Inches(0.7 + index * 4.15)
        rect(slide, left, Inches(1.9), Inches(0.55), Inches(0.08), color)
        textbox(
            slide,
            left,
            Inches(2.2),
            Inches(3.8),
            Inches(2.2),
            [
                {"text": title, "size": 26, "bold": True, "color": NAVY, "after": 10},
                {"text": body, "size": 18, "color": SLATE},
            ],
        )
    rect(slide, Inches(0.7), Inches(5.3), Inches(11.9), Inches(0.01), LINE)
    textbox(
        slide,
        Inches(0.7),
        Inches(5.6),
        Inches(11.9),
        Inches(1.1),
        [
            {"text": "Also still open", "size": 14, "bold": True, "color": NAVY, "after": 4},
            {
                "text": "Reannotate GoEmotions into these five emotions. Train one model for presence and intensity together.",
                "size": 18,
                "color": INK,
            },
        ],
    )
    notes(
        slide,
        "Equal-weight average of RoBERTa and ModernBERT first. Add BiLSTM only if development data supports it. "
        "New choices stay on development data. This test set has already been read for the report.",
    )


def conclusion_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Conclusion", "The baseline is in place.")
    scores = [
        (TEAL, "0.6978", "Macro-F1", "Presence"),
        (BLUE, "0.6982", "Mean Pearson", "Intensity"),
        (BROWN, "0.4191", "Macro-F1", "Cross-lingual"),
    ]
    for index, (color, score, metric, task) in enumerate(scores):
        left = Inches(0.7 + index * 4.15)
        rect(slide, left, Inches(1.75), Inches(1.05), Inches(0.07), color)
        textbox(
            slide,
            left,
            Inches(2.0),
            Inches(3.9),
            Inches(1.7),
            [
                {"text": score, "size": 40, "bold": True, "color": NAVY, "after": 2},
                {"text": metric, "size": 18, "bold": True, "color": NAVY, "after": 0},
                {"text": task, "size": 16, "color": SLATE},
            ],
        )
    bullets = [
        "Reproducible baseline for all three tracks",
        "Checkpoints chosen on development data",
        "Test scored once, after selection",
        "The comparator for Stage 2",
    ]
    for index, bullet in enumerate(bullets):
        top = Inches(4.15 + index * 0.62)
        rect(slide, Inches(0.7), top + Inches(0.12), Inches(0.12), Inches(0.12), GOLD)
        textbox(
            slide,
            Inches(1.05),
            top,
            Inches(11.0),
            Inches(0.5),
            [{"text": bullet, "size": 20, "color": INK}],
            anchor=MSO_ANCHOR.MIDDLE,
        )
    notes(
        slide,
        "Stage 1 delivered the reference models and the recorded English scores. "
        "A macro-F1 0.6978, B mean Pearson 0.6982, C macro-F1 0.4191. "
        "Leading published English Track A systems reached 0.823. One seed, 115 development texts.",
    )


def questions_slide(prs):
    slide = new_slide(prs, dark=True)
    rect(slide, 0, 0, Inches(0.1), H, GOLD)
    textbox(
        slide,
        Inches(0.85),
        Inches(2.25),
        Inches(11.5),
        Inches(1.2),
        [{"text": "Ďakujeme za pozornosť", "size": 44, "bold": True, "color": WHITE}],
    )
    rect(slide, Inches(0.88), Inches(3.6), Inches(1.7), Inches(0.03), GOLD)
    textbox(
        slide,
        Inches(0.85),
        Inches(3.9),
        Inches(11.2),
        Inches(1.3),
        [
            {
                "text": "Thank you for your attention",
                "size": 22,
                "color": RGBColor(0xE7, 0xED, 0xF4),
                "after": 12,
            },
            {
                "text": "Mykyta Botvinov   ·   Danylo Ovcharenko   ·   Galata Waqwaya Gichile",
                "size": 16,
                "color": RGBColor(0xB7, 0xC3, 0xD1),
            },
        ],
    )
    notes(slide, "Close in Slovak, then the English line. Stop here.")


if __name__ == "__main__":
    build()
