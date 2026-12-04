"""Build the Slovak Stage 1 course presentation."""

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
OUT = Path(__file__).resolve().parent / "Stage1_Emotion_Detection_sk.pptx"
SUITE_ZIP = Path(
    r"C:\Users\Admin\Downloads\Telegram Desktop"
    r"\reference-suite-20261025T012304769102Z-4ebe31a1-results.zip"
)
SUITE_PREFIX = "output/runs/reference-suite-20261025T012304769102Z-4ebe31a1/"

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
    prs.core_properties.title = "Detekcia emócií a odhad intenzity — Etapa 1"
    prs.core_properties.author = "Mykyta Botvinov, Danylo Ovcharenko, Galata Waqwaya Gichile"
    prs.core_properties.subject = "Etapa 1, základný model, SemEval-2025 Task 11"
    prepare_figures()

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
            {"text": "Detekcia emócií", "size": 48, "bold": True, "color": WHITE, "after": 0},
            {"text": "a odhad intenzity", "size": 48, "bold": True, "color": WHITE},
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
            {"text": "Etapa 1  ·  Základný model", "size": 22, "color": RGBColor(0xE7, 0xED, 0xF4), "after": 4},
            {
                "text": "SemEval-2025 Task 11  ·  Angličtina",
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
                "text": "Technická univerzita v Košiciach   ·   25. október 2026",
                "size": 14,
                "color": RGBColor(0xB7, 0xC3, 0xD1),
            },
        ],
    )
    notes(
        slide,
        "Etapa 1 je návrh projektu a základný model. Anglický beh XLM-RoBERTa-large pre SemEval-2025 Task 11.",
    )


def project_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Projekt", "Skutočné reakcie sú konkrétnejšie než sentiment.")
    textbox(
        slide,
        Inches(0.7),
        Inches(1.7),
        Inches(11.5),
        Inches(0.8),
        [
            {
                "text": "Recenzií a online príspevkov je priveľa na čítanie po jednom.",
                "size": 22,
                "color": INK,
            }
        ],
    )
    points = [
        ("01", "Zhrnúť, čo sa opakuje", "Opakujúce sa sťažnosti a reakcie bez ručného preberania príspevkov."),
        ("02", "Oddeliť rôzne reakcie", "Hnev, strach aj smútok môžu byť všetky „negatívne“."),
        ("03", "Posúdiť silu", "Mierna sťažnosť a silná sťažnosť sú iný signál."),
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
        "Iba motivácia: spätná väzba zákazníkov a sociálne siete. Jeden text môže niesť viac emócií. "
        "Predikcia opisuje emóciu vnímanú v texte. Dátová sada je na ďalšom slajde.",
    )


def goals_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Ciele", "Etapa 1 stanovuje základný model.")
    textbox(
        slide,
        Inches(0.7),
        Inches(1.7),
        Inches(6.3),
        Inches(0.3),
        [{"text": "TÁTO ETAPA", "size": 13, "bold": True, "color": TEAL}],
    )
    textbox(
        slide,
        Inches(0.7),
        Inches(2.15),
        Inches(6.2),
        Inches(2.4),
        [
            {
                "text": "Reprodukovateľný model XLM-RoBERTa-large pre anglickú prítomnosť emócií, intenzitu a medzijazykový prenos.",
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
                "text": "Vlastná referenčná rodina úlohy. Zaznamenaný beh je porovnávací bod pre všetko ďalšie.",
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
        [{"text": "NESKÔR", "size": 13, "bold": True, "color": GOLD}],
    )
    later = ["ModernBERT", "BiLSTM", "Ansámbel", "GoEmotions", "Spoločná prítomnosť a intenzita"]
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
        "Neskoršie body ešte nebežali. Základný model je dôkaz funkčnosti a porovnávací bod. "
        "Skóre blízke publikovanému číslu je opisné porovnanie, oddelené od presnej reprodukcie.",
    )


def data_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Dáta", "BRIGHTER od organizátorov úlohy.")
    textbox(
        slide,
        Inches(0.7),
        Inches(1.55),
        Inches(11.5),
        Inches(0.4),
        [
            {
                "text": "Dátová sada emócií pre SemEval-2025 Task 11.",
                "size": 18,
                "color": SLATE,
            }
        ],
    )
    labels = [
        (0.7, 1.15, "Hnev"),
        (2.0, 1.85, "Znechutenie"),
        (4.0, 1.15, "Strach"),
        (5.3, 1.15, "Radosť"),
        (6.6, 1.35, "Smútok"),
        (8.1, 1.85, "Prekvapenie"),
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
                "text": "Znechutenie je anotované vo všetkých jazykoch okrem angličtiny.",
                "size": 16,
                "color": SLATE,
            }
        ],
    )
    rows = [
        (TEAL, "A", "Prítomnosť", "Je vyjadrená?", "Makro-F1"),
        (BLUE, "B", "Intenzita", "Aká silná?  0–3", "Priemerný Pearson"),
        (BROWN, "C", "Medzijazykový", "Tréning na iných jazykoch", "Makro-F1"),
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
        "BRIGHTER pripravila tá istá skupina, ktorá organizovala SemEval-2025 Task 11. "
        "Zbierka má šesť emócií. Angličtina vynecháva znechutenie. Afrikánčina vynecháva prekvapenie. "
        "Náš beh je anglický: hnev, strach, radosť, smútok, prekvapenie. "
        "Úloha C sa trénuje bez anglických anotácií.",
    )


def experiment_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Experiment", "Tri doladenia modelu XLM-RoBERTa-large.")
    textbox(
        slide,
        Inches(0.7),
        Inches(1.6),
        Inches(12.0),
        Inches(0.9),
        [
            {
                "text": "Každá úloha začína z predtrénovaných váh.",
                "size": 20,
                "color": INK,
            },
        ],
    )
    rows = [
        (TEAL, "A", "Päť sigmoid", "Prah 0,5"),
        (BLUE, "B", "Štyri triedy na emóciu", "Argmax dáva 0–3"),
        (BROWN, "C", "Maskovaná strata, šesť výstupov", "Anglické skóre používa päť"),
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
                "text": "Seed 42    ·    10 epoch    ·    BF16    ·    RTX 5060 Ti",
                "size": 18,
                "color": INK,
                "after": 8,
            },
            {
                "text": "Vybraná epocha   A 4    ·    B 10    ·    C 8",
                "size": 20,
                "bold": True,
                "color": NAVY,
            },
        ],
    )
    notes(
        slide,
        "Vývojové dáta vyberajú model. Test sa skóruje raz, po obnovení vybraného bodu. "
        "A skončila po epoche 7. B a C dobehli do epochy 10. Prah ostal 0,5. "
        "Ide o upravenú referenciu: dlhší tréning, výber na vývojových dátach a maskované označenia v C.",
    )


def results_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Výsledky", "Anglický test.")
    scores = [
        (TEAL, "0,6978", "Úloha A", "Makro-F1"),
        (BLUE, "0,6982", "Úloha B", "Priemerný Pearson"),
        (BROWN, "0,4191", "Úloha C", "Makro-F1"),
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
                "text": "Vývoj   0,740    ·    0,720    ·    0,745",
                "size": 20,
                "color": INK,
                "after": 4,
            },
            {
                "text": "Hodnota 0,745 je zdrojové vývojové makro-F1. Je oddelená od anglického testu.",
                "size": 15,
                "color": SLATE,
            },
        ],
    )
    notes(
        slide,
        "Presné vývojové skóre: A 0,7396, B 0,7199, C 0,7453. "
        "Pokles na test je 0,0418 pre A a 0,0217 pre B. Jeden seed. A a B sa vyberali na 115 vývojových textoch.",
    )


def development_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Výsledky", "Vybrané podľa vývojových dát.")
    slide.shapes.add_picture(FIGURES["development"], Inches(0.35), Inches(1.45), width=Inches(12.6))
    textbox(
        slide,
        Inches(0.7),
        Inches(5.85),
        Inches(12.0),
        Inches(0.7),
        [
            {
                "text": "A vrcholí v epoche 4 a končí po 7.  B ponecháva epochu 10.  C ponecháva epochu 8.",
                "size": 16,
                "color": SLATE,
            }
        ],
    )
    notes(
        slide,
        "Graf zaokrúhľuje vybrané skóre na 0,740, 0,720 a 0,745. Krivky sú len vývojové. "
        "Krivka C je zdrojová vývojová množina, šesť emócií a iné jazyky.",
    )


def emotion_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Výsledky", "Priemer skrýva slabé emócie.")
    slide.shapes.add_picture(FIGURES["emotions"], Inches(0.35), Inches(1.4), width=Inches(12.6))
    textbox(
        slide,
        Inches(0.7),
        Inches(6.35),
        Inches(12.0),
        Inches(0.55),
        [
            {
                "text": "Najslabšie: hnev v A, hnev v B, prekvapenie v C.",
                "size": 16,
                "color": SLATE,
            }
        ],
    )
    notes(
        slide,
        "A hnev F1 0,561, presnosť 0,441, pokrytie 0,770. Strach v A je 0,797. "
        "B nikdy nepredikuje prekvapenie intenzity 3, takých textov je 37. "
        "C má pri strachu pokrytie 0,198 a 1 239 vynechaných pozitívnych prípadov.",
    )


def comparison_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Výsledky", "Porovnanie s pôvodným anglickým základom.")
    slide.shapes.add_picture(FIGURES["comparison"], Inches(0.45), Inches(1.4), width=Inches(12.4))
    notes(
        slide,
        "Publikovaný test: 0,708, 0,641 a 0,375. Rovnaký predtrénovaný model, iný rozvrh, "
        "výber, príprava a protokol úlohy C. Rozdiel je opisný. "
        "Najlepšie anglické systémy v úlohe A dosiahli makro-F1 0,823.",
    )


def next_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Ďalej", "Tri porovnania, potom kombinácia.")
    items = [
        (TEAL, "ModernBERT", "Novší enkodér, na rovnakých dátach a metrike."),
        (BLUE, "BiLSTM", "Rekurentný model oproti obom enkodérom."),
        (BROWN, "Ansámbel", "Priemer ich pravdepodobností. Váhy sú z vývojových dát."),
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
            {"text": "Stále otvorené", "size": 14, "bold": True, "color": NAVY, "after": 4},
            {
                "text": "Preanotovať GoEmotions do týchto piatich emócií. Natrénovať jeden model naraz na prítomnosť aj intenzitu.",
                "size": 18,
                "color": INK,
            },
        ],
    )
    notes(
        slide,
        "Najprv rovnaké váhy pre RoBERTa a ModernBERT. BiLSTM sa pridá, až keď to podporia vývojové dáta. "
        "Ďalšie rozhodnutia ostávajú na vývojových dátach. Tento test už bol v správe prečítaný.",
    )


def conclusion_slide(prs):
    slide = new_slide(prs)
    chrome(slide, "Záver", "Základný model je hotový.")
    scores = [
        (TEAL, "0,6978", "Makro-F1", "Prítomnosť"),
        (BLUE, "0,6982", "Priemerný Pearson", "Intenzita"),
        (BROWN, "0,4191", "Makro-F1", "Medzijazykový prenos"),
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
        "Reprodukovateľný základ pre všetky tri úlohy",
        "Výber podľa vývojových dát",
        "Test vyhodnotený raz, až po výbere",
        "Porovnávací bod pre etapu 2",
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
        "Etapa 1 dodala referenčné modely a zaznamenané anglické skóre. "
        "A makro-F1 0,6978, B priemerný Pearson 0,6982, C makro-F1 0,4191. "
        "Najlepšie publikované anglické systémy v úlohe A dosiahli 0,823. Jeden seed, 115 vývojových textov.",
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
                "text": "Mykyta Botvinov   ·   Danylo Ovcharenko   ·   Galata Waqwaya Gichile",
                "size": 18,
                "color": RGBColor(0xE7, 0xED, 0xF4),
            },
        ],
    )
    notes(slide, "Záverečná veta. Tu sa končí.")


FIGURES = {}
EMOTION_SK = {
    "anger": "hnev",
    "fear": "strach",
    "joy": "radosť",
    "sadness": "smútok",
    "surprise": "prekvapenie",
}
BASELINE_TEST = {"a": 0.708, "b": 0.641, "c": 0.375}


def _comma(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def _pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _save_fig(fig):
    plt = _pyplot()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    return buffer


def _load_tracks():
    import json
    import zipfile

    if not SUITE_ZIP.is_file():
        raise FileNotFoundError(f"Chýba archív behu: {SUITE_ZIP}")
    specs = {
        "a": ("macro_f1", "f1", "Vývojové makro-F1", "Makro-F1", "F1"),
        "b": ("pearson", "pearson", "Vývojový priemerný Pearson", "Priemerný Pearson", "Pearson"),
        "c": ("macro_f1", "f1", "Zdrojové vývojové makro-F1", "Makro-F1", "F1"),
    }
    tracks = {}
    with zipfile.ZipFile(SUITE_ZIP) as archive:
        for track, (metric, prefix, title, ylabel, per_label) in specs.items():
            history = [
                json.loads(line)
                for line in archive.read(SUITE_PREFIX + f"{track}/epoch_history.jsonl").decode().splitlines()
                if line.strip()
            ]
            metadata = json.loads(archive.read(SUITE_PREFIX + f"{track}/metadata.json"))
            validation = json.loads(archive.read(SUITE_PREFIX + f"{track}/validation_report.json"))
            test = json.loads(archive.read(SUITE_PREFIX + f"{track}/test_report.json"))
            names = test["label_names"]
            tracks[track] = {
                "points": [(float(row["epoch"]), float(row["metrics"][metric])) for row in history],
                "selected": float(validation["epoch"]),
                "stopped": bool(metadata["training"]["stopped_early"]),
                "title": title,
                "ylabel": ylabel,
                "per_label": per_label,
                "labels": [EMOTION_SK[name] for name in names],
                "scores": [float(test["metrics"][f"{prefix}_{name}"]) for name in names],
                "aggregate": float(test["metrics"][metric]),
                "development": float(validation["metrics"][metric]),
                "source_development": validation.get("split") == "source_dev",
            }
    return tracks


def _development_figure(tracks):
    plt = _pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))
    for axis, track in zip(axes, "abc", strict=True):
        series = tracks[track]
        epochs = [epoch for epoch, _ in series["points"]]
        values = [value for _, value in series["points"]]
        axis.plot(epochs, values, color="#1f4e79", marker="o", linewidth=1.6, label="Skóre epochy")
        selected = next(item for item in series["points"] if abs(item[0] - series["selected"]) < 1e-9)
        axis.scatter(
            [selected[0]],
            [selected[1]],
            s=46,
            marker="D",
            color="#c2410c",
            zorder=4,
            label="Vybraný bod",
        )
        axis.annotate(
            f"vybrané\n{_comma(selected[1], 3)}",
            xy=selected,
            xytext=(6, 8),
            textcoords="offset points",
            fontsize=8,
            color="#9a3412",
        )
        if series["stopped"]:
            last_epoch, last_value = series["points"][-1]
            axis.axvline(last_epoch, color="#6b7280", linestyle=":", linewidth=1.2, label="Skoré zastavenie")
            same = abs(last_epoch - selected[0]) < 1e-9
            axis.annotate(
                "skoré zastavenie",
                xy=(last_epoch, last_value),
                xytext=(0, -18 if same else 12),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="#374151",
            )
        low, high = min(values), max(values)
        span = high - low or 0.05
        axis.set_ylim(low - span * 0.15, high + span * 0.28)
        axis.set_xticks(epochs)
        axis.set_xticklabels([f"{epoch:g}" for epoch in epochs])
        axis.set_title(series["title"])
        axis.set_xlabel("Epocha")
        axis.set_ylabel(series["ylabel"])
        axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _pos: _comma(value, 2)))
        axis.grid(axis="y", linestyle=":", color="#d1d5db")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return _save_fig(fig)


def _emotion_figure(tracks):
    plt = _pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.8))
    for axis, letter in zip(axes, "abc", strict=True):
        series = tracks[letter]
        positions = list(range(len(series["labels"])))
        axis.barh(positions, series["scores"], color="#d6c6a5", edgecolor="#8a7a55", height=0.72)
        axis.axvline(series["aggregate"], color="#111827", linestyle="--", linewidth=1.1, label=series["ylabel"])
        low = min([0.0, series["aggregate"], *series["scores"]])
        high = max([0.0, series["aggregate"], *series["scores"]])
        span = high - low or 1.0
        axis.set_xlim(low - span * 0.02, high + span * 0.22)
        for position, score in zip(positions, series["scores"], strict=True):
            axis.text(score + span * 0.02, position, _comma(score, 3), va="center", ha="left", fontsize=9)
        axis.set_yticks(positions)
        axis.set_yticklabels(series["labels"])
        axis.invert_yaxis()
        axis.set_title(f"({letter}) Úloha {letter.upper()}\n{series['per_label']} podľa emócie")
        axis.set_xlabel(f"{series['ylabel']}: {_comma(series['aggregate'], 3)}")
        axis.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _pos: _comma(value, 1)))
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return _save_fig(fig)


def _comparison_figure(tracks):
    plt = _pyplot()
    fig = plt.figure(figsize=(12.6, 4.9))
    fig.suptitle(
        "Upravená referencia, nie presná reprodukcia",
        fontsize=13,
        color="#1f2937",
        y=0.98,
    )
    axis = fig.add_axes((0.02, 0.34, 0.96, 0.56))
    axis.axis("off")
    headers = [
        "Úloha",
        "Metrika",
        "Naše vybrané\nvývojové skóre",
        "Naše testovacie\nskóre",
        "Pôvodný základ\ntest",
        "Rozdiel\ntestu",
    ]
    body = []
    differences = []
    for letter in "abc":
        series = tracks[letter]
        difference = series["aggregate"] - BASELINE_TEST[letter]
        differences.append(difference)
        development = _comma(series["development"], 4)
        if series["source_development"]:
            development += "*"
        body.append(
            [
                letter.upper(),
                series["ylabel"],
                development,
                _comma(series["aggregate"], 4),
                _comma(BASELINE_TEST[letter], 3),
                _comma(difference, 4) if difference < 0 else "+" + _comma(difference, 4),
            ]
        )
    drawn = axis.table(cellText=body, colLabels=headers, loc="center", cellLoc="center")
    drawn.auto_set_font_size(False)
    drawn.set_fontsize(10)
    drawn.scale(1, 2.35)
    for (row_index, column), cell in drawn.get_celld().items():
        cell.set_edgecolor("#d6d3d1")
        cell.set_linewidth(0.6)
        if row_index == 0:
            cell.set_facecolor("#312e81")
            cell.set_text_props(color="white", fontweight="bold")
            cell.set_height(0.22)
            continue
        cell.set_facecolor("#ffffff" if row_index % 2 else "#f5f5f4")
        if column == 5:
            color = "#166534" if differences[row_index - 1] >= 0 else "#991b1b"
            cell.set_text_props(color=color)
    fig.text(
        0.03,
        0.02,
        "\n".join(
            [
                "Vývojové skóre z článku nie sú dostupné.",
                "Hviezdička označuje zdrojové vývojové makro-F1. Nie je priamo porovnateľné s testom cieľového jazyka.",
                "Toto je upravená referenčná implementácia, nie presná reprodukcia.",
                "Rozdiel testu je naše skóre mínus testovacie skóre organizátorov.",
                "Anglický základ organizátorov je A 0,708, B 0,641 a C 0,375 (arXiv:2503.07269, tabuľky 2–4).",
            ]
        ),
        ha="left",
        va="bottom",
        fontsize=9,
        color="#1f2937",
    )
    return _save_fig(fig)


def prepare_figures():
    tracks = _load_tracks()
    FIGURES["development"] = _development_figure(tracks)
    FIGURES["emotions"] = _emotion_figure(tracks)
    FIGURES["comparison"] = _comparison_figure(tracks)


if __name__ == "__main__":
    build()
