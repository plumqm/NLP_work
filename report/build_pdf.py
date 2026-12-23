"""Render the Markdown report with an embedded CJK-capable CID font."""

from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).parent
pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
base = ParagraphStyle(
    "normal", fontName="STSong-Light", fontSize=10.4, leading=17.6, spaceAfter=8
)
title = ParagraphStyle(
    "title", parent=base, fontSize=17, leading=25, alignment=TA_CENTER, spaceAfter=18
)
subtitle = ParagraphStyle(
    "subtitle", parent=base, fontSize=10.5, alignment=TA_CENTER, spaceAfter=18
)
h1 = ParagraphStyle(
    "h1",
    parent=base,
    fontSize=13.2,
    leading=21,
    spaceBefore=16,
    spaceAfter=9,
    textColor=colors.HexColor("#1D527D"),
)
h2 = ParagraphStyle(
    "h2",
    parent=base,
    fontSize=11.4,
    leading=18,
    spaceBefore=11,
    spaceAfter=7,
    textColor=colors.HexColor("#1D527D"),
)
cell = ParagraphStyle("cell", parent=base, fontSize=8.5, leading=12, spaceAfter=0)


def clean(text):
    return escape(text.replace("**", "").replace("`", ""))


flow = []
lines = (ROOT / "技术报告.md").read_text().splitlines()
i = 0
while i < len(lines):
    line = lines[i].strip()
    if not line:
        i += 1
        continue
    if line.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            values = [x.strip() for x in lines[i].strip().strip("|").split("|")]
            if not all(set(v) <= set("-: ") for v in values):
                rows.append(values)
            i += 1
        count = len(rows[0])
        width = (17.2 * cm) / count
        t = Table(
            [[Paragraph(clean(v), cell) for v in row] for row in rows],
            colWidths=[width] * count,
            repeatRows=1,
            hAlign="CENTER",
        )
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E7F0F7")),
                    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#AFC2D2")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        flow.extend([t, Spacer(1, 8)])
        continue
    if line.startswith("# "):
        style = title
        text = line[2:]
    elif line.startswith("## "):
        style = h1
        text = line[3:]
    elif line.startswith("### "):
        style = h2
        text = line[4:]
    elif line == "自然语言理解课程设计技术报告":
        style = subtitle
        text = line
    else:
        style = base
        text = line
        while (
            i + 1 < len(lines)
            and lines[i + 1].strip()
            and not lines[i + 1].strip().startswith(("#", "|"))
        ):
            i += 1
            text += " " + lines[i].strip()
    flow.append(Paragraph(clean(text), style))
    i += 1


def decorate(canvas, doc):
    canvas.setStrokeColor(colors.HexColor("#6D9DBB"))
    canvas.line(2 * cm, 28 * cm, 19 * cm, 28 * cm)
    canvas.setFont("STSong-Light", 8)
    canvas.setFillColor(colors.HexColor("#667A8B"))
    canvas.drawString(2 * cm, 28.25 * cm, "自然语言理解课程设计")
    canvas.drawRightString(19 * cm, 1.3 * cm, str(doc.page))


SimpleDocTemplate(
    str(ROOT / "技术报告.pdf"),
    pagesize=(21 * cm, 29.7 * cm),
    leftMargin=1.9 * cm,
    rightMargin=1.9 * cm,
    topMargin=2.1 * cm,
    bottomMargin=2.0 * cm,
    title="中文金融问句匹配方法比较",
).build(flow, onFirstPage=decorate, onLaterPages=decorate)
