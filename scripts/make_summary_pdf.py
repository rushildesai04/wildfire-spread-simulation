# ruff: noqa: E501  (summary prose: long string literals are easier to edit unbroken)
"""Render the one-page-ish project summary PDF (docs/PROJECT_SUMMARY_<date>.pdf).

The content is written by hand below (numbers copied from docs/RESULTS.md and
docs/JEPA_PROBE.md); update it when results change. reportlab is not a project dependency,
so run it in a throwaway environment with the project's Python:

    uv run --no-project --python .venv/bin/python --with reportlab \
        python scripts/make_summary_pdf.py docs/PROJECT_SUMMARY_2026-11-17.pdf

Uses the DejaVu Sans fonts from /usr/share/fonts (present on the cluster).
"""

import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

F = "/usr/share/fonts/dejavu-sans-fonts/"
pdfmetrics.registerFont(TTFont("DV", F + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", F + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB")

ACCENT = colors.HexColor("#B4441C")
INK = colors.HexColor("#222222")
MUTED = colors.HexColor("#666666")

title = ParagraphStyle("t", fontName="DVB", fontSize=18, leading=22, textColor=INK, spaceAfter=2)
sub = ParagraphStyle("s", fontName="DV", fontSize=9.5, leading=12, textColor=MUTED, spaceAfter=10)
h2 = ParagraphStyle(
    "h2", fontName="DVB", fontSize=12.5, leading=16, textColor=ACCENT, spaceBefore=7, spaceAfter=3
)
body = ParagraphStyle(
    "b", fontName="DV", fontSize=9, leading=11.8, textColor=INK, alignment=TA_LEFT
)
cell = ParagraphStyle("c", fontName="DV", fontSize=8.5, leading=10.5, textColor=INK)
cellb = ParagraphStyle("cb", parent=cell, fontName="DVB")


def bullets(items, numbered=False):
    return ListFlowable(
        [ListItem(Paragraph(t, body), leftIndent=12) for t in items],
        bulletType="1" if numbered else "bullet",
        start="1" if numbered else None,
        bulletFontName="DV",
        bulletFontSize=8 if not numbered else 9,
        leftIndent=14,
        bulletOffsetY=-1 if not numbered else 0,
        spaceBefore=1,
    )


def table(rows, widths):
    data = [[Paragraph(c, cellb if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3E3DC")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
                ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#DDDDDD")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return t


s = []
s.append(Paragraph("Multimodal Wildfire Spread Prediction", title))
s.append(
    Paragraph(
        "Project summary as of 17 November 2026 · NYU Computer Vision, Fall 2026 · "
        "branch <b>feature/multimodal-fusion-experiments</b>",
        sub,
    )
)

s.append(Paragraph("Goal", h2))
s.append(
    Paragraph(
        "Predict where a wildfire will be burning in the next 24 hours from satellite imagery, terrain, "
        "fuels, weather and the current fire, and compare learned models with physics simulators and "
        "hybrids of the two. Five research questions:",
        body,
    )
)
s.append(
    bullets(
        [
            "Do learned satellite features add anything beyond engineered variables?",
            "Does spatial multimodal learning beat a per-pixel model?",
            "How do physics, learned and hybrid models compare?",
            "Does per-modality fusion beat early fusion?",
            "Does our self-supervised JEPA encoder help?",
        ],
        numbered=True,
    )
)

s.append(Paragraph("Data and pipeline", h2))
s.append(
    bullets(
        [
            "<b>Dataset:</b> started with 25 California fires (125 scenes); now <b>70 fires, about 343 scenes, "
            "7 western US regions</b>, so a held-out-region test is possible.",
            "<b>Inputs:</b> Sentinel-2 imagery and Prithvi features, terrain, LANDFIRE fuels, HRRR weather, "
            "fire history, and current VIIRS fire detections.",
            "<b>Target:</b> VIIRS fire detections in the next 24 hours.",
            "<b>Leakage rules:</b> a fire's scenes never appear in both train and test; train scenes within "
            "20 km of a test scene are removed; normalisation and PCA are fitted on training scenes only.",
            "<b>Three test splits:</b> held-out fire, held-out year, held-out region.",
        ]
    )
)

s.append(Paragraph("Models compared", h2))
s.append(
    bullets(
        [
            "<b>Baselines:</b> current fire unchanged (persistence), current fire buffered by 480 m (the "
            "reference), a tuned buffer, a wind-stretched buffer.",
            "<b>Physics simulators:</b> pyretechnics, ELMFIRE and FARSITE, run on every test scene.",
            "<b>Learned models:</b> per-pixel logistic; U-Net (with Prithvi features, raw optical, or neither); "
            "fusion model with one encoder per modality and weather conditioning; hybrid U-Net with a physics "
            "forecast as input; JEPA variants.",
            "<b>ours_ca:</b> our learned fire-spread automaton, which learns rate-of-spread equations end to end.",
            "<b>Multimodal JEPA:</b> our self-supervised encoder, pretrained without labels.",
        ]
    )
)

s.append(Paragraph("Results so far (25-fire run, held-out fire split)", h2))
s.append(
    Paragraph(
        "Mean over 8 test fires; new-burn IoU scores only cells not already burning; far-front IoU only "
        "cells more than 500 m from the current fire.",
        body,
    )
)
s.append(Spacer(1, 4))
s.append(
    KeepTogether(
        [
            table(
                [
                    ["Model", "Type", "IoU", "New-burn IoU", "Far-front IoU"],
                    ["ours_ca", "learned", "0.196", "0.137", "0.005"],
                    ["U-Net", "learned", "0.175", "0.133", "0.079"],
                    ["U-Net + Prithvi", "learned", "0.179", "0.132", "0.074"],
                    ["Persistence + 480 m (reference)", "baseline", "0.183", "0.132", "0.000"],
                    ["Fusion", "learned", "0.177", "0.131", "0.070"],
                    ["Hybrid (physics input)", "learned", "0.182", "0.128", "0.069"],
                    ["FARSITE", "physics", "0.159", "0.117", "0.064"],
                    ["pyretechnics", "physics", "0.152", "0.111", "0.062"],
                    ["ELMFIRE", "physics", "0.134", "0.098", "0.061"],
                    ["Per-pixel logistic", "learned", "0.105", "0.080", "0.054"],
                ],
                [2.4 * inch, 0.9 * inch, 0.8 * inch, 1.1 * inch, 1.1 * inch],
            )
        ]
    )
)
s.append(Spacer(1, 6))
s.append(
    bullets(
        [
            "<b>Almost nothing beats the buffered reference.</b> New-burn IoU sits between about 0.10 and 0.14, "
            "and the differences fall inside the uncertainty from having only 8 test fires.",
            "<b>ours_ca has the best overall IoU (0.196)</b> and ties for the best new-burn IoU, but none of its "
            "gains are statistically distinguishable from the baseline.",
            "<b>Learned models do best on far-front spread</b>, where buffers score 0 (U-Net 0.079 vs about 0.06 "
            "for physics).",
            "<b>Uncalibrated physics does worst:</b> ELMFIRE is significantly below the reference; the per-pixel "
            "logistic model is significantly worse still.",
        ]
    )
)

s.append(Paragraph("JEPA encoder", h2))
s.append(
    Paragraph(
        "A linear probe predicts fuel family and canopy cover well from the JEPA features, but without "
        "access to the fuels layer it barely beats the raw inputs. A rank check added on 17 November found "
        "<b>no collapse</b>: the encoder uses about 83 of its 192 dimensions, almost three times the raw "
        "inputs, so a SIGReg/VICReg regulariser is not needed to prevent collapse.",
        body,
    )
)
s.append(Spacer(1, 4))
s.append(
    table(
        [
            ["Split", "Raw inputs (no fuels)", "JEPA, fuels hidden", "JEPA, all modalities"],
            ["fire", "29.8 (30 of 46 dims)", "84.4 (82 of 192)", "84.1 (82 of 192)"],
            ["year", "30.7 (30 of 46)", "81.8 (78 of 192)", "82.3 (79 of 192)"],
            ["region", "30.2 (30 of 46)", "82.9 (80 of 192)", "83.4 (81 of 192)"],
        ],
        [0.9 * inch, 1.8 * inch, 1.8 * inch, 1.8 * inch],
    )
)
s.append(
    Paragraph(
        "Effective rank, mean of 3 seeds; in brackets, directions holding 99 % of the variance.",
        ParagraphStyle("n", parent=body, fontSize=8, textColor=MUTED, spaceBefore=3),
    )
)

s.append(Paragraph("Done on 17 November", h2))
s.append(
    bullets(
        [
            "<b>Significance tests:</b> each research-question comparison now gets a paired permutation test "
            "over fires, with Holm correction across the fixed set of 13 comparisons per split.",
            "<b>Embedding-rank check in the JEPA probe</b> (docs/JEPA_PROBE.md).",
            "All committed and pushed.",
        ]
    )
)

s.append(Paragraph("In progress on the cluster", h2))
s.append(
    bullets(
        [
            "<b>35056:</b> finishing training on the 70-fire region split; waiting for an A100 (estimated start "
            "about 01:57 UTC on 18 November).",
            "<b>35057:</b> evaluation and the new docs/RESULTS.md with the significance tests, after 35056.",
            "<b>35058:</b> modality ablations, after 35056.",
            "<b>GPU budget:</b> about 6 of 300 GPU hours used.",
        ]
    )
)

s.append(Paragraph("Open next steps", h2))
s.append(
    bullets(
        [
            "Read the 70-fire results and check whether any research-question comparison survives the correction.",
            "Hybrid with physics as a training signal (auxiliary loss or soft label), not just as an input.",
            "Calibrated physics: fit one rate-of-spread factor per simulator on training fires.",
            "Multi-horizon evaluation (24, 48 and 72 hours), and attribution maps for the demo.",
            "Polish the demo (web/demo/) around a showcase fire.",
            "Tidy stale docs: docs/NEXT_STEPS.md still lists the demo and fusion as not started.",
        ],
        numbered=True,
    )
)

s.append(
    KeepTogether(
        [
            Paragraph("Main caveats", h2),
            Paragraph(
                "Labels are satellite fire detections rather than mapped perimeters; test sets are small (8 to 10 "
                "fires per split in the 25-fire run); the physics models are not calibrated per fire.",
                body,
            ),
        ]
    )
)


def footer(c, d):
    c.saveState()
    c.setFont("DV", 8)
    c.setFillColor(MUTED)
    c.drawRightString(letter[0] - 0.75 * inch, 0.5 * inch, f"Page {d.page}")
    c.restoreState()


SimpleDocTemplate(
    sys.argv[1],
    pagesize=letter,
    leftMargin=0.75 * inch,
    rightMargin=0.75 * inch,
    topMargin=0.7 * inch,
    bottomMargin=0.75 * inch,
    title="Wildfire Project Summary",
    author="Wildfire spread project",
).build(s, onFirstPage=footer, onLaterPages=footer)
