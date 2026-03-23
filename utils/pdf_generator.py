"""
PDF Generator: Creates shift handover reports using reportlab.
Generates a professional PDF with machine status, alerts, work orders, and pending tasks.
"""
from __future__ import annotations
import io
from datetime import datetime
from typing import List, Dict, Any

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT


# ── Colour palette ────────────────────────────────────────────────────────────
BLUE_DARK   = colors.HexColor("#1A237E")
BLUE_MED    = colors.HexColor("#1565C0")
GREEN       = colors.HexColor("#2E7D32")
AMBER       = colors.HexColor("#E65100")
RED         = colors.HexColor("#B71C1C")
LIGHT_GREY  = colors.HexColor("#F5F5F5")
MID_GREY    = colors.HexColor("#E0E0E0")


def _risk_color(risk: str) -> colors.Color:
    return {
        "Low":    GREEN,
        "Medium": AMBER,
        "High":   RED,
    }.get(risk, colors.black)


def generate_shift_report(
    machines_df,
    alerts: List[Dict[str, Any]],
    work_orders: List[Dict[str, Any]],
    pending_tasks: List[str],
    shift_name: str = "Day Shift",
    plant_name: str = "Navomesh Manufacturing Plant",
) -> bytes:
    """
    Generate a PDF shift handover report.

    Args:
        machines_df: Latest machine snapshot DataFrame
        alerts:      List of inventory/risk alert dicts
        work_orders: List of work-order dicts
        pending_tasks: List of pending task strings
        shift_name:  e.g. "Day Shift"
        plant_name:  Plant identifier

    Returns:
        PDF as bytes (ready for Streamlit download_button)
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        topMargin=1.5 * cm, bottomMargin=1.5 * cm,
        leftMargin=2 * cm, rightMargin=2 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "Title", parent=styles["Heading1"],
        textColor=BLUE_DARK, fontSize=18, spaceAfter=6,
        alignment=TA_CENTER,
    )
    sub_style = ParagraphStyle(
        "Sub", parent=styles["Normal"],
        textColor=BLUE_MED, fontSize=10, alignment=TA_CENTER,
    )
    section_style = ParagraphStyle(
        "Section", parent=styles["Heading2"],
        textColor=BLUE_MED, fontSize=13, spaceBefore=14, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=9, leading=14,
    )
    small_style = ParagraphStyle(
        "Small", parent=styles["Normal"], fontSize=8, leading=12,
    )

    story = []

    # ── Header ───────────────────────────────────────────────────────────────
    story.append(Paragraph("🏭 GenAI Predictive Maintenance Agent", title_style))
    story.append(Paragraph(f"{plant_name} — Shift Handover Report", sub_style))
    story.append(Spacer(1, 0.3 * cm))
    now = datetime.now().strftime("%Y-%m-%d  %H:%M")
    story.append(Paragraph(
        f"Shift: <b>{shift_name}</b> &nbsp;|&nbsp; Generated: <b>{now}</b>",
        sub_style,
    ))
    story.append(HRFlowable(width="100%", thickness=1, color=BLUE_MED))
    story.append(Spacer(1, 0.4 * cm))

    # ── Machine Summary Table ─────────────────────────────────────────────────
    story.append(Paragraph("1. Machine Status Summary", section_style))

    if machines_df is not None and not machines_df.empty:
        latest = (
            machines_df
            .sort_values("timestamp")
            .groupby("machine_id")
            .last()
            .reset_index()
        )
        tdata = [["Machine ID", "Name", "Type", "Zone", "Risk", "Op. Hours", "Failures"]]
        for _, row in latest.iterrows():
            tdata.append([
                row.get("machine_id", ""),
                row.get("machine_name", ""),
                row.get("machine_type", ""),
                row.get("location", ""),
                row.get("risk_level", ""),
                str(int(row.get("operating_hours", 0))),
                row.get("failure_type", "No Failure"),
            ])

        col_widths = [1.4 * cm, 3 * cm, 3.2 * cm, 1.6 * cm, 1.5 * cm, 1.8 * cm, 3.5 * cm]
        t = Table(tdata, colWidths=col_widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0), BLUE_DARK),
            ("TEXTCOLOR",   (0, 0), (-1, 0), colors.white),
            ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",    (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT_GREY, colors.white]),
            ("GRID",        (0, 0), (-1, -1), 0.3, MID_GREY),
            ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
            ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING",  (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        # Colour risk cells
        for i, (_, row) in enumerate(latest.iterrows(), start=1):
            rc = _risk_color(row.get("risk_level", "Low"))
            t.setStyle(TableStyle([("TEXTCOLOR", (4, i), (4, i), rc),
                                   ("FONTNAME",  (4, i), (4, i), "Helvetica-Bold")]))
        story.append(t)
    else:
        story.append(Paragraph("No machine data available.", body_style))

    story.append(Spacer(1, 0.5 * cm))

    # ── Alerts ───────────────────────────────────────────────────────────────
    story.append(Paragraph("2. Active Alerts", section_style))
    if alerts:
        for a in alerts:
            story.append(Paragraph(
                f"⚠️  <b>{a.get('type','Alert')}:</b> {a.get('message','—')}",
                body_style,
            ))
            story.append(Spacer(1, 0.15 * cm))
    else:
        story.append(Paragraph("✅ No active alerts at handover time.", body_style))

    story.append(Spacer(1, 0.4 * cm))

    # ── Work Orders ───────────────────────────────────────────────────────────
    story.append(Paragraph("3. Work Orders Issued This Shift", section_style))
    if work_orders:
        for i, wo in enumerate(work_orders, 1):
            items = [
                [f"Work Order #{i}", wo.get("machine_id", "—")],
                ["Technician:",     wo.get("technician", "—")],
                ["Time Estimate:",  wo.get("time_estimate", "—")],
                ["Tools:",          wo.get("tools", "—")],
                ["Safety Steps:",   wo.get("safety_steps", "—")],
                ["Notes:",          wo.get("reference_notes", "—")],
            ]
            t = Table(items, colWidths=[3 * cm, 13 * cm])
            t.setStyle(TableStyle([
                ("BACKGROUND",  (0, 0), (0, 0), BLUE_MED),
                ("TEXTCOLOR",   (0, 0), (0, 0), colors.white),
                ("FONTNAME",    (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE",    (0, 0), (-1, -1), 8),
                ("FONTNAME",    (0, 0), (0, 0), "Helvetica-Bold"),
                ("GRID",        (0, 0), (-1, -1), 0.3, MID_GREY),
                ("VALIGN",      (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING",  (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            story.append(KeepTogether([t, Spacer(1, 0.3 * cm)]))
    else:
        story.append(Paragraph("No work orders issued this shift.", body_style))

    story.append(Spacer(1, 0.4 * cm))

    # ── Pending Tasks ─────────────────────────────────────────────────────────
    story.append(Paragraph("4. Pending Tasks for Next Shift", section_style))
    if pending_tasks:
        for task in pending_tasks:
            story.append(Paragraph(f"• {task}", body_style))
    else:
        story.append(Paragraph("No pending tasks.", body_style))

    story.append(Spacer(1, 0.5 * cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=MID_GREY))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(
        "This report was automatically generated by the GenAI Predictive Maintenance Agent. "
        "All predictions are AI-assisted and should be verified by qualified technicians.",
        small_style,
    ))

    doc.build(story)
    return buffer.getvalue()
