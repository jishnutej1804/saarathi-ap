"""Create a sample government-circular PDF to demonstrate live upload during the pitch.
Run:  python scripts/make_demo_pdf.py   -> demo_upload/AP_Heatwave_Advisory_2026.pdf
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parents[1] / "demo_upload" / "AP_Heatwave_Advisory_2026.pdf"

TEXT = """Title: Heatwave Advisory for Schools 2026 (Sample Circular)
Domain: education
Department: School Education Department, Andhra Pradesh (SAMPLE for demonstration)
Effective-Date: 2026-03-20
---
## School timings during heatwave
From 1 April 2026, all government and private schools will function as half-day schools from 7:30 am to 11:30 am
until the last working day before summer vacation.
## Water bells
Schools must ring a water bell three times a day at 8:30 am, 9:45 am and 11:00 am so that students drink water.
## ORS corners
Every school must keep an ORS corner with ORS packets and drinking water. Students showing signs of heat
exhaustion must be shifted to a shaded room and the parents and the nearest PHC informed."""

if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    styles = getSampleStyleSheet()
    story = []
    for line in TEXT.splitlines():
        story += [Paragraph(line.replace("&", "&amp;"), styles["BodyText"]), Spacer(1, 4)]
    SimpleDocTemplate(str(OUT), pagesize=A4).build(story)
    print(f"Wrote {OUT}")
