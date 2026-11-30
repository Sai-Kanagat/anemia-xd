"""Build manuscript_main.docx from manuscript_main.md with figures embedded. Needs python-docx."""
import re, sys, os
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "manuscript_main.md")
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "manuscript_main.docx")

doc = Document()
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.5)

def inline(p, text):
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not part: continue
        if part.startswith("**"): p.add_run(part[2:-2]).bold = True
        elif part.startswith("*"): p.add_run(part[1:-1]).italic = True
        else: p.add_run(part)

lines = open(src, encoding="utf-8").read().splitlines()
i = 0
while i < len(lines):
    ln = lines[i].rstrip()
    if not ln or ln == "---":
        i += 1; continue
    m = re.match(r"!\[(.*)\]\((.*)\)", ln)
    if m:
        doc.add_picture(os.path.join(ROOT, m.group(2)), width=Cm(16))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_text = m.group(1)
        if not cap_text: i += 1; continue
        cap = doc.add_paragraph()
        head, _, rest = cap_text.partition(". ")
        cap.add_run(head + ". ").bold = True; cap.add_run(rest).font.size = Pt(10)
        i += 1; continue
    if ln.startswith("#"):
        lvl = len(ln) - len(ln.lstrip("#"))
        doc.add_heading(ln.lstrip("# ").strip(), level=0 if lvl == 1 else lvl - 1)
        i += 1; continue
    if ln.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            cells = [c.strip() for c in lines[i].strip("|").split("|")]
            if not all(re.fullmatch(r"-+", c) for c in cells): rows.append(cells)
            i += 1
        t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
        for r, row in enumerate(rows):
            for c, val in enumerate(row):
                t.cell(r, c).text = val
                if r == 0:
                    for run in t.cell(r, c).paragraphs[0].runs: run.bold = True
        continue
    if ln.startswith("- "):
        inline(doc.add_paragraph(style="List Bullet"), ln[2:]); i += 1; continue
    m = re.match(r"(\d+)\. (.*)", ln)
    if m:
        p = doc.add_paragraph(); inline(p, ln); p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6); i += 1; continue
    inline(doc.add_paragraph(), ln); i += 1

doc.save(out); print("wrote", out)
