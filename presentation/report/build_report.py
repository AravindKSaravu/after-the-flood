"""Build Final_Report.docx from report_content.py, then export Final_Report.pdf with Word."""
import re
import subprocess
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

import report_content as C

HERE = Path(__file__).parent
FIG = HERE / 'figures'
NAVY = RGBColor(0x12, 0x23, 0x3B)
BLUE = RGBColor(0x2F, 0x6F, 0xA8)


def add_runs(par, text, size=None):
    for part in re.split(r'(\*\*.+?\*\*|\*.+?\*)', text):
        if not part:
            continue
        if part.startswith('**'):
            r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith('*'):
            r = par.add_run(part[1:-1]); r.italic = True
        else:
            r = par.add_run(part)
        if size:
            r.font.size = Pt(size)


def shade(cell, hex_fill):
    tc = cell._tc.get_or_add_tcPr()
    sh = OxmlElement('w:shd'); sh.set(qn('w:val'), 'clear'); sh.set(qn('w:color'), 'auto'); sh.set(qn('w:fill'), hex_fill)
    tc.append(sh)


def caption(doc, text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    add_runs(p, text, size=9)
    for r in p.runs:
        r.italic = True if not r.bold else r.italic
    return p


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(1)
    sec.top_margin = sec.bottom_margin = Inches(0.9)
    st = doc.styles['Normal']; st.font.name = 'Calibri'; st.font.size = Pt(11)
    st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.1
    for name, size in (('Heading 1', 14), ('Heading 2', 12)):
        h = doc.styles[name]; h.font.name = 'Calibri'; h.font.size = Pt(size); h.font.bold = True
        h.font.color.rgb = NAVY if name == 'Heading 1' else BLUE
        h.paragraph_format.space_before = Pt(12 if name == 'Heading 1' else 8); h.paragraph_format.space_after = Pt(4)
        h.element.rPr.rFonts.set(qn('w:asciiTheme'), 'minorHAnsi') if h.element.rPr is not None else None

    t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run(C.TITLE); r.bold = True; r.font.size = Pt(17); r.font.color.rgb = NAVY
    a = doc.add_paragraph(); a.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = a.add_run(C.AUTHOR); r.font.size = Pt(12); r.bold = True
    m = doc.add_paragraph(); m.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = m.add_run(C.META); r.font.size = Pt(10); r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    h = doc.add_paragraph(); r = h.add_run('Abstract'); r.bold = True; r.font.color.rgb = NAVY
    p = doc.add_paragraph(); p.paragraph_format.left_indent = Inches(0.3); p.paragraph_format.right_indent = Inches(0.3)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_runs(p, C.ABSTRACT, size=10)

    def render(blocks):
      for b in blocks:
          kind = b[0]
          if kind == 'h1':
              doc.add_heading(b[1], level=1)
          elif kind == 'h2':
              doc.add_heading(b[1], level=2)
          elif kind == 'p':
              p = doc.add_paragraph(); add_runs(p, b[1])
          elif kind == 'bullets':
              for item in b[1]:
                  p = doc.add_paragraph(style='List Bullet'); add_runs(p, item)
                  p.paragraph_format.space_after = Pt(3)
          elif kind == 'numbered':
              for n, item in enumerate(b[1], 1):
                  p = doc.add_paragraph(); add_runs(p, f'{n}.	' + item)
                  pf = p.paragraph_format; pf.left_indent = Inches(0.3); pf.first_line_indent = Inches(-0.3)
                  pf.tab_stops.add_tab_stop(Inches(0.3)); pf.space_after = Pt(3)
          elif kind == 'code':
              for line in b[1].split(chr(10)):
                  p = doc.add_paragraph(); pf = p.paragraph_format
                  pf.space_after = Pt(0); pf.space_before = Pt(0); pf.left_indent = Inches(0.2); pf.line_spacing = 1.0
                  r = p.add_run(line if line else ' '); r.font.name = 'Consolas'; r.font.size = Pt(8)
                  r._element.rPr.rFonts.set(qn('w:eastAsia'), 'Consolas')
                  ppr = p._p.get_or_add_pPr(); sh = OxmlElement('w:shd')
                  sh.set(qn('w:val'), 'clear'); sh.set(qn('w:color'), 'auto'); sh.set(qn('w:fill'), 'F2F4F7'); ppr.append(sh)
              doc.add_paragraph().paragraph_format.space_after = Pt(0)
          elif kind == 'eq':
              p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
              r = p.add_run(b[1]); r.italic = True; r.font.name = 'Cambria Math'
          elif kind == 'fig':
              _, f, cap, w = b
              p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
              p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(2)
              p.add_run().add_picture(str(FIG / f), width=Inches(w))
              caption(doc, cap)
          elif kind == 'table':
              _, cap, header, rows = b
              cp = doc.add_paragraph(); cp.paragraph_format.keep_with_next = True; cp.paragraph_format.space_after = Pt(3)
              add_runs(cp, cap, size=9)
              tbl = doc.add_table(rows=1, cols=len(header)); tbl.style = 'Table Grid'
              tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
              for i, txt in enumerate(header):
                  cell = tbl.rows[0].cells[i]; cell.text = ''
                  rr = cell.paragraphs[0].add_run(txt); rr.bold = True; rr.font.size = Pt(9)
                  rr.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF); shade(cell, '12233B')
              for row in rows:
                  cells = tbl.add_row().cells
                  for i, txt in enumerate(row):
                      cells[i].text = ''
                      rr = cells[i].paragraphs[0].add_run(txt); rr.font.size = Pt(9)
              for ri, row in enumerate(tbl.rows):
                  trpr = row._tr.get_or_add_trPr(); cs = OxmlElement('w:cantSplit'); trpr.append(cs)
                  for cell in row.cells:
                      pf = cell.paragraphs[0].paragraph_format; pf.space_after = Pt(1)
                      pf.keep_with_next = ri < len(tbl.rows) - 1
              doc.add_paragraph().paragraph_format.space_after = Pt(2)

    render(C.BLOCKS)
    doc.add_heading('References', level=1)
    for i, ref in enumerate(C.REFERENCES, 1):
        p = doc.add_paragraph(); p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.3); p.paragraph_format.space_after = Pt(2)
        add_runs(p, f'[{i}] {ref}', size=9.5)

    render(C.APPENDIX)

    # page numbers in footer
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run()
    for tag, txt in (('begin', None), (None, 'PAGE'), ('end', None)):
        if tag:
            el = OxmlElement('w:fldChar'); el.set(qn('w:fldCharType'), tag)
        else:
            el = OxmlElement('w:instrText'); el.set(qn('xml:space'), 'preserve'); el.text = txt
        run._r.append(el)

    out = HERE / 'Final_Report.docx'
    doc.save(out)
    return out


def to_pdf(docx_path):
    pdf = docx_path.with_suffix('.pdf')
    ps = (f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
          f"$d = $w.Documents.Open('{docx_path}'); $d.ExportAsFixedFormat('{pdf}', 17); "
          f"$n = $d.ComputeStatistics(2); $d.Close(0); $w.Quit(); \"pages=$n\"")
    print(subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True).stdout.strip())
    return pdf


if __name__ == '__main__':
    d = build()
    print(d, to_pdf(d).exists())
