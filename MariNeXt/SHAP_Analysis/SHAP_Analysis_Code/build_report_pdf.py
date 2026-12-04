"""Render the Markdown SHAP report (headings, paragraphs, bullets, tables, images) to PDF with reportlab.
Usage: python build_report_pdf.py REPORT.md OUT.pdf"""
import sys, os, re
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                PageBreak, ListFlowable, ListItem, KeepTogether)
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import matplotlib
_fd = os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf')
pdfmetrics.registerFont(TTFont('DV', os.path.join(_fd, 'DejaVuSans.ttf')))
pdfmetrics.registerFont(TTFont('DVB', os.path.join(_fd, 'DejaVuSans-Bold.ttf')))
pdfmetrics.registerFont(TTFont('DVI', os.path.join(_fd, 'DejaVuSans-Oblique.ttf')))
pdfmetrics.registerFont(TTFont('DVM', os.path.join(_fd, 'DejaVuSansMono.ttf')))
from reportlab.lib.fonts import addMapping
addMapping('DV', 0, 0, 'DV'); addMapping('DV', 1, 0, 'DVB'); addMapping('DV', 0, 1, 'DVI'); addMapping('DV', 1, 1, 'DVB')

md_path, out = sys.argv[1:3]
base = os.path.dirname(os.path.abspath(md_path))
ss = getSampleStyleSheet()
body = ParagraphStyle('b', parent=ss['BodyText'], fontName='DV', fontSize=9.5, leading=13.5, spaceAfter=6)
h1 = ParagraphStyle('h1', parent=ss['Heading1'], fontName='DVB', fontSize=18, leading=22, spaceAfter=10, textColor=colors.HexColor('#191919'))
h2 = ParagraphStyle('h2', parent=ss['Heading2'], fontName='DVB', fontSize=14, leading=18, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor('#0e3d7e'))
h3 = ParagraphStyle('h3', parent=ss['Heading3'], fontName='DVB', fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=4)
cap = ParagraphStyle('cap', parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor('#555555'), spaceAfter=10)
cell = ParagraphStyle('cell', parent=body, fontSize=8, leading=10, spaceAfter=0)


def inline(t):
    t = t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    t = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', t)
    t = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'<i>\1</i>', t)
    t = re.sub(r'`(.+?)`', r'<font face="DVM">\1</font>', t)
    t = re.sub(r'\[(.+?)\]\((.+?)\)', r'\1', t)
    return t


story = []
lines = open(md_path, encoding='utf-8').read().split('\n')
i = 0
W = A4[0] - 4 * cm
while i < len(lines):
    ln = lines[i]
    if ln.startswith('# '):
        story.append(Paragraph(inline(ln[2:]), h1))
    elif ln.startswith('## '):
        story.append(Paragraph(inline(ln[3:]), h2))
    elif ln.startswith('### '):
        story.append(Paragraph(inline(ln[4:]), h3))
    elif ln.strip() == '<!-- pagebreak -->':
        story.append(PageBreak())
    elif m := re.match(r'!\[(.*?)\]\((.+?)\)', ln.strip()):
        p = os.path.join(base, m.group(2))
        if os.path.exists(p):
            iw, ih = ImageReader(p).getSize()
            w = W; h = w * ih / iw
            if h > 17 * cm:
                h = 17 * cm; w = h * iw / ih
            story.append(KeepTogether([Image(p, width=w, height=h), Paragraph(inline(m.group(1)), cap)]))
    elif ln.startswith('|'):
        rows = []
        while i < len(lines) and lines[i].startswith('|'):
            if not re.match(r'^\|\s*-', lines[i]):
                rows.append([Paragraph(inline(c.strip()), cell) for c in lines[i].strip('|').split('|')])
            i += 1
        t = Table(rows, repeatRows=1, colWidths=[W / len(rows[0])] * len(rows[0]))
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8f0fb')),
                               ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#cccccc')),
                               ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                               ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]))
        story += [t, Spacer(1, 8)]
        continue
    elif re.match(r'^\s*([-*]|\d+\.)\s', ln):
        items = []
        numbered = bool(re.match(r'^\s*\d+\.', ln))
        while i < len(lines) and re.match(r'^\s*([-*]|\d+\.)\s', lines[i]):
            txt = re.sub(r'^\s*([-*]|\d+\.)\s', '', lines[i])
            i += 1
            while i < len(lines) and lines[i].startswith('  ') and lines[i].strip() and not re.match(r'^\s*([-*]|\d+\.)\s', lines[i]):
                txt += ' ' + lines[i].strip(); i += 1
            items.append(ListItem(Paragraph(inline(txt), body), leftIndent=12))
        story.append(ListFlowable(items, bulletType='1' if numbered else 'bullet', start='1' if numbered else None,
                                  leftIndent=14, bulletFontSize=8))
        continue
    elif ln.strip():
        para = ln.strip()
        while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r'^(#|\||!\[|\s*[-*]\s|\s*\d+\.\s|<!--)', lines[i + 1]):
            i += 1; para += ' ' + lines[i].strip()
        story.append(Paragraph(inline(para), body))
    i += 1


def footer(c, d):
    c.setFont('DV', 8); c.setFillColor(colors.HexColor('#777777'))
    c.drawString(2 * cm, 1.2 * cm, 'MariNeXt SHAP analysis - MADOS validation split')
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f'page {d.page}')


SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                  title='MariNeXt SHAP Analysis Report').build(story, onFirstPage=footer, onLaterPages=footer)
print('ok', out)
