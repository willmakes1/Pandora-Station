"""Local, reusable publication builders. No network, shell execution or overwrite.

Specifications are deliberately explicit: unknown fields and unsupported blocks
raise rather than disappearing from the output. A successful readback proves a
parseable file, not attractive layout, factual correctness, or Office pagination.
Optional dependencies are imported only for the format being used.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path, PurePosixPath
import hashlib
import html
import math
import os
import re
import stat
import tempfile
import zipfile


FORMATS = frozenset({'pdf', 'docx', 'pptx'})
MAX_TEXT = 100_000
MAX_ITEMS = 1000
THEME = {'primary': '254E70', 'text': '202B33', 'muted': '607080',
         'background': 'FFFFFF', 'font': 'sans', 'page_size': 'A4'}


def _object(value, allowed, required=(), label='object'):
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be an object')
    unknown = set(value) - set(allowed)
    missing = set(required) - set(value)
    if unknown or missing:
        raise ValueError(f'{label}: unsupported fields {sorted(unknown)!r}; missing fields {sorted(missing)!r}')
    return value


def _text(value, label='text', *, empty=True):
    if not isinstance(value, str) or len(value) > MAX_TEXT or (not empty and not value.strip()):
        raise ValueError(f'{label} must be a string of at most {MAX_TEXT} characters')
    # XML 1.0 character range; do not let a writer silently drop invalid input.
    if any(not (c in '\t\n\r' or 0x20 <= ord(c) <= 0xD7FF or
                0xE000 <= ord(c) <= 0xFFFD or 0x10000 <= ord(c) <= 0x10FFFF) for c in value):
        raise ValueError(f'{label} contains an unsupported control or Unicode character')
    return value


def _array(value, label, *, minimum=0, maximum=MAX_ITEMS):
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise ValueError(f'{label} must be a list with {minimum}..{maximum} items')
    return value


def _number(value, label, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    if low is not None and value < low or high is not None and value > high:
        raise ValueError(f'{label} is outside the supported range')
    return value


def _relative(value):
    _text(value, 'local asset path', empty=False)
    if '\\' in value or ':' in value or '?' in value or '#' in value:
        raise ValueError('Use a relative local path with forward slashes, without URLs')
    parts = value.split('/')
    if value.startswith('/') or any(p in {'', '.', '..'} for p in parts):
        raise ValueError('Path must stay relative to the asset root without traversal')
    return PurePosixPath(value)


def _local_path(root, value):
    relative = _relative(value)
    path = Path(root).joinpath(*relative.parts)
    root_info = Path(root).lstat()
    if Path(root).is_symlink() or getattr(root_info, 'st_file_attributes', 0) & 0x400 or not stat.S_ISDIR(root_info.st_mode):
        raise ValueError('Asset root must be a regular directory without reparse points')
    resolved_root = Path(root).resolve(strict=True)
    current = Path(root)
    for part in relative.parts:
        current = current / part
        if current.is_symlink() or (current.exists() and getattr(current.lstat(), 'st_file_attributes', 0) & 0x400):
            raise ValueError('Asset paths cannot contain symbolic links or reparse points')
    if not path.resolve().is_relative_to(resolved_root):
        raise ValueError('Asset path escapes its root')
    return path


def _image(value, root, *, block=False):
    _object(value, {'type', 'path', 'caption', 'width_inches'} if block else
            {'path', 'caption', 'width_inches'}, ('path',), 'image')
    path = _local_path(root, value['path'])
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > 32 * 1024**2:
        raise ValueError('Image must be an existing local file of at most 32 MiB')
    from PIL import Image
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(descriptor, 'rb') as source:
        opened = os.fstat(source.fileno())
        if (opened.st_dev, opened.st_ino, opened.st_size) != (before.st_dev, before.st_ino, before.st_size) or opened.st_nlink != 1:
            raise ValueError('Image changed while opening')
        data = source.read(32 * 1024**2 + 1)
        after = os.fstat(source.fileno())
    if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns) or len(data) != opened.st_size:
        raise ValueError('Image changed while reading')
    with Image.open(BytesIO(data)) as im:
        if im.format not in {'PNG', 'JPEG'} or im.width * im.height > 25_000_000:
            raise ValueError('Use PNG/JPEG images of at most 25 million pixels')
        width, height = im.size
        im.verify()
    result = dict(value, _bytes=data, _width=width, _height=height)
    if 'caption' in value:
        _text(value['caption'], 'image caption')
    if 'width_inches' in value:
        _number(value['width_inches'], 'image width_inches', .1, 20)
    return result


def _cell(value):
    if value is None:
        return ''
    if isinstance(value, str):
        return _text(value, 'table cell')
    if isinstance(value, bool):
        return 'true' if value else 'false'
    _number(value, 'table cell')
    return str(value)


def _table(value, *, block=False):
    _object(value, {'type', 'headers', 'rows', 'caption'} if block else
            {'headers', 'rows', 'caption'}, ('rows',), 'table')
    rows = [_array(row, 'table row', minimum=1, maximum=40)
            for row in _array(value['rows'], 'table rows', minimum=1)]
    columns = len(rows[0])
    if any(len(row) != columns for row in rows):
        raise ValueError('Table rows must have the same number of columns')
    result = dict(value, rows=[[_cell(c) for c in row] for row in rows])
    if 'headers' in value:
        headers = _array(value['headers'], 'table headers', minimum=columns, maximum=columns)
        result['headers'] = [_text(h, 'table header') for h in headers]
    if 'caption' in value:
        _text(value['caption'], 'table caption')
    return result


def _chart(value):
    _object(value, {'type', 'title', 'categories', 'series'}, ('type', 'categories', 'series'), 'chart')
    if value['type'] not in {'bar', 'column', 'line', 'pie'}:
        raise ValueError('Chart type must be bar, column, line or pie')
    categories = _array(value['categories'], 'chart categories', minimum=1, maximum=100)
    for item in categories:
        _text(item, 'chart category')
    series = _array(value['series'], 'chart series', minimum=1, maximum=20)
    if value['type'] == 'pie' and len(series) != 1:
        raise ValueError('A pie chart requires exactly one series')
    for row in series:
        _object(row, {'name', 'values'}, ('name', 'values'), 'chart series')
        _text(row['name'], 'series name')
        for number in _array(row['values'], 'series values', minimum=len(categories), maximum=len(categories)):
            _number(number, 'chart value', 0 if value['type'] == 'pie' else None)
        if value['type'] == 'pie' and not any(row['values']):
            raise ValueError('A pie chart needs a positive value')
    if 'title' in value:
        _text(value['title'], 'chart title')
    return dict(value)


def _validate(spec, root):
    _object(spec, {'format', 'output', 'title', 'subtitle', 'author', 'theme', 'sections', 'slides'},
            ('format',), 'publication')
    if spec['format'] not in FORMATS:
        raise ValueError('format must be pdf, docx or pptx')
    for field in ('title', 'subtitle', 'author'):
        if field in spec:
            _text(spec[field], field)
    theme = dict(THEME)
    if 'theme' in spec:
        _object(spec['theme'], THEME, label='theme')
        theme.update(spec['theme'])
    for field in ('primary', 'text', 'muted', 'background'):
        color = theme[field]
        if not isinstance(color, str) or not re.fullmatch(r'#?[0-9a-fA-F]{6}', color):
            raise ValueError(f'theme.{field} must be a six-digit hex color')
        theme[field] = color.lstrip('#').upper()
    _text(theme['font'], 'theme.font', empty=False)
    if len(theme['font']) > 100 or any(c in theme['font'] for c in '/\\<>'):
        raise ValueError('theme.font must be a font family name')
    if theme['page_size'] not in {'A4', 'LETTER'}:
        raise ValueError('theme.page_size must be A4 or LETTER')
    result = dict(spec, theme=theme)
    if spec['format'] in {'pdf', 'docx'}:
        if 'slides' in spec or 'sections' not in spec:
            raise ValueError('PDF/DOCX requires sections and does not accept slides')
        result['sections'] = []
        for block in _array(spec['sections'], 'sections', minimum=1):
            if not isinstance(block, dict):
                raise ValueError('Each section must be an object')
            kind = block.get('type')
            if kind in {'heading', 'paragraph', 'code'}:
                _object(block, {'type', 'text', 'level'} if kind == 'heading' else {'type', 'text'},
                        ('type', 'text'), 'section')
                _text(block['text'])
                if kind == 'heading' and (type(block.get('level', 1)) is not int or block.get('level', 1) not in {1, 2, 3}):
                    raise ValueError('Heading level must be 1, 2 or 3')
                result['sections'].append(dict(block))
            elif kind == 'list':
                _object(block, {'type', 'items', 'ordered'}, ('type', 'items'), 'list')
                for item in _array(block['items'], 'list items', minimum=1):
                    _text(item, 'list item')
                if 'ordered' in block and type(block['ordered']) is not bool:
                    raise ValueError('list.ordered must be boolean')
                result['sections'].append(dict(block))
            elif kind == 'table':
                result['sections'].append(_table(block, block=True))
            elif kind == 'image':
                result['sections'].append(_image(block, root, block=True))
            elif kind == 'page_break':
                _object(block, {'type'}, ('type',), 'page break')
                result['sections'].append(dict(block))
            else:
                raise ValueError(f'Unsupported section type: {kind!r}')
    else:
        if 'sections' in spec or 'slides' not in spec:
            raise ValueError('PPTX requires slides and does not accept sections')
        if 'page_size' in spec.get('theme', {}):
            raise ValueError('PPTX uses 16:9 slides; theme.page_size applies only to PDF/DOCX')
        result['slides'] = []
        for slide in _array(spec['slides'], 'slides', minimum=1, maximum=500):
            _object(slide, {'title', 'subtitle', 'text', 'bullets', 'images', 'tables', 'charts', 'notes', 'layout'}, label='slide')
            for field in ('title', 'subtitle', 'text', 'notes'):
                if field in slide:
                    _text(slide[field], 'slide.' + field)
            if slide.get('layout', 'content') not in {'title', 'content', 'two_column'}:
                raise ValueError('slide.layout must be title, content or two_column')
            for item in _array(slide.get('bullets', []), 'slide bullets'):
                _text(item, 'bullet')
            row = dict(slide)
            row['images'] = [_image(im, root) for im in _array(slide.get('images', []), 'slide images', maximum=8)]
            row['tables'] = [_table(t) for t in _array(slide.get('tables', []), 'slide tables', maximum=8)]
            row['charts'] = [_chart(c) for c in _array(slide.get('charts', []), 'slide charts', maximum=8)]
            components = bool(slide.get('text')) + bool(slide.get('bullets')) + sum(len(row[k]) for k in ('images', 'tables', 'charts'))
            if components > 8:
                raise ValueError('A slide supports at most eight content regions; split this slide')
            result['slides'].append(row)
    return result


def _pdf_font(theme):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    name = theme['font']
    if name in {'Helvetica', 'Times-Roman', 'Courier'}:
        return name
    candidates = {
        'sans': ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 'C:/Windows/Fonts/arial.ttf',
                 '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'],
        'DejaVu Sans': ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'],
        'Arial': ['C:/Windows/Fonts/arial.ttf'],
        'Calibri': ['C:/Windows/Fonts/calibri.ttf'],
    }
    if name not in candidates:
        raise ValueError('PDF font must be sans, DejaVu Sans, Arial, Calibri, Helvetica, Times-Roman or Courier')
    path = next((Path(p) for p in candidates[name] if Path(p).is_file()), None)
    if path is None:
        raise RuntimeError('Requested PDF font is unavailable; install DejaVu Sans or select a supported font')
    registered = 'Pandora' + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    if registered not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(registered, str(path)))
    return registered


def _pdf(spec, path):
    from reportlab.lib import colors, pagesizes
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle
    theme = spec['theme']
    font = _pdf_font(theme)
    color = lambda key: colors.HexColor('#' + theme[key])
    body = ParagraphStyle('Body', fontName=font, fontSize=10.5, leading=15,
                          textColor=color('text'), spaceAfter=8, splitLongWords=True)
    heading = ParagraphStyle('Heading', parent=body, fontSize=17, leading=22,
                             textColor=color('primary'), spaceBefore=12, keepWithNext=True)
    caption = ParagraphStyle('Caption', parent=body, fontSize=9, leading=12, textColor=color('muted'))
    page_size = getattr(pagesizes, theme['page_size'])
    width, height = page_size[0] - 100, page_size[1] - 100
    story = []

    def paragraph(text, style=body):
        # Built-in PDF fonts cannot represent arbitrary Unicode. Embedded fonts
        # are checked too: an empty square is not preservation of the user's text.
        face = pdfmetrics.getFont(font).face
        if hasattr(face, 'charToGlyph'):
            missing = [c for c in text if not c.isspace() and ord(c) not in face.charToGlyph]
            if missing:
                raise ValueError(f'PDF font lacks a requested character: {missing[0]!r}')
        else:
            try:
                text.encode('cp1252')
            except UnicodeEncodeError as exc:
                raise ValueError('Use an embedded sans font for Unicode PDF text') from exc
        return Paragraph(html.escape(text).replace('\n', '<br/>'), style)

    if spec.get('title'):
        story.append(paragraph(spec['title'], ParagraphStyle('Title', parent=heading, fontSize=26, leading=32)))
    if spec.get('subtitle'):
        story.append(paragraph(spec['subtitle'], caption))
    if spec.get('author'):
        story.append(paragraph(spec['author'], caption))
    for block in spec['sections']:
        kind = block['type']
        if kind == 'heading':
            level = block.get('level', 1)
            story.append(paragraph(block['text'], ParagraphStyle('H' + str(level), parent=heading,
                                   fontSize=19-level*2, leading=24-level*2)))
        elif kind == 'paragraph':
            story.append(paragraph(block['text']))
        elif kind == 'code':
            # Literal text: no XML/HTML evaluation, preserve indentation and lines.
            for line in block['text'].split('\n'):
                escaped = line.replace('\t', '    ').replace(' ', '\u00a0')
                story.append(paragraph(escaped or '\u00a0', ParagraphStyle('Code', parent=body,
                                       fontSize=8.5, leading=11, spaceAfter=0)))
            story.append(Spacer(1, 8))
        elif kind == 'list':
            for i, item in enumerate(block['items'], 1):
                prefix = f'{i}. ' if block.get('ordered', False) else '\u2022 '
                story.append(paragraph(prefix + item))
        elif kind == 'image':
            image_width = min(width, block.get('width_inches', width / 72) * 72)
            scale = min(image_width / block['_width'], (height - 40) / block['_height'])
            story.append(Image(BytesIO(block['_bytes']), width=block['_width']*scale, height=block['_height']*scale))
            if 'caption' in block:
                story.append(paragraph(block['caption'], caption))
        elif kind == 'table':
            if 'caption' in block:
                story.append(paragraph(block['caption'], caption))
            rows = ([block['headers']] if 'headers' in block else []) + block['rows']
            data = [[paragraph(cell, ParagraphStyle('Cell', parent=body, fontSize=9, leading=12)) for cell in row] for row in rows]
            table = Table(data, colWidths=[width / len(rows[0])] * len(rows[0]),
                          repeatRows=1 if 'headers' in block else 0, splitByRow=1)
            commands = [('VALIGN', (0,0), (-1,-1), 'TOP'), ('GRID', (0,0), (-1,-1), .4, color('muted')),
                        ('LEFTPADDING', (0,0), (-1,-1), 6), ('RIGHTPADDING', (0,0), (-1,-1), 6)]
            if 'headers' in block:
                commands.append(('BACKGROUND', (0,0), (-1,0), colors.HexColor('#EAF0F5')))
            table.setStyle(TableStyle(commands))
            story.extend([table, Spacer(1, 10)])
        elif kind == 'page_break':
            story.append(PageBreak())

    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(color('background'))
        canvas.rect(0, 0, *page_size, stroke=0, fill=1)
        canvas.setFont(font, 8)
        canvas.setFillColor(color('muted'))
        canvas.drawRightString(page_size[0]-50, 28, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=page_size, leftMargin=50, rightMargin=50,
                            topMargin=50, bottomMargin=50, title=spec.get('title', ''), author=spec.get('author', ''))
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)


def _docx(spec, path):
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    document = Document()
    theme = spec['theme']
    normal = document.styles['Normal']
    normal.font.name = 'Arial' if theme['font'] == 'sans' else theme['font']
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor.from_string(theme['text'])
    for name in ('Title', 'Heading 1', 'Heading 2', 'Heading 3'):
        document.styles[name].font.name = normal.font.name
        document.styles[name].font.color.rgb = RGBColor.from_string(theme['primary'])
    document.styles['Caption'].font.color.rgb = RGBColor.from_string(theme['muted'])
    section = document.sections[0]
    section.page_width, section.page_height = (Inches(8.27), Inches(11.69)) if theme['page_size'] == 'A4' else (Inches(8.5), Inches(11))
    section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Inches(.7)
    background = OxmlElement('w:background')
    background.set(qn('w:color'), theme['background'])
    document._element.insert(0, background)
    document.core_properties.title = spec.get('title', '')
    document.core_properties.author = spec.get('author', '')
    if spec.get('title'):
        document.add_heading(spec['title'], 0)
    if spec.get('subtitle'):
        document.add_paragraph(spec['subtitle'], 'Subtitle')
    if spec.get('author'):
        document.add_paragraph(spec['author'])
    for block in spec['sections']:
        kind = block['type']
        if kind == 'heading':
            document.add_heading(block['text'], block.get('level', 1))
        elif kind == 'paragraph':
            document.add_paragraph(block['text'])
        elif kind == 'code':
            paragraph = document.add_paragraph()
            run = paragraph.add_run(block['text'])
            run.font.name, run.font.size = 'Consolas', Pt(9)
        elif kind == 'list':
            for index, item in enumerate(block['items'], 1):
                # Explicit numbers restart each logical list, unlike Word's
                # shared built-in numbering definitions.
                document.add_paragraph(f'{index}. {item}' if block.get('ordered') else item,
                                       None if block.get('ordered') else 'List Bullet')
        elif kind == 'image':
            available = (section.page_width-section.left_margin-section.right_margin) / 914400
            maximum_height = (section.page_height-section.top_margin-section.bottom_margin) / 914400 - .6
            inches = min(block.get('width_inches', available), available,
                         maximum_height*block['_width']/block['_height'])
            document.add_picture(BytesIO(block['_bytes']), width=Inches(inches))
            if 'caption' in block:
                document.add_paragraph(block['caption'], 'Caption')
        elif kind == 'table':
            if 'caption' in block:
                document.add_paragraph(block['caption'], 'Caption')
            rows = ([block['headers']] if 'headers' in block else []) + block['rows']
            table = document.add_table(rows=0, cols=len(rows[0]))
            table.style = 'Light Shading Accent 1'
            for index, row in enumerate(rows):
                cells = table.add_row().cells
                for cell, text in zip(cells, row):
                    cell.text = text
                if index == 0 and 'headers' in block:
                    repeat = OxmlElement('w:tblHeader')
                    table.rows[0]._tr.get_or_add_trPr().append(repeat)
        elif kind == 'page_break':
            document.add_page_break()
    document.save(str(path))


def _pptx(spec, path):
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.dml.color import RGBColor
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.enum.text import MSO_AUTO_SIZE
    from pptx.util import Inches, Pt
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    deck.core_properties.title = spec.get('title', '')
    deck.core_properties.subject = spec.get('subtitle', '')
    deck.core_properties.author = spec.get('author', '')
    theme = spec['theme']
    family = 'Arial' if theme['font'] == 'sans' else theme['font']

    def textbox(slide, lines, x, y, width, height, *, size=20, color='text'):
        shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
        frame = shape.text_frame
        frame.clear()
        frame.word_wrap = True
        frame.auto_size = MSO_AUTO_SIZE.TEXT_TO_FIT_SHAPE
        for i, line in enumerate(lines):
            paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            paragraph.text = line
            paragraph.font.name = family
            paragraph.font.size = Pt(size)
            paragraph.font.color.rgb = RGBColor.from_string(theme[color])
            paragraph.space_after = Pt(6)
        return shape

    for index, row in enumerate(spec['slides']):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor.from_string(theme['background'])
        title = row.get('title', '')
        # Top-level metadata remains visible on the first slide when there is
        # no explicit slide title. Subtitle/author are also visible in a footer.
        if index == 0 and not title:
            title = spec.get('title', '')
        title_y = .7 if row.get('layout') == 'title' else .35
        textbox(slide, [title], .5, title_y, 12.33, .8, size=32, color='primary')
        subtitle = row.get('subtitle', '')
        if subtitle:
            textbox(slide, [subtitle], .55, 1.15, 12.2, .5, size=16, color='muted')
        components = []
        if row.get('text'):
            components.append(('text', row['text']))
        if row.get('bullets'):
            components.append(('bullets', row['bullets']))
        components += [(kind, value) for kind, key in [('image', 'images'), ('table', 'tables'), ('chart', 'charts')] for value in row[key]]
        columns = 2 if row.get('layout') == 'two_column' else 1
        count_rows = max(1, math.ceil(len(components)/columns))
        top = 1.8 if subtitle or row.get('layout') == 'title' else 1.4
        region_height = (6.8-top) / count_rows
        region_width = 12.3 / columns
        for position, (kind, value) in enumerate(components):
            x, y = .5 + (position % columns)*region_width, top + (position // columns)*region_height
            width, height = region_width-.2, region_height-.15
            if kind in {'text', 'bullets'}:
                lines = value.split('\n') if kind == 'text' else ['\u2022 ' + item for item in value]
                textbox(slide, lines, x, y, width, height, size=20 if len(lines) < 8 else 16)
            elif kind == 'image':
                caption_height = .4 if value.get('caption') else 0
                requested = min(width, value.get('width_inches', width))
                scale = min(requested/value['_width'], max(.1,height-caption_height)/value['_height'])
                w, h = value['_width']*scale, value['_height']*scale
                slide.shapes.add_picture(BytesIO(value['_bytes']), Inches(x+(width-w)/2), Inches(y), Inches(w), Inches(h))
                if 'caption' in value:
                    textbox(slide, [value['caption']], x, y+height-caption_height, width, caption_height, size=12, color='muted')
            elif kind == 'table':
                caption_height = .4 if value.get('caption') else 0
                if 'caption' in value:
                    textbox(slide, [value['caption']], x, y, width, caption_height, size=12, color='muted')
                rows = ([value['headers']] if 'headers' in value else []) + value['rows']
                if len(rows) > 30 or len(rows[0]) > 12:
                    raise ValueError('Slide tables support at most 30 rows and 12 columns; split this table')
                table = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y+caption_height),
                                              Inches(width), Inches(max(.1, height-caption_height))).table
                for r, cells in enumerate(rows):
                    for c, text in enumerate(cells):
                        cell = table.cell(r,c)
                        cell.text = text
                        for paragraph in cell.text_frame.paragraphs:
                            paragraph.font.name = family
                            paragraph.font.size = Pt(12)
                            paragraph.font.color.rgb = RGBColor.from_string(theme['text'])
            else:
                data = CategoryChartData()
                data.categories = value['categories']
                for series in value['series']:
                    data.add_series(series['name'], series['values'])
                chart_type = {'bar': XL_CHART_TYPE.BAR_CLUSTERED, 'column': XL_CHART_TYPE.COLUMN_CLUSTERED,
                              'line': XL_CHART_TYPE.LINE, 'pie': XL_CHART_TYPE.PIE}[value['type']]
                chart = slide.shapes.add_chart(chart_type, Inches(x), Inches(y), Inches(width), Inches(height), data).chart
                chart.has_legend = len(value['series']) > 1 or value['type'] == 'pie'
                if 'title' in value:
                    chart.has_title = True
                    chart.chart_title.text_frame.text = value['title']
        if 'notes' in row:
            slide.notes_slide.notes_text_frame.text = row['notes']
        footer = ' | '.join(v for v in (spec.get('subtitle', '') if index == 0 else '',
                                        spec.get('author', '') if index == 0 else '', str(index+1)) if v)
        textbox(slide, [footer], .5, 7.05, 12.3, .3, size=10, color='muted')
    deck.save(str(path))


def _check_zip(path):
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > 10000 or sum(item.file_size for item in entries) > 128*1024**2:
            raise ValueError('Office document exceeds bounded inspection size')
        if any(item.flag_bits & 1 for item in entries):
            raise ValueError('Encrypted Office archives are unsupported')
        if archive.testzip() is not None:
            raise ValueError('Office archive checksum validation failed')


def inspect_publication(path: Path, offset=0, limit=20) -> dict:
    """Read actual saved bytes; offset/limit address pages, blocks, or slides."""
    path = Path(path)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError('Inspection requires offset >= 0 and limit 1..100')
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128*1024**2:
        raise ValueError('Publication must be a regular local file of at most 128 MiB')
    format = path.suffix.lower().lstrip('.')
    if format not in FORMATS:
        raise ValueError('Inspect a .pdf, .docx or .pptx publication')
    data = path.read_bytes()
    result = {'format': format, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
              'quality_verified': False, 'validation': 'saved_document_reopened',
              'offset': offset, 'page_count': None}
    if format == 'pdf':
        import fitz
        with fitz.open(stream=data, filetype='pdf') as document:
            if document.needs_pass:
                raise ValueError('Encrypted PDF is unsupported')
            total = document.page_count
            rows = [{'page': i+1, 'text': document.load_page(i).get_text(),
                     'width_points': document.load_page(i).rect.width,
                     'height_points': document.load_page(i).rect.height}
                    for i in range(offset, min(total, offset+limit))]
            result.update(page_count=total, unit='pages', metadata=dict(document.metadata or {}))
    elif format == 'docx':
        _check_zip(BytesIO(data))
        from docx import Document
        from docx.oxml.ns import qn
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        document = Document(BytesIO(data))
        blocks = []
        paragraph_index, table_index = 0, 0
        for child in document.element.body:
            if child.tag == qn('w:p'):
                paragraph = Paragraph(child, document)
                blocks.append({'type': 'paragraph', 'paragraph': paragraph_index,
                               'text': paragraph.text, 'style': paragraph.style.name})
                paragraph_index += 1
            elif child.tag == qn('w:tbl'):
                table = Table(child, document)
                blocks.append({'type': 'table', 'table': table_index,
                               'rows': [[cell.text for cell in row.cells] for row in table.rows]})
                table_index += 1
        total = len(blocks)
        rows = blocks[offset:offset+limit]
        result.update(unit='blocks', paragraph_count=len(document.paragraphs), table_count=len(document.tables),
                      image_count=len(document.inline_shapes),
                      pagination='Requires rendering; DOCX XML does not establish page count',
                      metadata={'title': document.core_properties.title, 'author': document.core_properties.author})
    else:
        _check_zip(BytesIO(data))
        from pptx import Presentation
        document = Presentation(BytesIO(data))
        total = len(document.slides)
        rows = []
        for i in range(offset, min(total, offset+limit)):
            slide = document.slides[i]
            entry = {'slide': i+1, 'text': [], 'text_targets': [], 'tables': [], 'charts': [], 'notes': '', 'image_count': 0}
            for shape in slide.shapes:
                if shape.has_text_frame:
                    entry['text'].append(shape.text)
                    entry['text_targets'].append({'shape_id': shape.shape_id,
                        'paragraphs': [p.text for p in shape.text_frame.paragraphs]})
                if shape.has_table:
                    entry['tables'].append([[cell.text for cell in row.cells] for row in shape.table.rows])
                if shape.has_chart:
                    chart = shape.chart
                    entry['charts'].append({'title': chart.chart_title.text_frame.text if chart.has_title else '',
                        'categories': [category.label for category in chart.plots[0].categories],
                        'series': [{'name': series.name, 'values': list(series.values)} for series in chart.series]})
                if shape.shape_type == 13:
                    entry['image_count'] += 1
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                entry['notes'] = slide.notes_slide.notes_text_frame.text
            rows.append(entry)
        result.update(unit='slides', slide_count=total,
                      metadata={'title': document.core_properties.title, 'subtitle': document.core_properties.subject,
                                'author': document.core_properties.author})
    result.update(total_count=total, rows=rows, next_offset=offset+len(rows) if offset+len(rows) < total else None)
    return result


def build_publication(spec: dict, output: Path, asset_root: Path) -> dict:
    """Build PDF/DOCX/PPTX exclusively, then return independent parse/readback facts.

    The caller chooses the output boundary. An optional spec.output must be a
    relative path under asset_root and agree with the explicit output argument.
    Binary image inputs are captured during validation and never fetched online.
    """
    output, asset_root = Path(output), Path(asset_root)
    checked = _validate(spec, asset_root)
    if output.suffix.lower() != '.' + checked['format']:
        raise ValueError('Output extension must match publication format')
    if 'output' in spec and _local_path(asset_root, spec['output']).resolve() != output.resolve():
        raise ValueError('spec.output disagrees with the requested output path')
    if output.exists() or output.is_symlink():
        raise FileExistsError('Publication output exists; choose a new revision path')
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='.pandora-publication-', suffix=output.suffix, dir=output.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        {'pdf': _pdf, 'docx': _docx, 'pptx': _pptx}[checked['format']](checked, temporary)
        receipt = inspect_publication(temporary)
        if receipt['total_count'] == 0:
            raise ValueError('Generated publication is empty')
        # Atomic exclusive publication: fails if another writer created output.
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    receipt['path'] = str(output)
    images = ([block for block in checked['sections'] if block['type'] == 'image']
              if checked['format'] != 'pptx' else [image for slide in checked['slides'] for image in slide['images']])
    receipt['source_assets'] = [{'path': image['path'], 'bytes': len(image['_bytes']),
                                 'sha256': hashlib.sha256(image['_bytes']).hexdigest(),
                                 'provenance': 'captured_local_image_bytes'} for image in images]
    receipt['warnings'] = ['Structural readback is not visual layout or factual verification.']
    if checked['format'] in {'docx', 'pptx'}:
        receipt['warnings'].append('Office fonts and pagination depend on the rendering application; render and review before delivery.')
    return receipt
