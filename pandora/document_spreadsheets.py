"""Declarative XLSX authoring and factual inspection, without formula evaluation.

Strings, including those starting with ``=``, are literal by default. A cell
object's ``formula`` field opts into a formula; workbook ``formula_prefix: true``
also opts in strings beginning with ``=``. Every supported object is strict.
The caller owns sandbox/path authorization. Outputs are created exclusively.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import math
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile


MAX_CELLS = 250_000
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
_NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def _object(value, allowed, where):
    if not isinstance(value, dict):
        raise ValueError(f'{where} must be an object.')
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f'{where} has unsupported fields: {", ".join(sorted(unknown))}.')
    return value


def _items(value, where):
    if not isinstance(value, list):
        raise ValueError(f'{where} must be an array.')
    return value


def _text(value, where, maximum=32767):
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise ValueError(f'{where} must be nonempty text of at most {maximum} characters.')
    return value


def _number(value, where, minimum=0, maximum=1000):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f'{where} must be a finite number between {minimum} and {maximum}.')
    return value


def _boolean(value, where):
    if not isinstance(value, bool):
        raise ValueError(f'{where} must be true or false.')
    return value


def _range(value, where='range', single=False):
    from openpyxl.utils.cell import range_boundaries
    if not isinstance(value, str) or not re.fullmatch(r'\$?[A-Za-z]{1,3}\$?[1-9][0-9]{0,6}(?::\$?[A-Za-z]{1,3}\$?[1-9][0-9]{0,6})?', value):
        raise ValueError(f'{where} must be an A1 cell or rectangular range.')
    bounds = range_boundaries(value)
    left, top, right, bottom = bounds
    if right > 16384 or bottom > 1048576 or right < left or bottom < top or (single and (left != right or top != bottom)):
        raise ValueError(f'{where} is outside worksheet bounds.')
    return value.replace('$', '').upper()


def _color(value):
    if not isinstance(value, str) or not re.fullmatch(r'(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})', value):
        raise ValueError('Colors must be six or eight hexadecimal digits without #.')
    return ('FF' + value if len(value) == 6 else value).upper()


def _style(raw):
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    raw = _object(raw, {'bold', 'italic', 'font_size', 'font_name', 'font_color', 'fill_color',
                        'horizontal', 'vertical', 'wrap_text', 'border', 'rotation', 'indent'}, 'style')
    font = {}
    for key in ('bold', 'italic'):
        if key in raw:
            font[key] = _boolean(raw[key], key)
    if 'font_size' in raw:
        font['size'] = _number(raw['font_size'], 'font_size', 1, 409)
    if 'font_name' in raw:
        font['name'] = _text(raw['font_name'], 'font_name', 200)
    if 'font_color' in raw:
        font['color'] = _color(raw['font_color'])
    result = {'font': Font(**font)} if font else {}
    if 'fill_color' in raw:
        result['fill'] = PatternFill('solid', fgColor=_color(raw['fill_color']))
    alignment = {key: raw[key] for key in ('horizontal', 'vertical') if key in raw}
    if 'wrap_text' in raw:
        alignment['wrap_text'] = _boolean(raw['wrap_text'], 'wrap_text')
    if 'rotation' in raw:
        alignment['text_rotation'] = int(_number(raw['rotation'], 'rotation', 0, 180))
    if 'indent' in raw:
        alignment['indent'] = _number(raw['indent'], 'indent', 0, 250)
    if alignment:
        result['alignment'] = Alignment(**alignment)
    if 'border' in raw:
        border = _object(raw['border'], {'style', 'color'}, 'border')
        side = Side(style=border.get('style', 'thin'), color=_color(border.get('color', 'CBD5E1')))
        result['border'] = Border(left=side, right=side, top=side, bottom=side)
    return result


def _write_cell(cell, raw, prefix):
    from openpyxl.comments import Comment
    item = raw if isinstance(raw, dict) else {'value': raw}
    _object(item, {'value', 'formula', 'number_format', 'style', 'comment', 'hyperlink'}, 'cell')
    if 'value' in item and 'formula' in item:
        raise ValueError('A cell cannot have both value and formula.')
    formula = item.get('formula')
    value = item.get('value')
    if 'formula' in item:
        formula = _text(formula, 'formula', 8192)
        if not formula.startswith('='):
            raise ValueError('An explicit formula must begin with =.')
    elif prefix and isinstance(value, str) and value.startswith('='):
        formula = _text(value, 'formula', 8192)
    if formula is not None:
        cell.value = formula
    else:
        if not isinstance(value, (type(None), str, int, float, bool, dt.date, dt.datetime, dt.time)):
            raise ValueError('Cell values must be strings, numbers, booleans, dates, or null.')
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError('Cell numbers must be finite.')
        if isinstance(value, str) and len(value) > 32767:
            raise ValueError('Cell text exceeds the XLSX character limit.')
        cell.value = value
        if isinstance(value, str):
            cell.data_type = 's'  # openpyxl otherwise promotes formulas and error strings.
    if 'number_format' in item:
        cell.number_format = _text(item['number_format'], 'number_format', 255)
    for key, value in _style(item.get('style', {})).items():
        setattr(cell, key, value)
    if 'comment' in item:
        comment = item['comment']
        if isinstance(comment, str):
            comment = {'text': comment}
        _object(comment, {'text', 'author'}, 'comment')
        cell.comment = Comment(_text(comment.get('text'), 'comment text'), _text(comment.get('author', 'Harley'), 'comment author', 200))
    if 'hyperlink' in item:
        link = _text(item['hyperlink'], 'hyperlink', 4096)
        if not (link.startswith(('https://', 'http://', 'mailto:', '#'))):
            raise ValueError('Hyperlinks must use http, https, mailto, or a workbook # anchor.')
        cell.hyperlink = link


def _add_tables(ws, specs, names):
    from openpyxl.worksheet.table import Table, TableStyleInfo
    from openpyxl.utils.cell import range_boundaries
    for item in _items(specs, 'tables'):
        _object(item, {'name', 'range', 'style', 'show_first_column', 'show_last_column', 'row_stripes', 'column_stripes'}, 'table')
        name = _text(item.get('name'), 'table name', 255)
        if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', name) or re.fullmatch(r'[A-Za-z]{1,3}[0-9]+', name) or name.lower() in names:
            raise ValueError('Table names must be unique valid identifiers, not cell references.')
        names.add(name.lower())
        ref = _range(item.get('range'), 'table range')
        left, top, right, _ = range_boundaries(ref)
        headers = [ws.cell(top, col).value for col in range(left, right + 1)]
        if any(not isinstance(value, str) or not value for value in headers) or len({v.casefold() for v in headers}) != len(headers):
            raise ValueError('Tables require unique, nonempty text column headers.')
        table = Table(displayName=name, ref=ref)
        style = item.get('style', 'TableStyleMedium2')
        if not isinstance(style, str) or not re.fullmatch(r'TableStyle(?:Light(?:[1-9]|1[0-9]|2[01])|Medium(?:[1-9]|1[0-9]|2[0-8])|Dark(?:[1-9]|1[01]))', style):
            raise ValueError('Unsupported built-in table style.')
        table.tableStyleInfo = TableStyleInfo(name=style,
            showFirstColumn=_boolean(item.get('show_first_column', False), 'show_first_column'),
            showLastColumn=_boolean(item.get('show_last_column', False), 'show_last_column'),
            showRowStripes=_boolean(item.get('row_stripes', True), 'row_stripes'),
            showColumnStripes=_boolean(item.get('column_stripes', False), 'column_stripes'))
        ws.add_table(table)


def _add_validations(ws, specs):
    from openpyxl.worksheet.datavalidation import DataValidation
    for item in _items(specs, 'validations'):
        _object(item, {'range', 'type', 'operator', 'formula1', 'formula2', 'allow_blank', 'error_title', 'error', 'prompt_title', 'prompt', 'show_error', 'show_prompt'}, 'validation')
        kind = item.get('type')
        if kind not in {'whole', 'decimal', 'list', 'date', 'time', 'textLength', 'custom'}:
            raise ValueError('Unsupported validation type.')
        kwargs = {'type': kind, 'allow_blank': _boolean(item.get('allow_blank', True), 'allow_blank')}
        for key in ('operator', 'formula1', 'formula2'):
            if key in item:
                value = item[key]
                if not isinstance(value, (str, int, float)) or isinstance(value, bool):
                    raise ValueError(f'Validation {key} must be text or a number.')
                kwargs[key] = value
        validation = DataValidation(**kwargs)
        for key, attr in [('error_title', 'errorTitle'), ('error', 'error'), ('prompt_title', 'promptTitle'), ('prompt', 'prompt')]:
            if key in item:
                setattr(validation, attr, _text(item[key], key, 255))
        validation.showErrorMessage = _boolean(item.get('show_error', True), 'show_error')
        validation.showInputMessage = _boolean(item.get('show_prompt', True), 'show_prompt')
        ws.add_data_validation(validation)
        validation.add(_range(item.get('range'), 'validation range'))


def _add_conditional_formats(ws, specs):
    from openpyxl.formatting.rule import CellIsRule, ColorScaleRule, DataBarRule, FormulaRule, IconSetRule
    for item in _items(specs, 'conditional_formats'):
        if not isinstance(item, dict):
            raise ValueError('conditional format must be an object.')
        kind = item.get('type')
        supported = {'formula': {'formulas', 'style', 'stop_if_true'},
                     'cell_is': {'operator', 'formulas', 'style', 'stop_if_true'},
                     'color_scale': {'colors'}, 'data_bar': {'color', 'min', 'max', 'show_value'},
                     'icon_set': {'icon_style', 'values', 'reverse', 'show_value'}}
        if kind not in supported:
            raise ValueError('Unsupported conditional format type.')
        _object(item, {'range', 'type'} | supported[kind], 'conditional format')
        style = _style(item.get('style', {}))
        if 'alignment' in style:
            raise ValueError('Conditional styles support font, fill, and border settings, not alignment.')
        differential = {key: value for key, value in style.items() if key in {'font', 'fill', 'border'}}
        if kind in {'formula', 'cell_is'}:
            values = _items(item.get('formulas'), 'conditional formulas')
            if not 1 <= len(values) <= 2 or any(not isinstance(v, str) or not v for v in values):
                raise ValueError('Conditional formulas require one or two nonempty strings.')
            stop = _boolean(item.get('stop_if_true', False), 'stop_if_true')
            rule = FormulaRule(formula=values, stopIfTrue=stop, **differential) if kind == 'formula' else CellIsRule(operator=item.get('operator'), formula=values, stopIfTrue=stop, **differential)
        elif kind == 'color_scale':
            colors = _items(item.get('colors', ['F8696B', 'FFEB84', '63BE7B']), 'colors')
            if len(colors) not in (2, 3):
                raise ValueError('Color scales require two or three colors.')
            kwargs = {'start_type': 'min', 'start_color': _color(colors[0]), 'end_type': 'max', 'end_color': _color(colors[-1])}
            if len(colors) == 3:
                kwargs.update(mid_type='percentile', mid_value=50, mid_color=_color(colors[1]))
            rule = ColorScaleRule(**kwargs)
        elif kind == 'data_bar':
            for key in ('min', 'max'):
                if key in item:
                    _number(item[key], f'data bar {key}', -1e100, 1e100)
            if 'min' in item and 'max' in item and item['min'] > item['max']:
                raise ValueError('Data bar min must not exceed max.')
            rule = DataBarRule(start_type='num' if 'min' in item else 'min', start_value=item.get('min'),
                               end_type='num' if 'max' in item else 'max', end_value=item.get('max'),
                               color=_color(item.get('color', '638EC6')), showValue=_boolean(item.get('show_value', True), 'show_value'))
        elif kind == 'icon_set':
            values = _items(item.get('values', [0, 33, 67]), 'icon values')
            for value in values:
                _number(value, 'icon threshold', 0, 100)
            rule = IconSetRule(icon_style=item.get('icon_style', '3TrafficLights1'), type='percent', values=values,
                               reverse=_boolean(item.get('reverse', False), 'reverse'), showValue=_boolean(item.get('show_value', True), 'show_value'))
        else:
            raise ValueError('Unsupported conditional format type.')
        ws.conditional_formatting.add(_range(item.get('range'), 'conditional range'), rule)


def _add_charts(ws, specs):
    from openpyxl.chart import AreaChart, BarChart, DoughnutChart, LineChart, PieChart, Reference, ScatterChart, Series
    from openpyxl.utils.cell import range_boundaries
    factories = {'bar': BarChart, 'column': BarChart, 'line': LineChart, 'area': AreaChart,
                 'pie': PieChart, 'doughnut': DoughnutChart, 'scatter': ScatterChart}
    def reference(raw):
        left, top, right, bottom = range_boundaries(_range(raw, 'chart data range'))
        return Reference(ws, min_col=left, min_row=top, max_col=right, max_row=bottom)
    for item in _items(specs, 'charts'):
        _object(item, {'type', 'data_range', 'categories_range', 'titles_from_data', 'from_rows', 'series', 'anchor', 'title', 'x_title', 'y_title', 'style', 'width', 'height', 'legend', 'grouping'}, 'chart')
        kind = item.get('type')
        if kind not in factories:
            raise ValueError('Unsupported chart type.')
        chart = factories[kind]()
        if kind in {'bar', 'column'}:
            chart.type = 'bar' if kind == 'bar' else 'col'
        if kind == 'scatter':
            if any(key in item for key in ('data_range', 'categories_range', 'titles_from_data', 'from_rows')):
                raise ValueError('Scatter charts use series x_range/y_range, not categorical data settings.')
            for series in _items(item.get('series'), 'chart series'):
                _object(series, {'x_range', 'y_range', 'title'}, 'chart series')
                chart.series.append(Series(reference(series.get('y_range')), reference(series.get('x_range')), title=series.get('title')))
            if not chart.series:
                raise ValueError('Scatter charts need at least one series.')
        else:
            if 'series' in item:
                raise ValueError('Only scatter charts use explicit series.')
            chart.add_data(reference(item.get('data_range')), titles_from_data=_boolean(item.get('titles_from_data', True), 'titles_from_data'), from_rows=_boolean(item.get('from_rows', False), 'from_rows'))
            if 'categories_range' in item:
                chart.set_categories(reference(item['categories_range']))
        if 'title' in item:
            chart.title = _text(item['title'], 'chart title', 1000)
        for name, axis in [('x_title', 'x_axis'), ('y_title', 'y_axis')]:
            if name in item:
                if not hasattr(chart, axis):
                    raise ValueError(f'{kind} charts do not support {name}.')
                getattr(chart, axis).title = _text(item[name], name, 1000)
        if 'style' in item:
            chart.style = int(_number(item['style'], 'chart style', 1, 48))
        chart.width = _number(item.get('width', 15), 'chart width', 1, 100)
        chart.height = _number(item.get('height', 7.5), 'chart height', 1, 100)
        if not _boolean(item.get('legend', True), 'legend'):
            chart.legend = None
        if 'grouping' in item:
            if not hasattr(chart, 'grouping'):
                raise ValueError(f'{kind} charts do not support grouping.')
            chart.grouping = item['grouping']
            if kind in {'bar', 'column'} and item['grouping'] in {'stacked', 'percentStacked'}:
                chart.overlap = 100
        ws.add_chart(chart, _range(item.get('anchor', 'E2'), 'chart anchor', single=True))


def _print_layout(ws, raw):
    from openpyxl.worksheet.pagebreak import Break
    raw = _object(raw, {'orientation', 'paper_size', 'fit_to_width', 'fit_to_height', 'scale', 'area', 'repeat_rows', 'repeat_columns', 'margins', 'center_horizontal', 'center_vertical', 'gridlines', 'header', 'footer', 'row_breaks', 'column_breaks'}, 'print')
    if 'orientation' in raw:
        if raw['orientation'] not in {'portrait', 'landscape'}:
            raise ValueError('Print orientation must be portrait or landscape.')
        ws.page_setup.orientation = raw['orientation']
    if 'paper_size' in raw:
        sizes = {'letter': ws.PAPERSIZE_LETTER, 'legal': ws.PAPERSIZE_LEGAL, 'a4': ws.PAPERSIZE_A4, 'a3': ws.PAPERSIZE_A3, 'tabloid': ws.PAPERSIZE_TABLOID}
        if raw['paper_size'] not in sizes:
            raise ValueError('Unsupported paper_size.')
        ws.page_setup.paperSize = sizes[raw['paper_size']]
    for key, attr in [('fit_to_width', 'fitToWidth'), ('fit_to_height', 'fitToHeight'), ('scale', 'scale')]:
        if key in raw:
            setattr(ws.page_setup, attr, int(_number(raw[key], key, 10 if key == 'scale' else 0, 400 if key == 'scale' else 1000)))
    if 'scale' in raw and ('fit_to_width' in raw or 'fit_to_height' in raw):
        raise ValueError('Print scale and fit-to-page settings are mutually exclusive.')
    if 'fit_to_width' in raw or 'fit_to_height' in raw:
        ws.sheet_properties.pageSetUpPr.fitToPage = True
    if 'area' in raw:
        ws.print_area = _range(raw['area'], 'print area')
    for key, attr in [('repeat_rows', 'print_title_rows'), ('repeat_columns', 'print_title_cols')]:
        if key in raw:
            setattr(ws, attr, _text(raw[key], key, 40))
    if 'margins' in raw:
        margins = _object(raw['margins'], {'left', 'right', 'top', 'bottom', 'header', 'footer'}, 'margins')
        for key, value in margins.items():
            setattr(ws.page_margins, key, _number(value, f'margin {key}', 0, 10))
    for key, attr in [('center_horizontal', 'horizontalCentered'), ('center_vertical', 'verticalCentered'), ('gridlines', 'gridLines')]:
        if key in raw:
            setattr(ws.print_options, attr, _boolean(raw[key], key))
    for key, target in [('header', ws.oddHeader), ('footer', ws.oddFooter)]:
        if key in raw:
            portions = _object(raw[key], {'left', 'center', 'right'}, key)
            for side, text in portions.items():
                getattr(target, side).text = _text(text, f'{key} {side}', 255)
    for key, target in [('row_breaks', ws.row_breaks), ('column_breaks', ws.col_breaks)]:
        if key in raw:
            for value in _items(raw[key], key):
                if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= (1048576 if key == 'row_breaks' else 16384):
                    raise ValueError(f'Invalid {key} entry.')
                target.append(Break(id=value))


def _exclusive_publish(source: Path, output: Path):
    """Publish only after successful generation, never replace an existing file."""
    import shutil
    with source.open('rb') as incoming:
        try:
            with output.open('xb') as destination:
                shutil.copyfileobj(incoming, destination)
        except FileExistsError:
            raise
        except BaseException:
            output.unlink(missing_ok=True)
            raise


def build_workbook(spec: dict, output: Path) -> dict:
    """Build an immutable new XLSX and return its independently reopened report."""
    from openpyxl import Workbook
    from openpyxl.utils.cell import column_index_from_string, coordinate_to_tuple
    from openpyxl.workbook.defined_name import DefinedName
    from openpyxl.workbook.properties import CalcProperties
    _object(spec, {'format', 'output', 'sheets', 'title', 'subject', 'creator', 'description', 'formula_prefix', 'named_ranges'}, 'workbook')
    output = Path(output)
    if spec.get('format', 'xlsx') != 'xlsx' or output.suffix.lower() != '.xlsx':
        raise ValueError('Workbook output format must be xlsx.')
    if 'output' in spec:
        _text(spec['output'], 'output', 4096)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Output already exists: {output}')
    sheets = _items(spec.get('sheets'), 'sheets')
    if not 1 <= len(sheets) <= 100:
        raise ValueError('Workbooks require between 1 and 100 sheets.')
    prefix = _boolean(spec.get('formula_prefix', False), 'formula_prefix')
    workbook = Workbook()
    workbook.remove(workbook.active)
    workbook.calculation = CalcProperties(calcId=0, fullCalcOnLoad=True, forceFullCalc=True)
    for key in ('title', 'subject', 'creator', 'description'):
        if key in spec:
            setattr(workbook.properties, key, _text(spec[key], key, 10000))
    sheet_names, table_names, count = set(), set(), 0
    try:
        for sheet in sheets:
            _object(sheet, {'name', 'data', 'cells', 'start_cell', 'column_widths', 'row_heights', 'freeze_panes', 'auto_filter', 'merged_cells', 'tables', 'validations', 'conditional_formats', 'charts', 'print', 'show_gridlines', 'tab_color'}, 'sheet')
            name = _text(sheet.get('name'), 'sheet name', 31)
            if re.search(r'[\\/*?:\[\]]', name) or name.startswith("'") or name.endswith("'") or name.casefold() in sheet_names:
                raise ValueError('Sheet names must be valid and unique, ignoring case.')
            sheet_names.add(name.casefold())
            ws = workbook.create_sheet(name)
            start_row, start_col = coordinate_to_tuple(_range(sheet.get('start_cell', 'A1'), 'start_cell', True))
            data = _items(sheet.get('data', []), 'data')
            for row_index, row in enumerate(data, start_row):
                for col_index, value in enumerate(_items(row, 'data row'), start_col):
                    count += 1
                    if count > MAX_CELLS or row_index > 1048576 or col_index > 16384:
                        raise ValueError('Workbook exceeds supported cell limits.')
                    _write_cell(ws.cell(row_index, col_index), value, prefix)
            cells = sheet.get('cells', {})
            if not isinstance(cells, dict):
                raise ValueError('cells must map A1 addresses to values or cell objects.')
            for address, value in cells.items():
                count += 1
                if count > MAX_CELLS:
                    raise ValueError('Workbook exceeds supported cell limits.')
                _write_cell(ws[_range(address, 'cell address', True)], value, prefix)
            for key in ('column_widths', 'row_heights'):
                if not isinstance(sheet.get(key, {}), dict):
                    raise ValueError(f'{key} must be an object.')
            for column, width in sheet.get('column_widths', {}).items():
                if not isinstance(column, str) or not re.fullmatch(r'[A-Za-z]{1,3}', column) or column_index_from_string(column) > 16384:
                    raise ValueError('Column widths require valid column letters.')
                ws.column_dimensions[column.upper()].width = _number(width, 'column width', 0, 255)
            for row, height in sheet.get('row_heights', {}).items():
                if not re.fullmatch(r'[1-9][0-9]{0,6}', str(row)) or int(row) > 1048576:
                    raise ValueError('Row heights require valid row numbers.')
                ws.row_dimensions[int(row)].height = _number(height, 'row height', 0, 409)
            if 'freeze_panes' in sheet:
                ws.freeze_panes = _range(sheet['freeze_panes'], 'freeze_panes', True)
            if 'auto_filter' in sheet:
                ws.auto_filter.ref = _range(sheet['auto_filter'], 'auto_filter')
            for merged in _items(sheet.get('merged_cells', []), 'merged_cells'):
                from openpyxl.utils.cell import range_boundaries
                bounds = range_boundaries(_range(merged, 'merged range'))
                size = (bounds[2] - bounds[0] + 1) * (bounds[3] - bounds[1] + 1)
                if count + size > MAX_CELLS:
                    raise ValueError('Merged range exceeds supported cell limits.')
                occupied = [c.coordinate for c in ws._cells.values() if bounds[0] <= c.column <= bounds[2] and bounds[1] <= c.row <= bounds[3] and (c.row, c.column) != (bounds[1], bounds[0]) and c.value is not None]
                if occupied:
                    raise ValueError('Merging would discard existing cell values.')
                count += size
                ws.merge_cells(merged)
            ws.sheet_view.showGridLines = _boolean(sheet.get('show_gridlines', True), 'show_gridlines')
            if 'tab_color' in sheet:
                ws.sheet_properties.tabColor = _color(sheet['tab_color'])
            _add_tables(ws, sheet.get('tables', []), table_names)
            _add_validations(ws, sheet.get('validations', []))
            _add_conditional_formats(ws, sheet.get('conditional_formats', []))
            _add_charts(ws, sheet.get('charts', []))
            _print_layout(ws, sheet.get('print', {}))
        for item in _items(spec.get('named_ranges', []), 'named_ranges'):
            _object(item, {'name', 'reference'}, 'named range')
            name = _text(item.get('name'), 'named range name', 255)
            if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9.]*', name) or re.fullmatch(r'[A-Za-z]{1,3}[0-9]+', name) or name.casefold() in table_names:
                raise ValueError('Named ranges require unique identifiers, not cell references.')
            reference = _text(item.get('reference'), 'named range reference', 1024)
            defined = DefinedName(name, attr_text=reference)
            try:
                destinations = list(defined.destinations)
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError('Named ranges must refer to cells in this workbook.') from exc
            if not destinations:
                raise ValueError('Named ranges must refer to cells in this workbook.')
            for sheet_name, ref in destinations:
                if sheet_name not in workbook.sheetnames:
                    raise ValueError('Named ranges must refer to existing sheets.')
                _range(ref, 'named range reference')
            table_names.add(name.casefold())
            if hasattr(workbook.defined_names, 'add'):
                workbook.defined_names.add(defined)
            else:  # Distribution-provided openpyxl 3.0 (Ubuntu LTS).
                workbook.defined_names.append(defined)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.pandora-xlsx-', dir=output.parent) as temporary:
            staged = Path(temporary) / 'workbook.xlsx'
            workbook.save(staged)
            report = inspect_workbook(staged)
            _exclusive_publish(staged, output)
        report.update(path=str(output), created=True, recalculated=False)
        return report
    finally:
        workbook.close()


def _archive_metadata(path):
    """Read real cache presence; data_only None alone cannot distinguish empty text."""
    import posixpath
    from openpyxl.utils.cell import range_boundaries
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        if len(infos) > 10000 or sum(info.file_size for info in infos) > MAX_ARCHIVE_BYTES:
            raise ValueError('Workbook archive exceeds inspection limits.')
        wb = ET.fromstring(archive.read('xl/workbook.xml'))
        rels = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
        targets = {rel.attrib['Id']: rel.attrib['Target'] for rel in rels}
        metadata = {}
        total = 0
        for sheet in wb.findall('m:sheets/m:sheet', _NS):
            target = targets[sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']]
            target = target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join('xl', target))
            root = ET.fromstring(archive.read(target))
            # Merges allocate cells during openpyxl's normal load, even when the
            # archive contains only a single cell. Bound that work before load.
            merge_cells = 0
            for merge in root.findall('m:mergeCells/m:mergeCell', _NS):
                left, top, right, bottom = range_boundaries(_range(merge.attrib.get('ref'), 'merged range'))
                merge_cells += (right - left + 1) * (bottom - top + 1)
                if merge_cells > MAX_CELLS:
                    raise ValueError('Workbook merged ranges exceed inspection cell limits.')
            for cell in root.findall('m:sheetData/m:row/m:c', _NS):
                total += 1
                if total > MAX_CELLS:
                    raise ValueError('Workbook exceeds supported inspection cell limits.')
                if cell.find('m:f', _NS) is not None:
                    value = cell.find('m:v', _NS)
                    present = value is not None and (value.text is not None or cell.attrib.get('t') == 'str')
                    metadata[(sheet.attrib['name'], cell.attrib['r'])] = present
        return metadata


def _json_value(value):
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return value.total_seconds()
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return str(value)


def inspect_workbook(path: Path, offset=0, limit=20) -> dict:
    """Report persisted values, formulas, caches and errors; never calculate them."""
    from openpyxl import load_workbook
    path = Path(path)
    if path.suffix.lower() != '.xlsx':
        raise ValueError('Inspection currently supports xlsx workbooks.')
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError('offset must be a nonnegative integer.')
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 200:
        raise ValueError('limit must be an integer between 1 and 200.')
    if path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError('Workbook exceeds inspection size limits.')
    caches = _archive_metadata(path)
    workbook = load_workbook(path, data_only=False, keep_links=False)
    values = None
    try:
        values = load_workbook(path, data_only=True, keep_links=False)
        cells, sheets, errors = [], [], []
        total, formula_count, cached_count = 0, 0, 0
        for ws in workbook:
            nonempty, formulas = 0, 0
            for cell in sorted(ws._cells.values(), key=lambda c: (c.row, c.column)):
                if cell.value is None:
                    continue
                nonempty += 1
                item = {'sheet': ws.title, 'cell': cell.coordinate, 'value': _json_value(cell.value), 'data_type': cell.data_type, 'number_format': cell.number_format}
                if cell.data_type == 'f':
                    formulas += 1
                    formula_count += 1
                    cached = values[ws.title][cell.coordinate]
                    present = caches.get((ws.title, cell.coordinate), False)
                    cached_count += int(present)
                    item.update(formula=_json_value(cell.value), cached_value=_json_value(cached.value), cached_result_present=present)
                    if cached.data_type == 'e':
                        errors.append({'sheet': ws.title, 'cell': cell.coordinate, 'error': cached.value, 'formula': _json_value(cell.value)})
                elif cell.data_type == 'e':
                    errors.append({'sheet': ws.title, 'cell': cell.coordinate, 'error': cell.value})
                if offset <= total < offset + limit:
                    cells.append(item)
                total += 1
            sheets.append({'name': ws.title, 'rows': ws.max_row, 'columns': ws.max_column,
                           'nonempty_cells': nonempty, 'formula_cells': formulas, 'tables': list(ws.tables),
                           'charts': len(ws._charts), 'freeze_panes': ws.freeze_panes,
                           'auto_filter': ws.auto_filter.ref, 'print_area': str(ws.print_area) if ws.print_area else None})
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        defined_names = workbook.defined_names
        named_ranges = ({name: value.attr_text for name, value in defined_names.items()} if hasattr(defined_names, 'items')
                        else {value.name: value.attr_text for value in defined_names.definedName})
        return {'format': 'xlsx', 'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest(),
                'sheets': sheets, 'named_ranges': named_ranges,
                'cells': cells, 'total_cells': total, 'offset': offset, 'limit': limit,
                'next_offset': offset + limit if offset + limit < total else None,
                'formula_count': formula_count, 'cached_formula_count': cached_count,
                'missing_cached_formula_count': formula_count - cached_count,
                'formula_errors': errors[:200], 'formula_error_count': len(errors),
                'calculation_verified': False, 'calculation_status': 'persisted_caches_only; no calculation performed'}
    finally:
        workbook.close()
        if values is not None:
            values.close()
