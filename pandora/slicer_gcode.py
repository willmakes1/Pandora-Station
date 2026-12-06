"""Independent bounded G-code inspection; never a physical-print certification."""
from __future__ import annotations
import math
import re
from pathlib import Path

NUMBER = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
WORD = re.compile(r'([XYZEFIJKRST])\s*(' + NUMBER + ')', re.I)


def _first(value, default=None):
    if isinstance(value, list):
        value = value[0] if value else default
    return float(value) if value is not None else default


def inspect_gcode(path, machine, filament=None):
    """Track modal XYZ/E, heaters, deposited bounds, layers and unverified macros.

    Arcs are conservatively enclosed by their entire circle. Firmware macros and
    start/end service motions are reported separately, never treated as validated.
    """
    points = [tuple(float(n) for n in p.split('x')) for p in machine['printable_area']]
    low = [min(p[0] for p in points), min(p[1] for p in points), 0.]
    high = [max(p[0] for p in points), max(p[1] for p in points), float(machine['printable_height'])]
    rectangular = len(set(points)) == 4 and set(points) == {(low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1])}
    owned = machine.get('printer_model') == 'Elegoo Centauri Carbon'
    max_hotend = 320. if owned else _first(machine.get('nozzle_temperature_range_high'))
    max_bed = 110. if owned else None
    filament_low = _first((filament or {}).get('nozzle_temperature_range_low'))
    filament_high = _first((filament or {}).get('nozzle_temperature_range_high'))
    errors, warnings, unknown = [], [], set()
    def error(message):
        if message not in errors and len(errors) < 30:
            errors.append(message)
    def warning(message):
        if message not in warnings and len(warnings) < 30:
            warnings.append(message)
    if not rectangular:
        warning('Nonrectangular print bed: only bounding rectangle checked.')
    if max_hotend is None or max_bed is None:
        warning('Hardware heater maxima are not fully recorded for this machine.')
    xyz, e, relative, e_relative = [0., 0., 0.], 0., False, False
    hotend, bed = 0., 0.
    maxima = {'nozzle_c': 0., 'bed_c': 0.}
    minimum, maximum = [math.inf] * 3, [-math.inf] * 3
    moves, deposit, positive_e, layers, phase = 0, 0, 0., set(), 'startup'
    preview, outside_service, arcs = [], 0, 0
    declared_layers = 0
    excluded = machine.get('bed_exclude_area', [])
    exclusion = [tuple(float(n) for n in p.split('x')) for p in excluded]
    def excluded_point(p):
        if len(exclusion) < 3:
            return False
        inside = False
        j = len(exclusion) - 1
        for i, (x, y) in enumerate(exclusion):
            xj, yj = exclusion[j]
            if (y > p[1]) != (yj > p[1]) and p[0] < (xj-x)*(p[1]-y)/(yj-y)+x:
                inside = not inside
            j = i
        return inside
    with Path(path).open('r', encoding='utf8', errors='replace') as source:
        for number, line in enumerate(source, 1):
            if number > 10_000_000 or len(line) > 65536:
                error('G-code exceeds inspection limits.'); break
            marker = line.strip().lower()
            if marker.startswith(('; layer_change', ';layer_change', ';layer:', '; layer num/total_layer_count:')):
                phase = 'model'
            if 'end_gcode' in marker or 'machine end gcode' in marker:
                phase = 'end'
            if 'total layer number' in marker or marker.startswith(';layer_count:'):
                found = re.search(r'[:=]\s*(\d+)', marker)
                if found:
                    declared_layers = max(declared_layers, int(found[1]))
            code = line.split(';', 1)[0].strip()
            if not code:
                continue
            if re.search(r'\b[XYZEF]\s*[-+]?(?:nan|inf)', code, re.I):
                error('Nonfinite coordinate/extrusion/feed at line ' + str(number)); continue
            if '{' in code or '}' in code or re.search(r'\[[A-Za-z_]', code):
                error('Unexpanded placeholder at line ' + str(number)); continue
            command = code.split()[0].upper()
            words = {key.upper(): float(value) for key, value in WORD.findall(code[len(command):])}
            if not all(math.isfinite(value) for value in words.values()):
                error('Nonfinite number at line ' + str(number)); continue
            if command == 'G90': relative = False
            elif command == 'G91': relative = True
            elif command == 'M82': e_relative = False
            elif command == 'M83': e_relative = True
            elif command == 'G20': error('Inch-mode G-code is not supported by this validator.')
            elif command == 'G92':
                for i, key in enumerate('XYZ'):
                    if key in words: xyz[i] = words[key]
                if 'E' in words: e = words['E']
            elif command in {'M104', 'M109', 'M140', 'M190'}:
                temperature = words.get('S', words.get('R'))
                if temperature is None: continue
                nozzle = command in {'M104', 'M109'}
                if nozzle: hotend = temperature
                else: bed = temperature
                key = 'nozzle_c' if nozzle else 'bed_c'
                maxima[key] = max(maxima[key], temperature)
                limit = max_hotend if nozzle else max_bed
                if temperature < 0 or temperature > 500 or limit is not None and temperature > limit:
                    error(f'{key} target outside recorded limits at line {number}.')
            elif command in {'G0', 'G00', 'G1', 'G01', 'G2', 'G02', 'G3', 'G03'}:
                old = list(xyz)
                for i, key in enumerate('XYZ'):
                    if key in words: xyz[i] = xyz[i] + words[key] if relative else words[key]
                delta = words.get('E', 0.) if e_relative else words.get('E', e) - e
                if 'E' in words: e = e + delta
                if words.get('F', 1.) <= 0: error(f'Nonpositive feed rate at line {number}.')
                moves += 1
                bounds = [old, list(xyz)]
                if command in {'G2', 'G02', 'G3', 'G03'}:
                    arcs += 1
                    if 'I' not in words and 'J' not in words:
                        warning('Radius/other-plane arcs are unverified.'); unknown.add(command)
                    else:
                        cx, cy = old[0] + words.get('I', 0), old[1] + words.get('J', 0)
                        radius = math.hypot(words.get('I', 0), words.get('J', 0))
                        bounds += [[cx-radius, cy-radius, min(old[2], xyz[2])], [cx+radius, cy+radius, max(old[2], xyz[2])]]
                outside = any(any(p[i] < low[i]-.02 or p[i] > high[i]+.02 for i in range(3)) for p in bounds)
                if outside:
                    if phase == 'model' and delta > 1e-7: error(f'Deposition outside printable volume at line {number}.')
                    else: outside_service += 1
                if delta > 1e-7 and phase == 'model':
                    if hotend < 100: error(f'Deposition without a recorded hot nozzle at line {number}.')
                    if filament_low is not None and hotend < filament_low or filament_high is not None and hotend > filament_high:
                        error(f'Deposition nozzle temperature outside selected filament range at line {number}.')
                if delta > 1e-7 and math.dist(old, xyz) > 1e-7 and phase == 'model':
                    deposit += 1; positive_e += delta; layers.add(round(xyz[2], 4))
                    if excluded_point(xyz) or excluded_point(old): error(f'Deposition enters bed exclusion at line {number}.')
                    for p in bounds:
                        for i in range(3): minimum[i], maximum[i] = min(minimum[i], p[i]), max(maximum[i], p[i])
                    if len(preview) < 20000: preview.append([round(old[0], 3), round(old[1], 3), round(xyz[0], 3), round(xyz[1], 3)])
            elif command in {'G28', 'G21', 'M106', 'M107', 'M204', 'M205', 'M220', 'M221', 'M400', 'M84', 'M73', 'M900', 'M201', 'M203', 'M566', 'M572', 'M486', 'M75', 'M77', 'M862.3', 'M862.1', 'M862.5', 'M862.6', 'M115', 'M555', 'M569', 'G4', 'G17', 'G18', 'G19'}:
                if command in {'G18', 'G19'}: error('Non-XY arcs are not supported.')
            elif re.fullmatch(r'T0', command): pass
            else: unknown.add(command)
    if not deposit: error('No model deposition moves were found.')
    if not layers: error('No deposited layers were found.')
    if outside_service: warning(f'{outside_service} startup/end/travel moves leave the print envelope; firmware service travel requires review.')
    if unknown: warning('Firmware commands/macros are present and their hidden motion is not simulated.')
    if arcs: warning('Arc bounds use the full circle, a conservative enclosure.')
    if len(preview) == 20000: warning('Preview is capped at the first 20000 deposition segments.')
    return {'passed': not errors, 'review_required': bool(warnings), 'errors': errors, 'warnings': warnings,
            'moves': moves, 'deposition_moves': deposit, 'positive_extrusion_mm': round(positive_e, 4),
            'deposited_z_levels': len(layers), 'declared_layers': declared_layers or None,
            'deposition_bounds_mm': [minimum, maximum] if deposit else None, 'heater_maxima': maxima,
            'unverified_commands': sorted(unknown), 'physical_print_verified': False,
            'dispatch_ready': False, 'preview_segments': preview,
            'limits': 'Modal toolpath checks only; no firmware macro simulation, collision/strength proof, exhaustive exclusion-segment intersection, adhesion or actual print proof.'}


def write_preview(path, report, machine):
    area = [tuple(float(n) for n in p.split('x')) for p in machine['printable_area']]
    lowx, lowy = min(p[0] for p in area), min(p[1] for p in area)
    width, height = max(p[0] for p in area)-lowx, max(p[1] for p in area)-lowy
    segments = ' '.join(f'M{x1:g},{y1:g} L{x2:g},{y2:g}' for x1,y1,x2,y2 in report.pop('preview_segments', []))
    Path(path).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{lowx-5} {lowy-5} {width+10} {height+10}"><title>Deposited toolpath XY overview; capped segments; not physical proof</title><rect x="{lowx}" y="{lowy}" width="{width}" height="{height}" fill="#17212c"/><path d="{segments}" fill="none" stroke="#60d6cf" stroke-width="0.15"/></svg>', encoding='utf8')
