"""Example product directions and source-attributed printer constraints.

These are context and design checks, not permission to sell or operate hardware.
"""
from copy import deepcopy
from itertools import permutations
import math

PRINTER_PROFILE = {
    'id': 'elegoo-centauri-carbon',
    'model': 'ELEGOO Centauri Carbon (original model)',
    'ownership_source': 'Example printer profile only; configure the actual printer before slicing.',
    'technology': 'FDM',
    'build_volume_mm': [256.0, 256.0, 256.0],
    'max_nozzle_c': 320,
    'max_bed_c': 110,
    'enclosed': True,
    'manufacturer_source': 'https://www.elegoo.com/pages/elegoo-centauri-carbon',
    'source_checked': '2026-11-22',
    'planning_edge_margin_mm': 5.0,
    'planning_margin_source': 'Pandora planning allowance for brim/supports; not a manufacturer restriction.',
    'nozzle_diameter_mm': None,
    'nozzle_note': 'Confirm installed nozzle before fine-detail and wall-width decisions.',
    'filament_inventory': [],
    'inventory_note': 'Available filament, dryer, fitted nozzle and calibration are not yet recorded.',
    'automatic_printer_control': False,
    'local_slicer': 'OrcaSlicer 2.5.3; explicit machine/nozzle, compatible filament/process and actual job receipt required',
}

PRODUCT_DIRECTIONS = [
    {'area': 'Wearables and cosplay', 'examples': 'Original costume accessories, modular armor panels, clasps and decorative trims.',
     'design_evidence': 'Wearer dimensions, clearance, attachment and assembly plan, rounded contact edges, flexible/rigid material choice.'},
    {'area': 'Tabletop gaming', 'examples': 'Original science-fiction or fantasy miniatures, terrain, bases, tokens and scenery for tabletop games.',
     'design_evidence': 'Named scale, sturdy fine features, stable base, separated parts, support-aware orientation, detail closeups.'},
    {'area': 'Mechanical requests', 'examples': 'Customer-dimensioned adapters, jigs, brackets, enclosures and replacement parts.',
     'design_evidence': 'Interface measurements, tolerances, STEP solid and STL, expected load/environment, fit coupon and physical test plan.'},
    {'area': 'Furniture assembly kits', 'examples': 'Modular connectors, spacers, trim and repeatable assembly parts combined with conventional structural members.',
     'design_evidence': 'BOM, fasteners, per-part quantities, exploded assembly, load direction, creep assumptions, prototype tests.'},
]


def workshop_context():
    return {
        'printer': deepcopy(PRINTER_PROFILE), 'product_directions': deepcopy(PRODUCT_DIRECTIONS),
        'research': 'Read public product pages for observed needs and shortcomings. Save source URL/date; '
                    'separate observations from design hypotheses. Listings do not establish sales or demand. '
                    'Develop original work; check licenses before incorporating third-party assets.',
        'workflow': 'Research → brief → parametric design → geometry and print-envelope checks → render/visual review '
                    '→ editable source and per-part exports → slicer and physical prototype → revise → portfolio.',
        'guide': 'docs/PRINT_PRODUCT_WORKSHOP.md',
        'limitations': 'Digital checks and model critiques do not establish strength, fit, comfort, successful printing or customer readiness. '
                       'Slicing is available through explicit slicer_profiles/slice_model operations; only an actual successful '
                       'job supplies toolpath evidence. No printer control, publication or sales integration is implied.',
    }


def check_print_envelope(dimensions_mm, *, margin_mm=None, build_volume_mm=None):
    """Check AABB dimensions in axis-aligned orientations; never claim packing/support proof."""
    def vector(value, label):
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValueError(label + ' must have three dimensions')
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in value):
            raise ValueError(label + ' must contain finite positive millimeters')
        return tuple(float(v) for v in value)
    dimensions = vector(dimensions_mm, 'Part')
    build = vector(build_volume_mm or PRINTER_PROFILE['build_volume_mm'], 'Build volume')
    margin = PRINTER_PROFILE['planning_edge_margin_mm'] if margin_mm is None else margin_mm
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(margin) or margin < 0:
        raise ValueError('Margin must be finite nonnegative millimeters')
    usable = (build[0]-2*margin, build[1]-2*margin, build[2]-margin)
    if min(usable) <= 0:
        raise ValueError('Margin leaves no printable volume')
    fitting = [list(rotation) for rotation in dict.fromkeys(permutations(dimensions))
               if all(part <= allowed+1e-8 for part, allowed in zip(rotation, usable))]
    return {'printer': PRINTER_PROFILE['id'], 'dimensions_mm': list(dimensions),
            'build_volume_mm': list(build), 'planning_usable_mm': list(usable),
            'edge_margin_mm': margin, 'fits_axis_aligned': bool(fitting),
            'fitting_dimensions_mm': fitting,
            'requires_split_or_orientation_review': not bool(fitting),
            'physical_print_verified': False,
            'note': 'Bounding-box check only; allowance is heuristic. Confirm orientation, supports, brim, bed exclusions '
                    'and material settings in the actual slicer. Does not test packing or arbitrary rotations.'}
