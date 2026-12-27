"""Factual joint image perception, without tasks or action advice."""
from __future__ import annotations
import base64
from copy import deepcopy
import hashlib
import io
import json
from .vision_messages import MAX_EDGE, MAX_ENCODED_BYTES, _checked_image

PAIR_VERSION = 'joint-visible-evidence-v3'
PAIR_PROMPT = (
    'Describe and compare only the two supplied images together. Use brief factual visual evidence. '
    'Each element label must be unique within its image, even when elements look alike. '
    'Use position or a short suffix to distinguish them; a label may recur in the other image. '
    'Describe distinct parts by shape, color and position, not just a scene-level summary. '
    'Give estimated normalized x,y,width,height boxes relative to each original image when possible '
    '(x left-to-right, y top-to-bottom, 0 to 1). Preserve colors, geometry, connections and text. '
    'Compare each changed element\'s actual position, appearance or text in IMAGE 1 versus IMAGE 2. '
    'The optional pixel_difference regions locate decoded pixel differences in original-image pixels; '
    'they do not identify objects, motion, causes or importance. Inspect those regions in both images. '
    'If a difference cannot be resolved visually, say so in uncertainties instead of inventing a change '
    'or claiming the whole image is unchanged. Unchanged matched features may still be reported. '
    'Omission is not disappearance. Mark unclear correspondence, visibility or change uncertain; never guess. '
    'Match only when visually supported and copy exact labels from each image into comparisons. '
    'IMAGE 1 and IMAGE 2 identify original inputs. '
    'An input may itself be a numbered contact sheet: preserve inner panel numbers in labels and positions. '
    'Never treat a whole sheet as one moment or its layout as scene motion. Chronology is unknown unless '
    'input roles specify it. Compare current to the identified reference panel, when supplied. '
    'Do not infer hidden state, rules, goals, success, causes or recommended actions. '
    'Separate uncertainty from facts. Stop after one complete JSON object.')

PAIR_CONTINUATION_PROMPT = (
    'A retained IMAGE 1 description is supplied as unverified model data from the same exact image. '
    'Inspect both images. Return a complete fresh image_2 description and comparison. '
    'Omit image_1 to reuse its description only if it remains adequate; return a complete replacement '
    'image_1 if its description is wrong or misses a detail needed for this comparison. '
    'Reuse its exact labels when retaining it. Do not infer that a previously omitted feature is new, '
    'or that an omitted current feature disappeared. Keep unclear matches uncertain.')

class PairDoesNotFit(ValueError):
    """Retain independent observations if a one-image reader cannot fit both."""


class PairReferenceError(ValueError):
    """Safe structural feedback; never include model-authored label values."""
    def __init__(self, path, reason):
        if reason not in ('empty_label', 'duplicate_label', 'unknown_image_label'):
            raise ValueError('Unknown joint image reference diagnostic.')
        super().__init__('Joint image evidence has an invalid label reference.')
        self.diagnostic = {'validator': 'image_label_reference', 'category': 'evidence_reference',
                           'phase': 'reference', 'path': list(path), 'reason': reason}


def pair_schema(single_schema):
    match = {'type': 'object', 'properties': {
        'image_1_label': {'type': 'string', 'description': 'Exact unique element label declared in image_1.'},
        'image_2_label': {'type': 'string', 'description': 'Exact unique element label declared in image_2.'},
        'change': {'enum': ['unchanged', 'changed', 'uncertain']},
        'visible_evidence': {'type': 'string', 'description': 'Concrete position, appearance or text in image_1 versus image_2; mark unresolved details uncertain.'}},
        'required': ['image_1_label', 'image_2_label', 'change', 'visible_evidence'], 'additionalProperties': False}
    return {'type': 'object', 'properties': {
        'image_1': deepcopy(single_schema), 'image_2': deepcopy(single_schema),
        'comparison': {'type': 'object', 'properties': {
            'correspondences': {'type': 'array', 'items': match},
            'uncertainties': {'type': 'array', 'items': {'type': 'string'}}},
            'required': ['correspondences', 'uncertainties'], 'additionalProperties': False}},
        'required': ['image_1', 'image_2', 'comparison'], 'additionalProperties': False}


def continuation_schema(full_schema):
    """Only omit the supplied reference inventory; the reconstructed pair stays strict."""
    if (set(full_schema.get('properties', {})) != {'image_1', 'image_2', 'comparison'}
            or full_schema.get('required') != ['image_1', 'image_2', 'comparison']
            or full_schema.get('additionalProperties') is not False):
        raise ValueError('Unsupported pair continuation schema.')
    result = deepcopy(full_schema)
    result['required'] = ['image_2', 'comparison']
    return result

def _pair_image_labels(evidence):
    labels = []
    for key in ('image_1', 'image_2'):
        values = [item['label'] for item in evidence[key]['elements']]
        seen = set()
        for index, label in enumerate(values):
            path = [key, 'elements', index, 'label']
            if not label.strip():
                raise PairReferenceError(path, 'empty_label')
            if label in seen:
                raise PairReferenceError(path, 'duplicate_label')
            seen.add(label)
        labels.append(values)
    return labels


def validate_pair_references(evidence):
    labels = [set(values) for values in _pair_image_labels(evidence)]
    for index, item in enumerate(evidence['comparison']['correspondences']):
        for field, known in zip(('image_1_label', 'image_2_label'), labels):
            if item[field] not in known:
                raise PairReferenceError(['comparison', 'correspondences', index, field], 'unknown_image_label')


def comparison_correction_schema(evidence, full_schema):
    """Constrain one comparison repair to already declared image elements.

    The caller retains the original image descriptions, asks only for this
    comparison object, then validates the complete reassembled observation
    against its original schema and references. No labels or matches are
    inferred here. Invalid image declarations require a different correction.
    """
    from jsonschema import Draft202012Validator

    validator = Draft202012Validator(full_schema)
    validator.validate(evidence)
    labels = _pair_image_labels(evidence)
    try:
        correction = deepcopy(full_schema['properties']['comparison'])
        rows = correction['properties']['correspondences']
        fields = rows['items']['properties']
        if correction.get('type') != 'object' or rows.get('type') != 'array':
            raise ValueError('Unsupported comparison correction schema.')
        empty_side = False
        for name, declared in zip(('image_1_label', 'image_2_label'), labels):
            field = fields[name]
            if not isinstance(field, dict):
                raise ValueError('Unsupported comparison label schema.')
            # Preserve all original restrictions (including custom enums or
            # patterns); a reference repair may only narrow the contract.
            allowed = [label for label in declared if validator.evolve(schema=field).is_valid(label)]
            if allowed:
                field['enum'] = allowed
            else:
                empty_side = True
        if empty_side:
            # JSON Schema forbids enum:[]. With an empty inventory no match
            # can be claimed; uncertainty remains available under its schema.
            if rows.get('minItems', 0) > 0:
                raise ValueError('Comparison schema requires a match but has no allowed labels.')
            rows['maxItems'] = 0
    except (KeyError, TypeError) as exc:
        raise ValueError('Unsupported comparison correction schema.') from exc
    Draft202012Validator.check_schema(correction)
    return correction

def _role(text):
    # Only allowlisted presentation labels; arbitrary prompt text stays private
    # to the reasoner and cannot become observer instructions.
    roles = {
        'Reference image: before_previous_sequence.': 'before_previous_sequence',
        'Reference image: previous_session_final.': 'previous_session_final',
        'Prior image; the indicated action was taken after this observation.': 'prior_observation',
        'Current image. Select the next action sequence from this observation.': 'current_observation',
        'Ordered observation sequence. Each numbered cell preserves one native frame.': 'observation_contact_sheet',
        'Checkpoint reference in cell 1; following cells are the labeled observation frames.': 'reference_and_observation_contact_sheet',
        'Contact sheet: reference at displayed_evidence.before_cell when present; historical images at history_cells; '
        'last cell is current. Cell numbers are display positions, not observation IDs.': 'reference_history_current_contact_sheet',
    }
    role = next((value for label, value in roles.items() if text.endswith(label)), 'unspecified_image')
    result = {'role': role}
    if role == 'reference_and_observation_contact_sheet':
        result['reference_cell'] = 1
    elif role == 'reference_history_current_contact_sheet':
        try:
            packet, _ = json.JSONDecoder().raw_decode(text.lstrip())
            display = packet.get('displayed_evidence', {})
            for source, target in (('before_cell', 'reference_cell'), ('current_cell', 'current_cell')):
                value = display.get(source)
                if type(value) is int and value > 0:
                    result[target] = value
        except (ValueError, AttributeError):
            pass
    return result

def image_roles(content):
    result, preceding = [], ''
    for part in content:
        if part.get('type') == 'text':
            preceding = part['text']
        elif part.get('type') == 'image_url':
            result.append(_role(preceding))
            preceding = ''
    return result

def _pixel_difference(first, second):
    """Literal bounded regions only; reuse the shared pixel comparison logic.

    Images are already decoded and size-checked by prepare_pair. No object
    identification, relevance ranking or temporal/goal inference is involved.
    RGBA differences can be invisible under transparency, so these regions
    locate pixels to inspect, not facts the observer must claim to see.
    """
    import numpy as np
    from .visual_changes import _box, _regions

    if first.size != second.size:
        return None
    shape = first.height, first.width
    before = np.frombuffer(first.tobytes(), dtype='<u4').reshape(shape)
    after = np.frombuffer(second.tobytes(), dtype='<u4').reshape(shape)
    mask = before != after
    if not mask.any():
        return None
    return {'basis': 'decoded_rgba_pixels',
            'regions_xywh': _regions(mask, _box(mask))}


def prepare_pair(parts, roles, *, max_images=2):
    """Preserve per-image vision allocation; pack only for one-image readers."""
    from PIL import Image, ImageDraw
    if len(parts) != 2 or len(roles) != 2:
        raise ValueError('Joint observation requires two images and roles.')
    images, identities, provider_parts = [], [], []
    for part in parts:
        url = part['image_url']['url']
        if not isinstance(url, str) or not url.startswith(('data:image/png;base64,', 'data:image/jpeg;base64,', 'data:image/webp;base64,')):
            raise ValueError('The observer accepts local inline PNG, JPEG or WebP images only.')
        raw = base64.b64decode(url.split(',', 1)[1], validate=True)
        _checked_image(raw, prepared=True)
        with Image.open(io.BytesIO(raw)) as source:
            pixels = source.convert('RGBA')
        images.append(pixels)
        # The provider content contract accepts PNG/JPEG. Decode WebP without
        # resizing; use lossless PNG only if native two-image transport is needed.
        if url.startswith('data:image/webp;'):
            encoded = io.BytesIO()
            pixels.save(encoded, format='PNG')
            provider_parts.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,'
                + base64.b64encode(encoded.getvalue()).decode('ascii')}} if len(encoded.getvalue()) <= MAX_ENCODED_BYTES else None)
        else:
            provider_parts.append(deepcopy(part))
        identities.append({'image_sha256': hashlib.sha256(raw).hexdigest(),
            'rgba_sha256': hashlib.sha256(pixels.tobytes()).hexdigest(),
            'width': pixels.width, 'height': pixels.height})
    metadata = {'version': PAIR_VERSION, 'images': [dict(identity, **role) for identity, role in zip(identities, roles)],
        'same_pixels': images[0].size == images[1].size and images[0].tobytes() == images[1].tobytes()}
    if not metadata['same_pixels']:
        difference = _pixel_difference(*images)
        if difference is not None:
            metadata['pixel_difference'] = difference
    layouts = [((sum(max(i.width + 4, 60) for i in images), max(i.height for i in images) + 20), 'horizontal'),
               ((max(max(i.width + 4, 60) for i in images), sum(i.height + 20 for i in images)), 'vertical')]
    layouts = [(size, direction) for size, direction in layouts if max(size) <= MAX_EDGE]
    packed = None
    if layouts and max_images < 2:
        size, direction = min(layouts, key=lambda item: abs(item[0][0] - item[0][1]))
        canvas = Image.new('RGBA', size, (24, 24, 24, 255))
        drawing, cells, x, y = ImageDraw.Draw(canvas), [], 0, 0
        for index, pixels in enumerate(images, 1):
            drawing.text((x + 2, y + 2), f'IMAGE {index}', fill=(255, 255, 255, 255))
            canvas.paste(pixels, (x + 2, y + 18))
            cells.append({'image': index, 'x': x + 2, 'y': y + 18, 'width': pixels.width, 'height': pixels.height})
            if direction == 'horizontal':
                x += max(pixels.width + 4, 60)
            else:
                y += pixels.height + 20
        output = io.BytesIO()
        canvas.save(output, format='PNG')
        raw = output.getvalue()
        if len(raw) <= MAX_ENCODED_BYTES:
            _checked_image(raw, prepared=True)
            packed = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(raw).decode('ascii')}}]
            metadata['sheet'] = {'width': canvas.width, 'height': canvas.height, 'cells': cells, 'native_pixels_preserved': True}
    if packed is None:
        if max_images < 2 or any(part is None for part in provider_parts):
            raise PairDoesNotFit('Native pair does not fit this reader image bounds; both independent observations are retained.')
        packed = provider_parts
        metadata['transport'] = 'native_two_images'
    else:
        metadata['transport'] = 'native_pixel_sheet'
    cache_key = json.dumps(metadata, sort_keys=True, separators=(',', ':'))
    return packed, metadata, cache_key
