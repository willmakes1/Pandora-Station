"""Comparison-only reference correction contracts; synthetic public evidence."""
from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator, ValidationError

from pandora.observer_comparison import (
    PairReferenceError, comparison_correction_schema, pair_schema, validate_pair_references,
)
from pandora.trial_models import OBSERVER_SCHEMA


def observation():
    def image(label):
        return {'description': 'Fixture.', 'elements': [
            {'label': label, 'appearance': 'solid', 'position': 'center'}],
            'visible_text': [], 'uncertainties': []}
    return {'image_1': image('first'), 'image_2': image('second'),
            'comparison': {'correspondences': [{'image_1_label': 'wrong',
                'image_2_label': 'second', 'change': 'uncertain', 'visible_evidence': 'Fixture.'}],
                'uncertainties': []}}


def test_repair_schema_restricts_each_side_and_never_mutates_original_evidence():
    evidence, full = observation(), pair_schema(OBSERVER_SCHEMA)
    before = deepcopy((evidence, full))
    schema = comparison_correction_schema(evidence, full)
    fields = schema['properties']['correspondences']['items']['properties']
    assert fields['image_1_label']['enum'] == ['first']
    assert fields['image_2_label']['enum'] == ['second']
    assert set(schema['properties']) == {'correspondences', 'uncertainties'}
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(evidence['comparison'])
    repaired = deepcopy(evidence['comparison'])
    repaired['correspondences'][0]['image_1_label'] = 'first'
    Draft202012Validator(schema).validate(repaired)
    combined = dict(evidence, comparison=repaired)
    Draft202012Validator(full).validate(combined)
    validate_pair_references(combined)
    assert (evidence, full) == before
    fields['image_1_label']['enum'].append('forged')
    assert evidence['image_1']['elements'][0]['label'] == 'first'


@pytest.mark.parametrize('side', ['image_1', 'image_2'])
def test_empty_image_inventory_allows_only_no_correspondences(side):
    evidence, full = observation(), pair_schema(OBSERVER_SCHEMA)
    evidence[side]['elements'] = []
    schema = comparison_correction_schema(evidence, full)
    assert schema['properties']['correspondences']['maxItems'] == 0
    Draft202012Validator.check_schema(schema)
    corrected = {'correspondences': [], 'uncertainties': ['No confident match.']}
    Draft202012Validator(schema).validate(corrected)
    validate_pair_references(dict(evidence, comparison=corrected))
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(evidence['comparison'])


@pytest.mark.parametrize('label', ['', '   ', 'first'])
def test_empty_or_duplicate_image_labels_cannot_use_fragment_correction(label):
    evidence = observation()
    evidence['image_1']['elements'].append(
        {'label': label, 'appearance': 'fixture', 'position': 'fixture'})
    with pytest.raises(PairReferenceError):
        comparison_correction_schema(evidence, pair_schema(OBSERVER_SCHEMA))


def test_invalid_original_schema_shape_cannot_be_treated_as_reference_only():
    evidence = observation()
    evidence['image_1']['elements'][0]['appearance'] = 7
    with pytest.raises(ValidationError):
        comparison_correction_schema(evidence, pair_schema(OBSERVER_SCHEMA))


def test_original_comparison_constraints_survive_narrowing():
    evidence, full = observation(), pair_schema(OBSERVER_SCHEMA)
    rows = full['properties']['comparison']['properties']['correspondences']
    rows['maxItems'] = 2
    rows['items']['properties']['image_1_label']['pattern'] = '^(first|wrong)$'
    evidence['image_1']['elements'].append(
        {'label': 'excluded', 'appearance': 'fixture', 'position': 'fixture'})
    schema = comparison_correction_schema(evidence, full)
    fields = schema['properties']['correspondences']['items']['properties']
    assert fields['image_1_label'] == {'type': 'string', 'pattern': '^(first|wrong)$', 'enum': ['first']}
    assert schema['properties']['correspondences']['maxItems'] == 2
    assert schema['additionalProperties'] is False


def test_empty_inventory_cannot_relax_required_match_constraint():
    evidence, full = observation(), pair_schema(OBSERVER_SCHEMA)
    evidence['image_1']['elements'] = []
    full['properties']['comparison']['properties']['correspondences']['minItems'] = 1
    with pytest.raises(ValueError, match='requires a match'):
        comparison_correction_schema(evidence, full)
