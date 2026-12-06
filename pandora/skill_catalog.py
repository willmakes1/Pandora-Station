"""Presentation-only input contracts for known authored catalog descriptions."""
from .bundled_calculator import (exact_calculator_definition, CALCULATOR_INPUT_CONTRACT,
                                 LEGACY_CALCULATOR_INPUT)


def catalog_description(row):
    """Do not change stored definitions, revisions, code, tests or custom prose.

    Only the exact known legacy calculator description is normalized. This is
    declared metadata, not verification that a skill implements its contract.
    Full read_skill/source inspection still returns the original saved data.
    """
    description = row.get('description', '')
    current = exact_calculator_definition()['description']
    legacy = current.replace(CALCULATOR_INPUT_CONTRACT, LEGACY_CALCULATOR_INPUT, 1)
    if row.get('id') == 'exact_calculator' and description == legacy:
        return current
    return description


def catalog_skill_summary(row):
    return dict(row, description=catalog_description(row))
