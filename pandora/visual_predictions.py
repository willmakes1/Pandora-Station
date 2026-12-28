"""Optional public expectations and outcome assessments for observe/act loops.

The model supplies task semantics. The host validates structure and evidence
bindings, never invents predictions, judges success, or changes belief truth.
"""
from copy import deepcopy
import json

from .visual_measurements import MEASURE_SCHEMA


PREDICTION_PROTOCOL = """For uncertain or consequential effects, optionally add prediction: a short observable
expected result and depends_on belief IDs (or @aliases declared now). Optionally
set pixels_changed to true if start and end pixels should differ, false if equal.
Or predict a pixel measure {expr, expected, each?} with inspect syntax. A lone
a reads the result, a,b read before,after. each:true checks every step and
pauses the remaining actions on mismatch or inconclusive evidence. Otherwise
only the completed sequence is checked. Pixel tests do not verify claims. At the next
checkpoint, compare the expectation with the supplied public evidence. If useful submit
outcome_review for that decision: matched, mismatched or uncertain, plus what you
observed. Judge only executed actions; an interrupted sequence is not automatically
a failed prediction. On mismatch/uncertainty, revisit the cited premises and their
original evidence; revise a belief or state an alternative and a next_check that
could distinguish explanations. Repetition is not independent evidence. Reviews
may accompany your next actions or a memory-only turn; no extra call is required.
Keep each field brief. These are your assessments, not host-verified facts.
"""

PREDICTION_SCHEMA = {'type': 'object', 'properties': {
    'expected': {'type': 'string', 'minLength': 1,
                 'description': 'Brief observable result expected after the proposed sequence.'},
    'pixels_changed': {'type': 'boolean',
                       'description': 'True predicts different start and end pixels after the full sequence.'},
    'measure': MEASURE_SCHEMA,
    'depends_on': {'type': 'array', 'items': {'type': 'string'},
                   'description': 'Premise belief IDs or @aliases declared in this decision.'}},
    'required': ['expected'], 'additionalProperties': False}

OUTCOME_REVIEW_SCHEMA = {'type': 'object', 'properties': {
    'decision_id': {'type': 'string', 'minLength': 1},
    'outcome': {'type': 'string', 'enum': ['matched', 'mismatched', 'uncertain']},
    'observed': {'type': 'string', 'minLength': 1,
                 'description': 'Brief evidence-based comparison, not private deliberation.'},
    'alternative': {'type': ['string', 'null'],
                    'description': 'Optional alternative explanation; omit or use null when unused.'},
    'next_check': {'type': ['string', 'null'],
                   'description': 'Optional observable test to distinguish explanations; omit or use null when unused.'}},
    'required': ['decision_id', 'outcome', 'observed'], 'additionalProperties': False}


def prediction_protocol():
    from .harness_templates import resolve_prompt
    return resolve_prompt('visual_predictions:PREDICTION_PROTOCOL', PREDICTION_PROTOCOL)


def prediction_properties():
    return {name: {'anyOf': [deepcopy(schema), {'type': 'null'}]}
            for name, schema in (('prediction', PREDICTION_SCHEMA), ('outcome_review', OUTCOME_REVIEW_SCHEMA))}


def validate_prediction_fields(decision, ledger, *, planned_actions):
    """Shared adapter/session validation before any memory or world mutation."""
    from .structured_response import schema_diagnostics
    from jsonschema import Draft202012Validator
    present = {key: decision[key] for key in ('prediction', 'outcome_review') if key in decision}
    if not present:
        return
    schema = {'type': 'object', 'properties': prediction_properties(), 'additionalProperties': False}
    if next(Draft202012Validator(schema).iter_errors(present), None) is not None:
        detail = schema_diagnostics(present, schema)
        error = ValueError('Prediction/review fields do not match their contract. ' + json.dumps(detail))
        error.diagnostic = detail
        raise error
    if ledger is None:
        raise ValueError('Prediction/review requires the public evidence archive.')
    ledger.validate_prediction_review(prediction=decision.get('prediction'),
        outcome_review=decision.get('outcome_review'),
        belief_updates=decision.get('belief_updates', []), planned_actions=planned_actions)
