"""Shared fixed tool-argument grammar; no model-supplied rules."""
import json
from .skill_test_limits import MAX_TEST_CASES, MAX_SAVED_SUITES
from .local_skills import PRIMITIVE_ACTIONS

def _literal(text):
    return json.dumps(text)


def _field(name, rule):
    return _literal(json.dumps(name)) + ' ws ":" ws ' + rule


def _object(*fields, optional=()):
    return ('"{" ws ' + ' "," ws '.join(_field(*field) for field in fields)
            + ''.join(' ("," ws ' + _field(*field) + ')?' for field in optional) + ' "}" ws')


def _self_control_rules():
    from .self_controls import MAX_ACTION_CONTROLS, PERSONA_CONTROLS, VOICE_CONTROLS
    groups = ('persona', 'voice', 'appearance')
    rules = {'style-percent': '("100" | [1-9] [0-9]? | "0") ws',
             'style-height': '("1" [89] [0-9] | [2-6] [0-9] [0-9] | "7" [01] [0-9] | "720") ws',
             'style-one-two': '("1" ("." [0-9]+)? | "2" ("." "0"+)?) ws',
             'style-speed': '("0." ("2" [5-9] | [3-9]) [0-9]* ws | style-one-two)',
             'style-blend': '("0." ("0" [5-9] | [1-9]) [0-9]* ws | style-one-two)'}
    for group, keys in (('persona', PERSONA_CONTROLS), ('voice', VOICE_CONTROLS)):
        names = ' | '.join(_literal(json.dumps(key)) for key in keys)
        rules[group + '-entry'] = '(' + names + ') ws ":" ws style-percent'
    rules['appearance-entry'] = ' | '.join(_field(key, 'style-' + rule) for key, rule in (
        ('physics','percent'), ('height','height'), ('speed','speed'), ('blend','blend')))
    for group in groups:
        rules[group + '-open'] = _field(group, '"{" ws')
    # One entry consumes one slot even when the next entry starts another
    # group. Canonical group order admits every combination without duplicates.
    for slots in range(1, MAX_ACTION_CONTROLS + 1):
        for index, group in enumerate(groups):
            close = '"}" ws'
            if slots > 1:
                later = [f'{other}-open {other}-{slots - 1}' for other in groups[index + 1:]]
                if later:
                    close += ' ("," ws (' + ' | '.join(later) + '))?'
                close = f'("," ws {group}-{slots - 1} | {close})'
            rules[f'{group}-{slots}'] = group + '-entry ' + close
    rules['style-groups'] = ' | '.join(f'{group}-open {group}-{MAX_ACTION_CONTROLS}' for group in groups)
    return rules


SELF_CONTROL_RULES = _self_control_rules()


def _operation_object(variants):
    # Share the operation key and outer braces without relaxing branch fields.
    branches = []
    for operation, fields, optional in variants:
        body = operation + ' ws'
        body += ''.join(' "," ws ' + _field(*field) for field in fields)
        body += ''.join(' ("," ws ' + _field(*field) + ')?' for field in optional)
        branches.append(body)
    return '"{" ws ' + _field('operation', '(' + ' | '.join(branches) + ')') + ' "}" ws'


# Canonical parameter order follows the public tool contract. Keys omitted by
# optional self-inspection arguments remain optional; arbitrary keys do not.
_SELF_READ = _field('section', 'string') + ''.join(
    ' ("," ws ' + _field(name, rule) + ')?' for name, rule in
    (('query', 'string'), ('id', 'string'), ('offset', 'integer'), ('limit', 'integer'), ('pointer', 'string'), ('compare_to', 'string'), ('view', 'string')))
_SKILL_FIELDS = (('id', 'string'), ('name', 'string'), ('description', 'string'), ('expected_revision', 'integer'))
# Reuse canonical primitive call schemas inside test outputs. Their parameter
# values remain independently authored expectations, never actual-output copies.
_TEST_ACTION = _object(('action', '(' + ' | '.join(
    {'export_draft': 'te', 'generate_image': 'ti'}.get(name, 'call-' + name.replace('_', '-'))
    for name in sorted(PRIMITIVE_ACTIONS)) + ')'))
TEST_OUTPUT_RULES = {'ta': _TEST_ACTION,
                     'tcalls': '"[" ws (ta ("," ws ta){0,3})? "]" ws',
                     # Workflow exports may refer to an earlier draft step;
                     # host validation still checks that dependency and kind.
                     'te': _literal('"export_draft"') + ' ws "," ws ' + _field('parameters', '(' +
                         _object(('id', 'string')) + ' | ' + _object(('from_step', '[0-2] ws')) + ')'),
                     'ti': _literal('"generate_image"') + ' ws "," ws ' + _field('parameters', _object(('prompt', 'string')))}
_TEST_EXPECTED = ('"{" ws (' + _field('text', 'string') + ' ("," ws ' + _field('actions', 'tcalls') +
                  ')? | ' + _field('actions', 'tcalls') + ') "}" ws')
_TEST_CASE = _object(('context', 'object'), ('expected', _TEST_EXPECTED))
TEST_OUTPUT_RULES['tcase'] = _TEST_CASE
TEST_CASES_RULE = '"[" ws tcase ("," ws tcase){0,' + str(MAX_TEST_CASES - 1) + '} "]" ws'
TEST_CASES_REF = 'tcases'


def saved_suites_rule(item='string'):
    return '"[" ws ' + item + ' ("," ws ' + item + '){1,' + str(MAX_SAVED_SUITES - 1) + '} "]" ws'


_PATCH_EDIT = _object(('old', 'string'), ('new', 'string'))
PATCH_EDITS_RULE = '"[" ws ' + _PATCH_EDIT + ' ("," ws ' + _PATCH_EDIT + '){0,2} "]" ws'
IMAGE_ID_RULE = _literal('"') + ' [0-9]{8} "T" [0-9]{6} "-" [a-f0-9]{10} ' + _literal('"')

_EMAIL_ASSET = '(' + _object(('source', '(' + _literal('"image"') + ' | ' + _literal('"draft"') + ')'), ('id', 'string'), optional=(('inline', 'boolean'),)) + ' | ' + _object(('source', _literal('"vm"')), ('area', '(' + _literal('"work"') + ' | ' + _literal('"data"') + ')'), ('path', 'string'), ('sha256', 'string'), optional=(('inline', 'boolean'),)) + ')'
EMAIL_PARAMETERS = _operation_object((
    (_literal('"send"'), (('subject', 'string'), ('body', 'string')), (('attachments', '"[" ws (' + _EMAIL_ASSET + ' ("," ws ' + _EMAIL_ASSET + '){0,7})? "]" ws'),)),
    (_literal('"status"'), (), (('receipt_id', 'string'),))))

def _workspace_parameter_rule():
    from .workspace_registry import WORKSPACE_REGISTRY, operation_schema
    from .schema_grammar import schema_rule
    return schema_rule({'anyOf':[operation_schema(name) for name in WORKSPACE_REGISTRY]})


PARAMETER_RULES = {
    'email_owner': EMAIL_PARAMETERS,
    'mini_task': _workspace_parameter_rule(),
    'compare_plan': _object(('id','string'),('activity_ids','"[" ws string ("," ws string){0,11} "]" ws')),
    'repair_skill': _operation_object((
        (_literal('"request"'), (('id', 'string'), ('revision', 'integer'), ('goal', 'string'), ('from_test', 'string')), ()),
        (_literal('"inspect"'), (('id', 'string'),), (('offset', 'integer'),)),
        ('(' + _literal('"status"') + ' | ' + _literal('"cancel"') + ' | ' + _literal('"delete"') + ')', (('id', 'string'),), ()))),
    'adopt_skill': _object(('id', 'string'), ('expected_revision', 'integer'), ('proposal_id', 'string'), optional=(('from_test', 'string'),)),
    'code_assist': _operation_object((
        (_literal('"create"'), (('id','string'),('name','string'),('description','string'),('goal','string'),('cases',TEST_CASES_REF)), ()),
        (_literal('"compare"'), (('id','string'),('activity_ids','"[" ws string ("," ws string){0,11} "]" ws')), ()),
        (_literal('"plan"'), (), (('goal', 'string'),)),
        ('(' + _literal('"request"') + ' | ' + _literal('"review"') + ')', (('id', 'string'), ('revision', 'integer'), ('goal', 'string')), ()),
        (_literal('"consult"'), (('goal', 'string'),), (('draft_id', 'string'),)),
        (_literal('"inspect"'), (('id', 'string'),), (('offset', 'integer'),)),
        ('(' + _literal('"cancel"') + ' | ' + _literal('"delete"') + ')', (('id', 'string'),), ()))),
    'adjust_self': '"{" ws style-groups "}" ws',
    'ask_user': _object(('text', 'string'), optional=(('options', '"[" ws string ("," ws string){0,11} "]" ws'),)),
    'change_outfit': '(' + _object(('outfit', 'string')) + ' | ' + _object(('top', 'string'), ('bottom', 'string')) + ')',
    'recolor_outfit': 'object',
    'generate_image': ('"{" ws ' + _field('prompt', 'string') + ' ("," ws '
                       + _field('use_references', 'boolean') + ')? "}" ws'),
    'show_image': _object(('id', '(' + _literal('"latest"') + ' | ' + IMAGE_ID_RULE + ') ws')),
    'gesture': _object(('clip', 'string'), ('duration', 'number')),
    'image_draft': _object(('prompt', 'string')),
    'journal': _object(('text', 'string')),
    'read_knowledge': _object(('query', 'string'), ('limit', 'integer')),
    'read_self': '"{" ws ' + _SELF_READ + ' "}" ws',
    'read_skill': _object(('id', 'string'), ('revision', 'integer')),
    'remove_artifact': _object(('id', IMAGE_ID_RULE + ' ws')),
    'remove_knowledge': _object(('kind', 'string'), ('id', 'string')),
    'remove_skill': _object(('id', 'string'), ('expected_revision', 'integer')),
    'run_skill': ('"{" ws ' + _field('id', 'string') + ' "," ws ' + _field('revision', 'integer')
                  + ' ("," ws (' + _field('input', 'object') + ' | ' + _field('input_ref', 'string') + '))? "}" ws'),
    'test_skill': '(' + _object(('id', 'string'), ('revision', 'integer'), ('from_test', 'string')) + ' | ' +
                  _object(('id', 'string'), ('revision', 'integer'), ('from_tests', saved_suites_rule())) + ' | ' +
                  _object(('id', 'string'), ('revision', 'integer'), ('cases', TEST_CASES_REF)) + ')',
    'speak': _object(('text', 'string')),
    'update_agenda': _object(('text', 'string')),
    'update_knowledge': _object(('patch', 'object')),
    'update_skill': '(' + _object(*_SKILL_FIELDS, ('steps', 'array'), optional=(('from_test', 'string'),)) + ' | ' + _object(*_SKILL_FIELDS, ('code', 'string'), optional=(('from_test', 'string'),)) + ' | ' + _object(('id', 'string'), ('expected_revision', 'integer'), ('edits', PATCH_EDITS_RULE), optional=(('from_test', 'string'),)) + ' | ' + _object(('id', 'string'), ('expected_revision', 'integer'), ('proposal_id', 'string'), optional=(('from_test', 'string'),)) + ')',
    'wait': _object(('seconds', 'number')),
    'walk': _object(('x', 'number'), ('z', 'number'), ('duration', 'number')),
    'write_draft': '(' + _object(('title', 'string'), ('text', 'string'), optional=(('revises', 'string'),)) + ' | ' +
        _object(('title','string'), ('from_skill_result','string'), ('source_sha256','string'), optional=(('revises','string'),)) + ')',
    'export_draft': _object(('id', 'string')),
}

# Shared contracts own ordinary argument fields across providers. Specialized
# grammars retain grounding and bounded nested skill/control representations.
from .capability_registry import parameter_schema as _parameter_schema
from .schema_grammar import schema_rule as _schema_rule
for _action in ('mini_task','read_self','read_skill','remove_skill','remove_knowledge',
                'ask_user','change_outfit','generate_image','gesture','image_draft','journal',
                'read_knowledge','speak','wait','walk','write_draft','export_draft','adopt_skill',
                'compare_plan','repair_skill'):
    PARAMETER_RULES[_action] = _schema_rule(_parameter_schema(_action))
