"""Fixed native reply/tool grammar; strict Python validators still own policy.

The syntax requires one visible reply or one complete tool envelope. Simple
actions also require their actual parameter fields. Complex graph, control and
skill contents retain the existing bounded semantic validators after decoding.
No grammar text, rule name or native option is taken from model output.
"""
import json

from .conversation_tools import CONVERSATION_ACTIONS
from .reflection_grammar import IDLE_PLAN_GRAMMAR


from .tool_grammar import PARAMETER_RULES, SELF_CONTROL_RULES, TEST_CASES_REF, TEST_OUTPUT_RULES, _literal, _field, _object


if set(PARAMETER_RULES) != CONVERSATION_ACTIONS:
    raise RuntimeError('The fixed conversation grammar must cover every registered action.')

_rules = [
    'root ::= reply | tool',
    r'reply ::= "[reply]" [^\x00]+',
    'tool ::= "[tool]" ws "{" ws ' + _field('action', '(' + ' | '.join(
        'call-' + name.replace('_', '-') for name in sorted(CONVERSATION_ACTIONS)) + ')') + ' "}"',
]
for _name in sorted(CONVERSATION_ACTIONS):
    _rule = _name.replace('_', '-')
    _rules.append('call-' + _rule + ' ::= ' + _literal(json.dumps(_name)) +
                  ' ws "," ws ' + _field('parameters', 'params-' + _rule))
    _rules.append('params-' + _rule + ' ::= ' + PARAMETER_RULES[_name])
_rules.extend(line for line in IDLE_PLAN_GRAMMAR.splitlines()
              if line.split(' ::= ', 1)[0] in {'value', 'object', 'array', 'string', 'number', 'ws', TEST_CASES_REF, *TEST_OUTPUT_RULES, *SELF_CONTROL_RULES})
_rules.append('integer ::= ("0" | [1-9] [0-9]*) ws')
_rules.append('boolean ::= ("true" | "false") ws')
CONVERSATION_TOOL_GRAMMAR = '\n'.join(_rules)
CONVERSATION_TOOL_GBNF = CONVERSATION_TOOL_GRAMMAR

REPLY_GRAMMAR = 'root ::= "[reply]" [^\\x00]+'


def selected_tool_grammar(action, catalog=None, *, ground_read_lookups=True, operation=None, payload_mode=None, allow_reconsider=False):
    if type(allow_reconsider) is not bool:
        raise ValueError('allow_reconsider must be a boolean.')
    if action not in CONVERSATION_ACTIONS:
        raise ValueError('Unknown selected conversation action.')
    from .operation_routes import validate_selected_operation, operation_parameter_grammar, operation_schema
    validate_selected_operation(action, operation)
    mode_schema = None
    if payload_mode is not None:
        if action != 'mini_task' or operation is None:
            raise ValueError('A payload mode requires a selected workspace operation.')
        mode_schema = operation_schema(operation, payload_mode=payload_mode)
    rule = action.replace('_', '-')
    selected = [line for line in _rules if not line.startswith(('root ::=', 'tool ::='))]
    if action == 'gesture':
        # Authored clips can change while the app is running. Both the native
        # grammar and JSON schema must name real clips, never example IDs.
        from .capability_registry import parameter_schema
        from .tool_grammar import _schema_rule
        selected = [line for line in selected if not line.startswith('params-gesture ::=')]
        selected.append('params-gesture ::= ' + _schema_rule(parameter_schema('gesture')))
    if action == 'mini_task' and catalog is not None and catalog.get('local_website_edit'):
        if operation is not None and operation != 'write':
            raise ValueError('The pinned website write cannot select another workspace operation.')
        from .local_website import SITE_PATH
        from .tool_grounding import validate_catalog
        validate_catalog(catalog)
        selected = [line for line in selected if not line.startswith('params-mini-task ::=')]
        selected.append('params-mini-task ::= ' + _object(
            ('operation', _literal('"write"') + ' ws'),
            ('path', _literal(json.dumps(SITE_PATH)) + ' ws'),
            ('content', 'string')))
    elif operation is not None:
        from .schema_grammar import schema_rule
        selected = [line for line in selected if not line.startswith('params-mini-task ::=')]
        selected.append('params-mini-task ::= ' + (schema_rule(mode_schema) if mode_schema is not None
                                                  else operation_parameter_grammar(operation)))
    if action == 'remove_knowledge' and catalog is not None and 'knowledge_targets' in catalog:
        from .tool_grounding import validate_catalog
        catalog = validate_catalog(catalog)
        targets = catalog['knowledge_targets']
        if not targets:
            raise ValueError('No active knowledge targets are available.')
        variants = [_object(('kind', _literal(json.dumps(row['kind'])) + ' ws'),
                            ('id', _literal(json.dumps(row['id'])) + ' ws')) for row in targets]
        selected = [line for line in selected if not line.startswith('params-' + rule + ' ::=')]
        selected.append('params-' + rule + ' ::= ' + ' | '.join(variants))
    if action in {'show_image', 'remove_artifact'} and catalog is not None and 'image_ids' in catalog:
        from .tool_grounding import validate_catalog
        catalog = validate_catalog(catalog)
        choices = catalog['image_ids']
        if not choices:
            raise ValueError('No saved images are available.')
        if action == 'show_image' and not catalog.get('explicit_image_target'):
            choices = ['latest', *choices]
        identifier = '(' + ' | '.join(_literal(json.dumps(value)) for value in choices) + ') ws'
        selected = [line for line in selected if not line.startswith('params-' + rule + ' ::=')]
        selected.append('params-' + rule + ' ::= ' + _object(('id', identifier)))
    # Canonical primitive rules also describe expected skill output calls.
    # Retain their dependencies; the tool root still selects only this action.
    if action == 'write_draft' and catalog is not None:
        from .tool_grounding import validate_catalog
        catalog = validate_catalog(catalog)
        ids=catalog.get('revisable_draft_ids',[row['id'] for row in catalog.get('drafts',[])])
        choices = [_literal(json.dumps(identifier)) for identifier in ids]
        optional = (('revises', '(' + ' | '.join(choices) + ') ws'),) if choices else ()
        required = ()
        if 'required_draft_parent' in catalog:
            required = (('revises', _literal(json.dumps(catalog['required_draft_parent'])) + ' ws'),)
            optional = ()
        variants=[_object(('title', 'string'), ('text', 'string'), *required, optional=optional)]
        for source in catalog.get('skill_outputs',[]):
            variants.append(_object(('title','string'),('from_skill_result',_literal(json.dumps(source['id']))+' ws'),
                ('source_sha256',_literal(json.dumps(source['sha256']))+' ws'),*required, optional=optional))
        parameters = '(' + ' | '.join(variants) + ')'
        selected = [line if not line.startswith('params-write-draft ::=') else
                    'params-write-draft ::= ' + parameters for line in selected]
    if action == 'export_draft' and catalog is not None:
        from .tool_grounding import validate_catalog
        catalog = validate_catalog(catalog)
        choices = [_literal(json.dumps(row['id'])) for row in catalog.get('drafts', [])]
        if not choices: raise ValueError('No observed draft is available for export.')
        parameters = _object(('id', '(' + ' | '.join(choices) + ') ws'))
        selected = [line if not line.startswith('params-export-draft ::=') else
                    'params-export-draft ::= ' + parameters for line in selected]
    if action == 'adopt_skill' and catalog is not None:
        from .tool_grounding import validate_catalog, adoptable_proposals
        catalog = validate_catalog(catalog)
        variants = []
        for job in adoptable_proposals(catalog):
            references = [] if job.get('kind') == 'creation' else [test['id'] for test in catalog.get('test_suites', []) if test['skill_id'] == job['skill_id']]
            optional = (('from_test', '(' + ' | '.join(_literal(json.dumps(value)) for value in references) + ') ws'),) if references else ()
            variants.append(_object(('id', _literal(json.dumps(job['skill_id'])) + ' ws'),
                ('expected_revision', _literal(str(job['source_revision'])) + ' ws'),
                ('proposal_id', _literal(json.dumps(job['id'])) + ' ws'), optional=optional))
        if not variants: raise ValueError('No ready coding proposal matches an enabled current skill.')
        selected = [line for line in selected if not line.startswith('params-adopt-skill ::=')]
        selected.append('params-adopt-skill ::= ' + ' | '.join(variants))
    if action == 'repair_skill' and catalog is not None:
        from .tool_grounding import validate_catalog
        catalog = validate_catalog(catalog); variants = []
        for row in catalog['skills']:
            references = [r['id'] for r in catalog.get('test_suites', []) if r['skill_id'] == row['id']]
            if row['enabled'] and references:
                variants.append(_object(('operation', _literal('"request"') + ' ws'),
                    ('id', _literal(json.dumps(row['id'])) + ' ws'), ('revision', _literal(str(row['revision'])) + ' ws'),
                    ('goal', 'string'), ('from_test', '(' + ' | '.join(_literal(json.dumps(x)) for x in references) + ') ws')))
        for row in catalog.get('repair_jobs', []):
            from .skill_repairs import ACTIVE
            variants.append(_object(('operation', _literal('"status"') + ' ws'),
                ('id', _literal(json.dumps(row['id'])) + ' ws')))
            variants.append(_object(('operation', _literal('"inspect"') + ' ws'),
                ('id', _literal(json.dumps(row['id'])) + ' ws'), optional=(('offset', 'integer'),)))
            operation = 'cancel' if row['status'] in ACTIVE else 'delete'
            variants.append(_object(('operation', _literal(json.dumps(operation)) + ' ws'),
                ('id', _literal(json.dumps(row['id'])) + ' ws')))
        if not variants: raise ValueError('Discover an enabled skill with saved tests or an existing repair before repair_skill.')
        selected = [line for line in selected if not line.startswith('params-repair-skill ::=')]
        selected.append('params-repair-skill ::= ' + ' | '.join(variants))
    if action == 'code_assist' and catalog is not None:
        from .tool_grounding import validate_catalog
        catalog = validate_catalog(catalog)
        variants = [_object(('operation', '(' + _literal('"request"') + ' | ' + _literal('"review"') + ') ws'),
            ('id', _literal(json.dumps(row['id'])) + ' ws'),
            ('revision', _literal(str(row['revision'])) + ' ws'), ('goal', 'string'))
            for row in catalog['skills'] if row['enabled']]
        draft_ids = [_literal(json.dumps(row['id'])) for row in catalog.get('drafts', [])]
        variants.append(_object(('operation',_literal('"create"')+' ws'),('id','string'),('name','string'),
                                ('description','string'),('goal','string'),('cases',TEST_CASES_REF)))
        optional = (('draft_id', '(' + ' | '.join(draft_ids) + ') ws'),) if draft_ids else ()
        variants.append(_object(('operation', _literal('"consult"')+' ws'), ('goal', 'string'), optional=optional))
        variants.append(_object(('operation', _literal('"plan"')+' ws'), optional=(('goal', 'string'),)))
        from .plan_comparison import comparison_targets
        evidence_ids=comparison_targets(catalog)
        if evidence_ids:
            reference='('+' | '.join(_literal(json.dumps(i)) for i in evidence_ids)+') ws'
            array='"[" ws '+reference+' ("," ws '+reference+'){0,11} "]" ws'
            for row in catalog.get('code_jobs',[]):
                if row.get('kind')=='planning' and row['status']=='reviewed':
                    variants.append(_object(('operation',_literal('"compare"')+' ws'),
                        ('id',_literal(json.dumps(row['id']))+' ws'),('activity_ids',array)))
        for row in catalog.get('code_jobs', []):
            variants.append(_object(('operation', _literal('"inspect"') + ' ws'),
                                    ('id', _literal(json.dumps(row['id'])) + ' ws'), optional=(('offset', 'integer'),)))
            operation = 'cancel' if row['status'] in {'queued', 'running'} else 'delete'
            variants.append(_object(('operation', _literal(json.dumps(operation)) + ' ws'),
                                    ('id', _literal(json.dumps(row['id'])) + ' ws')))
        if not variants: raise ValueError('Discover a saved skill or code job before using code_assist.')
        selected = [line for line in selected if not line.startswith('params-code-assist ::=')]
        selected.append('params-code-assist ::= ' + ' | '.join(variants))
    if action == 'compare_plan' and catalog is not None:
        from .tool_grounding import validate_catalog
        from .plan_comparison import comparison_targets
        catalog=validate_catalog(catalog)
        ids=comparison_targets(catalog)
        jobs=[row['id'] for row in catalog.get('code_jobs',[]) if row.get('kind')=='planning' and row['status']=='reviewed']
        if not ids or not jobs:raise ValueError('Discover a completed task plan and saved activities before comparing.')
        reference='('+' | '.join(_literal(json.dumps(i)) for i in ids)+') ws'
        job='('+' | '.join(_literal(json.dumps(i)) for i in jobs)+') ws'
        array='"[" ws '+reference+' ("," ws '+reference+'){0,11} "]" ws'
        selected=[line for line in selected if not line.startswith('params-compare-plan ::=')]
        selected.append('params-compare-plan ::= '+_object(('id',job),('activity_ids',array)))
    if action == 'read_self' and catalog is not None:
        from .tool_grounding import validate_catalog
        from .self_inspection import SECTIONS
        from .workspace_registry import WORKSPACE_REGISTRY
        catalog=validate_catalog(catalog)
        # Exact registered operations are documentation addresses served by
        # self_inspection, even when executing mini_task is disabled. This enum
        # grants only a read; action selection and dispatch still own permission.
        documented_tools = sorted(CONVERSATION_ACTIONS | set(WORKSPACE_REGISTRY))
        variants=[]
        for section in sorted(SECTIONS):
            identifiers=(catalog.get('lookup_ids',{}).get(section,[row['id'] for row in catalog[section]]) if section in ('skills','tasks') and ground_read_lookups else
                         [row['id'] for row in catalog.get('code_jobs', [])] if section == 'code_jobs' else
                         [row['id'] for row in catalog.get('repair_jobs', [])] if section == 'repairs' else
                         [row['id'] for row in catalog.get('drafts', [])] if section == 'drafts' else
                         catalog.get('configuration_lookup_ids') if section == 'configuration' else
                         documented_tools if section=='tools' else None)
            id_rule=('('+' | '.join(_literal(json.dumps(value)) for value in ['',*identifiers])+') ws'
                     if identifiers is not None else 'string')
            fields=_field('section',_literal(json.dumps(section))+' ws')
            for name,kind in (('query','string'),('id',id_rule),('offset','integer'),('limit','integer')):
                fields+=' ("," ws '+_field(name,kind)+')?'
            if section in {'configuration', 'activities', 'work_items', 'harness_workflows', 'harness_runs'}:
                fields+=' ("," ws '+_field('pointer','string')+')?'
            if section == 'configuration':
                fields+=' ("," ws '+_field('compare_to',id_rule)+')?'
            if section in {'configuration', 'activities', 'work_items', 'harness_workflows', 'harness_runs'}:
                fields+=' ("," ws '+_field('view','('+_literal('"fields"')+' | '+_literal('"records"')+') ws')+')?'
                fields+=' ("," ws '+_field('fields','"[" ws string ("," ws string)* "]" ws')+')?'
            variants.append('"{" ws '+fields+' "}" ws')
        selected=[line for line in selected if not line.startswith('params-read-self ::=')]
        selected.append('params-read-self ::= '+' | '.join(variants))
    if action in {'read_skill', 'run_skill'} and catalog is not None:
        from .tool_grounding import validate_catalog
        catalog = validate_catalog(catalog)
        identifiers = [row['id'] for row in catalog['skills'] if action == 'read_skill' or row['enabled']]
        if not identifiers: raise ValueError('No available saved skill; discover one before using this tool.')
        id_rule = '(' + ' | '.join(_literal(json.dumps(value)) for value in identifiers) + ') ws'
        # Build the grounded fields directly: registry-generated whitespace is
        # not a stable string-replacement target for the older _field helper.
        params = _object(('id', id_rule), ('revision', 'integer'))
        if action == 'run_skill':
            variants = [_object(('id', id_rule), ('revision', 'integer'), optional=(('input', 'object'),))]
            refs = [row['ref'] for row in catalog.get('input_sources', [])]
            if refs:
                variants.append(_object(('id', id_rule), ('revision', 'integer'),
                    ('input_ref', '(' + ' | '.join(_literal(json.dumps(ref)) for ref in refs) + ') ws')))
            params = '(' + ' | '.join(variants) + ')'
        selected = [line for line in selected if not line.startswith('params-' + rule + ' ::=')]
        selected.append('params-' + rule + ' ::= ' + params)
    if action == 'test_skill' and catalog is not None:
        from .tool_grounding import validate_catalog
        catalog = validate_catalog(catalog)
        variants = []
        for row in catalog['skills']:
            if not row['enabled']: continue
            fields = (('id', _literal(json.dumps(row['id'])) + ' ws'), ('revision', 'integer'))
            references = [test['id'] for test in catalog.get('test_suites', []) if test['skill_id'] == row['id']]
            if references:
                reference_rule = '(' + ' | '.join(_literal(json.dumps(value)) for value in references) + ') ws'
                variants.append(_object(*fields, ('from_test', reference_rule)))
                if len(references) >= 2:
                    from .tool_grammar import saved_suites_rule
                    variants.append(_object(*fields, ('from_tests', saved_suites_rule(reference_rule))))
            variants.append(_object(*fields, ('cases', TEST_CASES_REF)))
        if not variants: raise ValueError('No available saved skill; discover one before using this tool.')
        selected = [line for line in selected if not line.startswith('params-test-skill ::=')]
        selected.append('params-test-skill ::= ' + ' | '.join(variants))
    if action == 'update_skill' and catalog is not None:
        from .tool_grounding import validate_catalog
        catalog = validate_catalog(catalog)
        variants = []
        # New definitions use zero. Existing definitions use the observed head;
        # the dispatcher still rejects conflicts if the head changes later.
        for row in [*catalog['skills'], None]:
            fields = (('id', _literal(json.dumps(row['id'])) + ' ws' if row else 'string'),
                      ('name', 'string'), ('description', 'string'),
                      ('expected_revision', _literal(str(row['revision'] if row else 0)) + ' ws'))
            references = [test['id'] for test in catalog.get('test_suites', [])
                          if row and row['enabled'] and test['skill_id'] == row['id']]
            optional = (('from_test', '(' + ' | '.join(_literal(json.dumps(value)) for value in references) + ') ws'),) if references else ()
            variants.extend(_object(*fields, (key, value), optional=optional) for key, value in (('code', 'string'), ('steps', 'array')))
            if row:
                from .tool_grammar import PATCH_EDITS_RULE
                variants.append(_object(fields[0], fields[3], ('edits', PATCH_EDITS_RULE), optional=optional))
                for job in catalog.get('code_jobs', []):
                    if (row['enabled'] and job['status'] == 'ready' and job['skill_id'] == row['id']
                            and job['source_revision'] == row['revision']):
                        variants.append(_object(fields[0], fields[3],
                            ('proposal_id', _literal(json.dumps(job['id'])) + ' ws'), optional=optional))
        selected = [line for line in selected if not line.startswith('params-update-skill ::=')]
        selected.append('params-update-skill ::= ' + ' | '.join(variants))
    root = 'root ::= tool'
    if allow_reconsider:
        from .tool_reconsideration import SCHEMA
        from .schema_grammar import schema_rule
        root += ' | reconsider'
        selected.append('reconsider ::= \"[reconsider]\" ws ' + schema_rule(SCHEMA))
    return '\n'.join([root, 'tool ::= "[tool]" ws "{" ws ' +
        _field('action', 'call-' + rule) + ' "}"', *selected])
