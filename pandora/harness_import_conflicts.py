"""Reviewed definition conflict choices; never rewrite arbitrary code or files."""
from copy import deepcopy
import re


def copy_support(item):
    if item.get('kind') == 'workflow':
        return True, 'Copies the graph under a new ID. Files and embedded text are unchanged.'
    if item.get('kind') == 'skill' and 'steps' in item.get('value', {}):
        return True, 'Copies declarative steps; known pinned skill references are checked.'
    return False, 'Keep existing, or edit and export separately. Opaque JavaScript and template identities cannot be copied safely here.'


def add_conflict_options(items, local_items):
    used = {row['id'] for row in [*items, *local_items]}
    for row in items:
        if row.get('status') != 'conflict':
            continue
        supported, explanation = copy_support(row)
        row['copy_supported'] = supported
        row['conflict_help'] = explanation
        if supported:
            kind, _, ident = row['id'].partition(':')
            maximum = 64 if kind == 'skill' else 96
            index = 1
            while True:
                suffix = '_copy' + (str(index) if index > 1 else '')
                candidate = ident[:maximum - len(suffix)] + suffix
                if kind + ':' + candidate not in used:
                    break
                index += 1
            row['suggested_id'] = candidate
            used.add(kind + ':' + candidate)


def _known_references(value):
    """Only this typed, pinned reference has a defined remapping contract."""
    for step in value.get('steps', []):
        if step.get('action') == 'read_skill':
            yield step['parameters']


def _mentions(value, identifier, *, top=True):
    """Conservatively detect opaque references; never use this to rewrite text."""
    if isinstance(value, dict):
        if value.get('action') == 'read_skill':
            return False  # Handled through its validated typed fields above.
        structural = {'operation', 'action', 'kind', 'path', 'source_path', 'output_path',
                      'filename', 'pointer', 'source', 'target', 'port', 'start'}
        if value.get('kind') in {'operation', 'checkpoint', 'branch'}:
            structural.add('id')  # Graph-local node IDs are not definition IDs.
        return any(_mentions(child, identifier, top=False) for key, child in value.items()
                   if key not in structural and not (top and key in {'id', 'name', 'title', 'description'}))
    if isinstance(value, list):
        return any(_mentions(child, identifier, top=False) for child in value)
    return isinstance(value, str) and bool(re.search(r'(?<![A-Za-z0-9_-])' + re.escape(identifier) + r'(?![A-Za-z0-9_-])', value))


def resolve_selection(preview, selected_ids=None, conflict_choices=None):
    """Validate the entire reviewed plan before any definition or file writes.

    Choices are keyed by original package item IDs: {action: keep} or
    {action: copy, new_id: ...}. Import receipts preserve those original IDs.
    """
    from .harness_packages import _selected, _hash
    selected = _selected(preview['items'], preview['default_selection'] if selected_ids is None else selected_ids)
    choices = {} if conflict_choices is None else conflict_choices
    if not isinstance(choices, dict):
        raise ValueError('Conflict choices must map package IDs to reviewed choices.')
    by_id = {row['id']: row for row in preview['items']}
    local = preview.get('local_definitions', {})
    selected_ids = {row['id'] for row in selected}
    for ident, choice in choices.items():
        if ident not in by_id or by_id[ident].get('status') != 'conflict':
            raise ValueError('Conflict choice no longer matches the preview; refresh and review.')
        if not isinstance(choice, dict) or choice.get('action') not in {'keep', 'copy'}:
            raise ValueError('Choose Keep existing or Import copy for ' + ident)
        allowed = {'action', 'new_id'} if choice['action'] == 'copy' else {'action'}
        if set(choice) != allowed:
            raise ValueError('Invalid conflict choice fields for ' + ident)
    result, skipped, mapping = [], [], {}
    reserved = set(local) | set(by_id)
    for original in selected:
        item = deepcopy(original)
        status = item['status']
        if status in {'incompatible', 'excluded'}:
            raise ValueError('An incompatible definition cannot be imported: ' + item['id'])
        if status == 'conflict':
            choice = choices.get(item['id'])
            if not choice:
                raise ValueError('Resolve the conflict for ' + item['id'] + ': choose Keep existing or Import copy.')
            if choice['action'] == 'keep':
                skipped.append({'id': item['id'], 'reason': 'kept_existing'})
                continue
            supported, reason = copy_support(item)
            if not supported:
                raise ValueError(item['id'] + ': ' + reason)
            new_id = choice['new_id']
            if item['kind'] == 'skill':
                from .local_skills import validate_skill_id
                validate_skill_id(new_id)
            else:
                from .harness_store import identifier
                identifier(new_id)
            target = item['kind'] + ':' + new_id
            if target in reserved:
                raise ValueError('Copy ID already exists or is included in this package: ' + target)
            reserved.add(target)
            mapping[item['id']] = target
            item.update(id=target, status='new', source_item_id=original['id'], source_content_sha256=original['content_sha256'])
            item['value']['id'] = new_id
        result.append(item)
    effective = {row.get('source_item_id', row['id']): row for row in result}
    changed_targets = {ident for ident, row in by_id.items() if row.get('kind') in {'workflow', 'skill'}
                       and ((ident not in effective and row.get('status') != 'identical') or ident in mapping)}
    for item in result:
        if item['status'] == 'identical':
            continue
        value = item.get('value')
        if not isinstance(value, dict):
            continue
        if mapping and 'code' in value:
            raise ValueError('Import copy cannot safely remap references in opaque JavaScript: ' + item['id']
                             + '. Keep the existing definition or omit this code and its dependents.')
        for target in changed_targets:
            if _mentions(value, target.partition(':')[2]):
                raise ValueError(item['id'] + ' contains an embedded reference to ' + target
                                 + '. Import cannot rewrite code, prompts or arbitrary payloads; edit the source package or keep matching definitions.')
        for reference in _known_references(value):
            ident = 'skill:' + reference['id']
            incoming = by_id.get(ident)
            if incoming is None:
                existing = local.get(ident)
                if existing is None or existing['revision'] != reference['revision']:
                    raise ValueError('Missing exact pinned skill dependency: ' + ident)
                continue
            if reference['revision'] != incoming['source_revision']:
                raise ValueError('Skill dependency names a revision not included in the package: ' + ident)
            chosen = effective.get(ident)
            if chosen is None:
                if incoming['status'] != 'identical':
                    raise ValueError(item['id'] + ' requires the incoming definition ' + ident
                                     + '; keeping a different local definition or omitting it is not compatible.')
                reference['revision'] = local[ident]['revision']
            elif chosen['status'] == 'identical':
                reference['revision'] = local[ident]['revision']
            else:
                reference['id'] = chosen['value']['id']
                reference['revision'] = 1
        digest = _hash(value)
        if digest != item['content_sha256']:
            item.setdefault('source_item_id', item['id'])
            item.setdefault('source_content_sha256', item['content_sha256'])
            item['content_sha256'] = digest
    return {'items': result, 'skipped': skipped, 'id_mapping': mapping,
            'omitted_definition_ids': sorted(set(by_id) - selected_ids),
            'conflict_choices': deepcopy({key: value for key, value in choices.items() if key in selected_ids})}
