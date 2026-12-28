"""Literal inspection of synthetic public PNGs only."""
from copy import deepcopy
import io
import json

from jsonschema import Draft202012Validator
from PIL import Image
import pytest

from pandora.visual_inspection import INSPECTION_SCHEMA, VisualInspection


BLACK = (0, 0, 0, 255)
RED = (255, 0, 0, 255)
CLEAR = (255, 0, 0, 0)


def frame(rows):
    image = Image.new('RGBA', (len(rows[0]), len(rows)))
    image.putdata([c for row in rows for c in row])
    data = io.BytesIO()
    image.save(data, format='PNG')
    return dict(frame_png=data.getvalue(), width=image.width, height=image.height)


@pytest.fixture
def pixels():
    return {'f1': frame([[BLACK, BLACK, RED, RED], [BLACK, RED, RED, BLACK], [BLACK, BLACK, BLACK, RED]]),
            'f2': frame([[BLACK, BLACK, RED, RED], [RED, CLEAR, CLEAR, RED], [RED, RED, RED, RED]])}


def pages(workspace, pixels, **request):
    offset = 0
    while True:
        query = dict(kind='inspect', **request, offset=offset)
        Draft202012Validator(INSPECTION_SCHEMA).validate(query)
        page = workspace.lookup(pixels, **query)
        assert page == json.loads(json.dumps(page)) and page['offset'] == offset
        yield page
        offset += len(page['items'])
        if page['next_offset'] is None:
            assert offset == page['total']
            break
        assert page['items'] and page['next_offset'] == offset


def test_crop_never_discards_pixels_when_the_palette_fills_mid_page():
    rows = [[(x, y, 100, x % 2 * 255) for x in range(131)] for y in range(3)]
    seen = {}
    for page in pages(VisualInspection(), {'f1': frame(rows)}, operation='crop',
                      ids=['f1'], box=[1, 1, 130, 2], limit=100):
        assert len(page['palette']) <= 64 and page['total'] == 6
        for item in page['items']:
            for dx, symbol in enumerate(item['grid']):
                seen[item['x'] + dx, item['y']] = page['palette'][symbol]
    assert seen == {(x, y): '#' + bytes(rows[y][x]).hex() for y in (1, 2) for x in range(1, 131)}


def test_histogram_preserves_alpha_and_is_scoped_to_the_box(pixels):
    result = list(pages(VisualInspection(), pixels, operation='histogram', ids=['f2'],
                        box=[1, 1, 3, 2], limit=1))
    assert [item for page in result for item in page['items']] == [
        {'rgba': '#ff0000ff', 'pixels': 4}, {'rgba': '#ff000000', 'pixels': 2}]


def test_components_keep_diagonal_neighbors_separate_and_report_global_extents(pixels):
    result = list(pages(VisualInspection(), pixels, operation='components', ids=['f1'],
                        box=[1, 0, 3, 3], limit=2))
    assert all(page['connectivity'] == 4 for page in result)
    assert [item for page in result for item in page['items']] == [
        {'rgba': '#000000ff', 'pixels': 1, 'xywh': [1, 0, 1, 1]},
        {'rgba': '#ff0000ff', 'pixels': 4, 'xywh': [1, 0, 3, 2]},
        {'rgba': '#000000ff', 'pixels': 1, 'xywh': [3, 1, 1, 1]},
        {'rgba': '#000000ff', 'pixels': 2, 'xywh': [1, 2, 2, 1]},
        {'rgba': '#ff0000ff', 'pixels': 1, 'xywh': [3, 2, 1, 1]}]


def test_comparison_reconstructs_exact_horizontal_changes_inside_box(pixels):
    result = list(pages(VisualInspection(), pixels, operation='compare', ids=['f1', 'f2'],
                        box=[1, 1, 3, 2], limit=1))
    assert all(p['changed_pixels'] == 5 and p['bounds_xywh'] == [1, 1, 3, 2] for p in result)
    assert [page['items'][0] for page in result] == [
        {'x': 1, 'y': 1, 'width': 2, 'before': '#ff0000ff', 'after': '#ff000000'},
        {'x': 3, 'y': 1, 'width': 1, 'before': '#000000ff', 'after': '#ff0000ff'},
        {'x': 1, 'y': 2, 'width': 2, 'before': '#000000ff', 'after': '#ff0000ff'}]
    same, = pages(VisualInspection(), pixels, operation='compare', ids=['f1', 'f1'])
    assert same['changed_pixels'] == 0 and same['items'] == [] and same['bounds_xywh'] is None


def test_recipes_are_commit_only_replayable_and_attempt_local(pixels):
    workspace = VisualInspection()
    original = deepcopy(pixels)
    query = dict(kind='inspect', operation='crop', ids=['f1'], box=[1, 1, 3, 2], save_as='region')
    workspace.validate(pixels, **query)
    first = workspace.lookup(pixels, **query)
    assert workspace.names() == []
    workspace.commit(pixels, **query)
    workspace.commit(pixels, **query)
    query['ids'].clear()
    query['box'].clear()
    listed, = pages(workspace, pixels, operation='list')
    assert listed['items'] == [dict(name='region', operation='crop', ids=['f1'], box=[1, 1, 3, 2])]
    listed['items'][0]['ids'].clear()
    replay = dict(operation='reuse', name='region')
    assert workspace.lookup(pixels, **replay) == dict(first, name='region')
    edited = dict(replay, ids=['f2'], save_as='second')
    workspace.commit(pixels, **edited)
    assert workspace.names() == ['region', 'second']
    assert workspace.lookup(pixels, operation='reuse', name='second')['ids'] == ['f2']
    with pytest.raises(ValueError, match='immutable'):
        workspace.commit(pixels, **replay, ids=['f2'], save_as='region')
    assert workspace.lookup(pixels, **replay) == dict(first, name='region')
    with pytest.raises(ValueError):
        VisualInspection().lookup(pixels, **replay)
    assert pixels == original


def test_full_scratchpad_never_discards_recipes_or_blocks_measurements(pixels):
    workspace = VisualInspection()
    query = dict(operation='histogram', ids=['f1'])
    for i in range(32):
        workspace.commit(pixels, **query, save_as=f'check_{i}')
    with pytest.raises(ValueError):
        workspace.validate(pixels, **query, save_as='extra')
    assert [i['name'] for p in pages(workspace, pixels, operation='list', limit=5)
            for i in p['items']] == [f'check_{i}' for i in range(32)]
    assert workspace.lookup(pixels, **query)['total'] == 2


@pytest.mark.parametrize('fields', [
    {'kind': 'frames'}, {'operation': 'exec'}, {'operation': 'list'}, {'operation': 'compare'},
    {'operation': 'reuse', 'name': 'unknown'}, {'name': 'unused'}, {'save_as': None},
    {'save_as': '../outside'}, {'save_as': 'x'*33}, {'ids': ['f0']}, {'ids': ['f3']}, {'ids': ['t1']},
    {'ids': ['f1', 'f2']}, {'ids': ('f1',)}, {'ids': [None]}, {'offset': True}, {'offset': -1},
    {'limit': 0}, {'limit': 101}, {'limit': 1.0}, {'box': [True, 0, 2, 2]}, {'box': [0, 0, 1.0, 1]},
    {'box': [0, 1, 1]}, {'box': [0, 0, 0, 1]}, {'box': [-1, 0, 1, 2]}, {'box': [3, 1, 2, 1]},
    {'box': [1, 0, 1, 4]}, {'box': None}, {'path': 'file.png'}, {'code': '1 + 1'}, {'query': 'text'},
])
def test_rejected_queries_are_inert(pixels, fields):
    workspace = VisualInspection()
    query = dict(operation='crop', ids=['f1'], save_as='sample')
    query.update(fields)
    for method in (workspace.validate, workspace.lookup, workspace.commit):
        with pytest.raises(ValueError):
            method(pixels, **query)
    assert workspace.names() == []


def test_malformed_private_or_incompatible_images_cannot_be_saved_or_replayed(pixels):
    workspace = VisualInspection()
    query = dict(operation='compare', ids=['f1', 'f2'], save_as='delta')
    for bad in (dict(pixels['f2'], private='hidden'), dict(pixels['f2'], width=3),
                dict(pixels['f2'], frame_png=b'invalid'), frame([[BLACK]])):
        with pytest.raises(ValueError):
            workspace.commit(dict(pixels, f2=bad), **query)
    assert workspace.names() == []
    workspace.commit(pixels, **query)
    with pytest.raises(ValueError):
        workspace.validate(pixels, operation='reuse', name='delta', ids=['f1'])
    with pytest.raises(ValueError):
        workspace.validate(pixels, operation='reuse', name='delta', box=[0, 0, 1, 1])
    with pytest.raises(ValueError):
        workspace.lookup({'f1': pixels['f1']}, operation='reuse', name='delta')


@pytest.mark.parametrize('expr,expected', [
    ('count(a != b)', 7),
    ("count((a!='#ff0000') & (b=='#FF0000ff'))", 5),
    ('count("#ff000000"==b)', 2),
    ("count(b=='#ff0000')", 8),
    ("count(a=='#ff0000' | a!='#ff0000' & b=='#ff000000')", 5),
    ("any((a==b) & (b=='#ff000000'))", False),
    ('all((a==b) | ~(a==b))', True),
    ('box(a!=b)', [0, 1, 4, 2]),
    ('box((a==b) & (a!=b))', None),
])
def test_measure_composes_exact_comparisons_into_a_single_literal(pixels, expr, expected):
    result, = pages(VisualInspection(), pixels, operation='measure', ids=['f1', 'f2'], expr=expr)
    assert result['total'] == 1 and result['items'] == [{'value': expected}]
    assert type(result['items'][0]['value']) is type(expected)


@pytest.mark.parametrize('dx,dy,expected', [
    (-1, -1, [2, 1, 1, 1]), (1, 1, [2, 2, 2, 1]), (1, -1, None), (0, 2, None), (-768, 0, None)])
def test_shift_clips_to_crop_without_wrapping_and_keeps_global_coordinates(pixels, dx, dy, expected):
    result, = pages(VisualInspection(), pixels, operation='measure', ids=['f1'], box=[1, 1, 3, 2],
                    expr=f"box(shift(a=='#ff0000', {dx}, {dy}))")
    assert result['items'] == [{'value': expected}]


def test_measure_is_only_computed_on_lookup_and_reusable_without_mutation(pixels, monkeypatch):
    from pandora import visual_expression
    workspace = VisualInspection()
    query = dict(operation='measure', ids=['f1'], expr="count(a=='#ff0000')", save_as='reds')
    with monkeypatch.context() as checks:
        checks.setattr(visual_expression, 'measure', lambda *_: pytest.fail('unexpected computation'))
        workspace.validate(pixels, **query)
        workspace.commit(pixels, **query)
        assert workspace.lookup(pixels, **query, offset=1)['items'] == []
    original = workspace.lookup(pixels, operation='reuse', name='reds')
    alternate = workspace.lookup(pixels, operation='reuse', name='reds', ids=['f2'])
    assert original['items'] == [{'value': 5}] and alternate['items'] == [{'value': 8}]
    assert workspace.lookup(pixels, operation='reuse', name='reds') == original
    with pytest.raises(ValueError):
        workspace.commit(pixels, operation='measure', expr='count(a==a)', ids=['f1'], save_as='reds')
    with pytest.raises(ValueError):
        workspace.lookup(pixels, operation='reuse', name='reds', expr='count(a==a)')


@pytest.mark.parametrize('expr', [
    None, [], '', 'count(a)', 'a==b', "count('#ff0000'=='#000000')", 'count(a==c)', 'count(a==b==a)',
    "count(a=='#123')", "count(a=='#0011223')", "count(a=='#ff00gg')", 'count(a==#112233)',
    'count(a==b) all(a==b)', 'count(a==b) # extra', 'count(a==b);', 'count(a==b)\\', 'count(a==b)\x00',
    'count(a==b and a==a)', 'all(count(a==b))', 'count(a.__class__==b)', 'count(a[0]==b)',
    'count(open("file"))', '__import__("os")', 'count(a==b for a in b)', 'box(a!=b).value',
    'any(shift(a==b,769,0))', 'any(shift(a==b,0,1.0))', 'box(shift(a==b,1))', 'any(shift(a==b,1,b))',
    'count(' + '~'*9 + 'a==b)', 'count(' + '|'.join(['a==b'] * 16) + ')', 'count(a==b)' + ' '*250,
])
def test_measure_rejects_invalid_or_unbounded_input_before_reading_pixels(expr, pixels, monkeypatch):
    monkeypatch.setattr('pandora.visual_changes._pixels', lambda *_: pytest.fail('unexpected pixel read'))
    workspace = VisualInspection()
    with pytest.raises(ValueError):
        workspace.commit(pixels, operation='measure', expr=expr, ids=['f1', 'f2'], save_as='bad')
    assert workspace.names() == []


@pytest.mark.parametrize('request_fields', [
    dict(operation='measure', ids=['f1']),
    dict(operation='measure', ids=['f1'], expr='count(a==b)'),
    dict(operation='measure', ids=['f1', 'f2'], expr='count(a==a)'),
    dict(operation='histogram', ids=['f1'], expr='count(a==a)'),
    dict(operation='list', expr='count(a==a)'),
])
def test_expression_requires_the_matching_operation_and_frame_ids(pixels, request_fields):
    with pytest.raises(ValueError):
        VisualInspection().validate(pixels, **request_fields)
