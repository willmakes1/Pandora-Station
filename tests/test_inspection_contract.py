"""Check the provider-facing operation guide against synthetic read-only queries."""
import pytest

from pandora.decision_contract import _visual_contract
from pandora.visual_inspection import VisualInspection
from pandora.visual_measurements import validate_measure
from pandora.visual_workflow import _built_in_prompt
from tests.test_visual_inspection import BLACK, RED, frame


@pytest.mark.parametrize('inline', [False, True])
def test_guide_matches_operation_and_measure_checks(inline):
    prompt = _visual_contract((), (), False)[1] if inline else _built_in_prompt(False, False, True)
    assert prompt.count('compare ids:[fN,fM] no expr') == 1
    assert 'measure needs expr' in prompt and 'count(a!=b)' in prompt
    assert "count(a=='#123456')" in prompt and 'Inspect only: box?' in prompt
    validate_measure({'expr': "count(a=='#123456')", 'expected': 0})
    assert 'Compare two frames with expr' not in prompt
    assert 'count=int>=0, any=bool, all=bool, box=xywh|null' in prompt
    assert 'operation:"replay" ids:[1..8 distinct tN],expr,expected' in prompt

    reader = VisualInspection()
    pixels = {'f1': frame([[BLACK]]), 'f2': frame([[RED]])}
    frames = ['f1', 'f2']
    reader.validate(pixels, operation='crop', ids=frames[:1])
    reader.validate(pixels, operation='compare', ids=frames)
    reader.validate(pixels, operation='measure', expr='count(a!=b)', ids=frames)
    with pytest.raises(ValueError, match='known public frame'):
        reader.validate(pixels, operation='crop')
    with pytest.raises(ValueError, match='expr'):
        reader.validate(pixels, operation='compare', expr='count(a!=b)', ids=frames)
    with pytest.raises(ValueError, match='expr'):
        reader.validate(pixels, operation='measure', ids=frames)
    with pytest.raises(ValueError, match='known public frame'):
        reader.validate(pixels, operation='measure', expr='count(a!=b)', ids=frames[:1])
    validate_measure({'expr': 'count(a!=b)', 'expected': 1})
    with pytest.raises(ValueError, match='count needs'):
        validate_measure({'expr': 'count(a!=b)', 'expected': True})
