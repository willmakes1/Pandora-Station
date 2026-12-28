"""Bounded, reversible observer presentation using synthetic images only."""
import base64
from copy import deepcopy
import io

from PIL import Image
import pytest

from pandora import observer_comparison as comparison
from pandora.vision_messages import MAX_EDGE, validate_content
from test_joint_observer import image, messages, observe, pair
from test_observer_incremental import frame, started, update


def inline(pixels):
    output = io.BytesIO()
    pixels.save(output, format='PNG')
    return {'type': 'image_url', 'image_url': {
        'url': 'data:image/png;base64,' + base64.b64encode(output.getvalue()).decode()}}


def prepared(first, second, *, reader=2, role='before_previous_sequence'):
    roles = comparison.image_roles(messages(first, second, role=role)[-1]['content'])
    return comparison.prepare_pair([first, second], roles, max_images=reader)[:2]


@pytest.mark.parametrize('size', [(64, 64), (112, 60), (54, 100)])
def test_zoom_views_keep_complete_native_sources_and_cover_each_change(size):
    w, h = size
    first = Image.new('RGBA', size, (19, 87, 126, 255))
    second = first.copy()
    points = [(0, 0), (3, 0), (w - 1, h - 1)]
    for xy in points:
        second.putpixel(xy, (131, 17, 56, 197))
    parts, metadata = prepared(inline(first), inline(second))
    original = deepcopy((parts, metadata))
    views, note = comparison.inspection_views(parts, metadata)
    assert (parts, metadata) == original and 'original coordinates' in note
    assert validate_content(views)[2] == 2
    canvas, tiles, _ = comparison._inspection_layout(w, h, metadata['pixel_difference']['regions_xywh'])
    assert max(canvas) <= MAX_EDGE and canvas[0] * canvas[1] <= 2 * w * h
    assert len(tiles) == 2
    for point in points:
        assert any(x <= point[0] < r and y <= point[1] < b for (x, y, r, b), _, _ in tiles)
    for view, source in zip(views, (first, second)):
        raw = base64.b64decode(view['image_url']['url'].split(',')[1])
        with Image.open(io.BytesIO(raw)) as shown:
            assert shown.size == canvas
            assert shown.crop((0, 0, w, h)).tobytes() == source.tobytes()
            for box, (tw, th), (x, y) in tiles:
                assert x >= w or y >= h
                crop = source.crop(box)
                scale = tw // crop.width
                assert scale >= 2 and (tw, th) == (scale * crop.width, scale * crop.height)
                zoom = shown.crop((x, y, x + tw, y + th))
                assert zoom.tobytes() == crop.resize(zoom.size, Image.Resampling.NEAREST).tobytes()


def test_close_edits_merge_and_only_the_incremental_call_has_inspection_views():
    parts, metadata = prepared(frame(1), frame(2))
    views, note = comparison.inspection_views(parts, metadata)
    assert note and len(comparison._inspection_layout(64, 64, metadata['pixel_difference']['regions_xywh'])[1]) == 1
    perception = started(dict(update(), refresh=True), pair())
    result, metrics = observe(perception, messages(*parts))
    assert metrics['agent_vision_observer_calls'] == 2
    assert note not in str(result) and 'PRIVATE' not in str(perception.observer.calls)
    for call, expected in zip(perception.observer.calls[1:], (views, parts)):
        blocks = call[1][1]['content']
        assert [block for block in blocks if block['type'] == 'image_url'] == expected
        assert (note in blocks[0]['text']) == (expected is views)
        assert validate_content(blocks)[2] == 2


def test_unsafe_or_oversize_pairs_keep_original_transport(monkeypatch):
    large = Image.new('RGB', (MAX_EDGE, MAX_EDGE))
    changed = large.copy()
    changed.putpixel((20, 20), (200, 40, 11))
    for parts, meta in (prepared(frame(1), frame(2), reader=1),
                        prepared(frame(1), frame(2), role='unknown'),
                        prepared(image(), image('white')), prepared(frame(2), frame(2)),
                        prepared(inline(large), inline(changed))):
        assert comparison.inspection_views(parts, meta) == (parts, '')
    parts, meta = prepared(frame(1), frame(2))
    with pytest.raises(ValueError, match='Inspection source'):
        comparison.inspection_views(parts[::-1], meta)
    monkeypatch.setattr(comparison, 'MAX_ENCODED_BYTES', 1)
    assert comparison.inspection_views(parts, meta) == (parts, '')
