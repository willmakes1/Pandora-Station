"""Pixel-only observation guidance; synthetic images, no games or inference."""
import base64
from copy import deepcopy
import io

from PIL import Image
import pytest

from pandora.observer_comparison import PairReferenceError, prepare_pair, validate_pair_references


def inline(image):
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    return {'type': 'image_url', 'image_url': {
        'url': 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode()}}


def metadata(first, second, max_images=2):
    parts = [inline(first), inline(second)]
    before = deepcopy(parts)
    packed, result, key = prepare_pair(parts, [{'role': 'unspecified_image'}] * 2,
                                      max_images=max_images)
    assert parts == before
    return result


@pytest.mark.parametrize('max_images', [1, 2])
def test_difference_regions_cover_sparse_changes_in_original_image_coordinates(max_images):
    first = Image.new('RGBA', (80, 60), (30, 30, 30, 255))
    second = first.copy()
    changes = [(2, 4), (18, 15), (36, 28), (54, 40), (77, 55)]
    for xy in changes:
        second.putpixel(xy, (80, 90, 100, 255))
    result = metadata(first, second, max_images)
    delta = result['pixel_difference']
    assert delta['basis'] == 'decoded_rgba_pixels'
    assert set(delta) == {'basis', 'regions_xywh'}
    assert 1 <= len(delta['regions_xywh']) <= 4
    for px, py in changes:
        assert any(x <= px < x + w and y <= py < y + h
                   for x, y, w, h in delta['regions_xywh'])
    assert all(0 <= x < x + w <= 80 and 0 <= y < y + h <= 60
               for x, y, w, h in delta['regions_xywh'])
    assert result['same_pixels'] is False


@pytest.mark.parametrize('channel', range(4))
def test_difference_includes_all_rgba_channels_without_claiming_visible_motion(channel):
    first = Image.new('RGBA', (12, 12), (0, 0, 0, 0))
    second = first.copy()
    pixel = [0, 0, 0, 0]
    pixel[channel] = 255
    second.putpixel((7, 3), tuple(pixel))
    delta = metadata(first, second)['pixel_difference']
    assert delta == {'basis': 'decoded_rgba_pixels', 'regions_xywh': [[7, 3, 1, 1]]}


def test_equal_pixels_and_different_sizes_do_not_invent_comparable_change_regions():
    first = Image.new('RGBA', (16, 16), 'blue')
    same = metadata(first, first.copy())
    assert same['same_pixels'] is True and 'pixel_difference' not in same
    resized = metadata(first, Image.new('RGBA', (17, 16), 'blue'))
    assert resized['same_pixels'] is False and 'pixel_difference' not in resized


def repeated_shapes():
    def scene():
        return {'description': 'Two circles.', 'elements': [
            {'label': 'circle_left', 'appearance': 'blue circle', 'position': 'left'},
            {'label': 'circle_right', 'appearance': 'blue circle', 'position': 'right'}],
            'visible_text': [], 'uncertainties': []}
    return {'image_1': scene(), 'image_2': scene(),
            'comparison': {'correspondences': [
                {'image_1_label': 'circle_left', 'image_2_label': 'circle_left',
                 'change': 'unchanged', 'visible_evidence': 'The left circle remains blue.'}],
                'uncertainties': []}}


def test_identical_appearance_does_not_require_distinct_labels_across_images():
    evidence = repeated_shapes()
    before = deepcopy(evidence)
    validate_pair_references(evidence)
    assert evidence == before


@pytest.mark.parametrize('side', ['image_1', 'image_2'])
def test_duplicate_within_image_rejects_without_merging_or_renaming(side):
    evidence = repeated_shapes()
    evidence[side]['elements'][1]['label'] = 'circle_left'
    before = deepcopy(evidence)
    with pytest.raises(PairReferenceError) as error:
        validate_pair_references(evidence)
    assert error.value.diagnostic['reason'] == 'duplicate_label'
    assert error.value.diagnostic['path'] == [side, 'elements', 1, 'label']
    assert evidence == before


def test_similar_descriptive_name_cannot_replace_exact_reference():
    evidence = repeated_shapes()
    evidence['comparison']['correspondences'][0]['image_2_label'] = 'blue circle'
    before = deepcopy(evidence)
    with pytest.raises(PairReferenceError) as error:
        validate_pair_references(evidence)
    assert error.value.diagnostic['reason'] == 'unknown_image_label'
    assert evidence == before
