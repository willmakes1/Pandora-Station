"""Small, literal comparisons of visible pixels, independent of the task.

Coordinates are zero-based from the upper left. Boxes use x, y, width, height.
Sizes and repeated shapes never establish significance, identity or progress.
"""
from __future__ import annotations

from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass, field
import io

import numpy as np
from PIL import Image

from .vision_messages import MAX_EDGE, MAX_ENCODED_BYTES


def _pixels(frame, *, native_preview=False):
    if not isinstance(frame, dict) or set(frame) != {'frame_png', 'width', 'height'}:
        raise ValueError('Expected only public PNG bytes and dimensions.')
    data = frame['frame_png']
    size = frame['width'], frame['height']
    budget = 5*1024*1024 if native_preview else MAX_ENCODED_BYTES
    if (not isinstance(data, bytes) or not 0 < len(data) <= budget
            or any(type(n) is not int or n < 1 for n in size)
            or (size != (1280, 800) if native_preview else max(size) > MAX_EDGE)):
        raise ValueError('Expected bounded image bytes and positive integer dimensions.')
    try:
        with Image.open(io.BytesIO(data), formats=('PNG',)) as image:
            if image.size != size or image.is_animated:
                raise ValueError('Expected a single PNG matching the reported dimensions.')
            # Compare all four channels, including RGB under unchanged alpha.
            return np.frombuffer(image.convert('RGBA').tobytes(), dtype='<u4').reshape(size[::-1])
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError('Invalid or oversized PNG.') from exc


def _box(mask, x=0, y=0):
    cols = np.flatnonzero(mask.any(axis=0))
    rows = np.flatnonzero(mask.any(axis=1))
    return (x + int(cols[0]), y + int(rows[0]), int(cols[-1]-cols[0])+1, int(rows[-1]-rows[0])+1)


def _regions(mask, bounds):
    """Split at the widest empty strips. Every changed pixel stays covered."""
    boxes = [bounds]
    while len(boxes) < 4:
        best = 1
        split = None
        for i, (x, y, w, h) in enumerate(boxes):
            section = mask[y:y+h, x:x+w]
            for axis in (0, 1):
                occupied = np.flatnonzero(section.any(axis=axis))
                if occupied.size <= 1:
                    continue
                gaps = np.diff(occupied)
                idx = int(gaps.argmax())
                if gaps[idx] > best:
                    best = int(gaps[idx])
                    split = i, axis, int(occupied[idx+1])
        if not split:
            break
        i, axis, pos = split
        x, y, w, h = boxes.pop(i)
        section = mask[y:y+h, x:x+w]
        if axis == 0:
            boxes.extend((_box(section[:, :pos], x, y), _box(section[:, pos:], x+pos, y)))
        else:
            boxes.extend((_box(section[:pos], x, y), _box(section[pos:], x, y+pos)))
    return [list(box) for box in sorted(boxes, key=lambda b: (b[1], b[0]))]


def _rgb(color):
    return '#' + int(color).to_bytes(4, 'little')[:3].hex()


def exact_rgb_edits(before, after, mask):
    """Encode a sparse RGBA difference as [x, y, w, h, old RGB, new RGB].

    The mask is before != after for two packed little-endian RGBA arrays.
    Merge identical horizontal runs on adjacent rows. Omit the whole list
    if any change would require alpha or if the complete list won't fit.
    """
    count = int(np.count_nonzero(mask))
    if not 0 < count <= min(4096, before.size // 4):
        return []
    ys, xs = np.divmod(np.flatnonzero(mask), before.shape[1])
    old, new = before[ys, xs], after[ys, xs]
    if np.any((old >> 24) != 255) or np.any((new >> 24) != 255):
        return []

    breaks = ((ys[1:] != ys[:-1]) | (xs[1:] != xs[:-1] + 1)
              | (old[1:] != old[:-1]) | (new[1:] != new[:-1]))
    edges = [0, *(np.flatnonzero(breaks) + 1).tolist(), count]
    edits, latest = [], {}
    for i, end in zip(edges, edges[1:]):
        x, y, width = int(xs[i]), int(ys[i]), end - i
        key = (x, width, old[i], new[i])
        rect = latest.get(key)
        if rect is not None and rect[1] + rect[3] == y:
            rect[3] += 1
        else:
            if len(edits) == 8:
                return []
            rect = [x, y, width, 1, _rgb(old[i]), _rgb(new[i])]
            latest[key] = rect
            edits.append(rect)
    return edits


def _mask_shifts(before, after, changed):
    """A shift requires an exact translation of *every* occurrence of a color.

    Only inspect sparse edits with a small palette. Ambiguous partial matches
    and occlusions cannot turn into guesses about movement or object identity.
    """
    colors = np.unique(before[changed])
    if len(colors) > 16:
        return []
    shifts = []
    for color in colors:
        if int(color) >> 24 != 255:
            continue
        source, target = before == color, after == color
        n = int(source.sum())
        if not 4 <= n <= before.size // 4 or n != int(target.sum()):
            continue
        y, x = np.nonzero(source)
        v, u = np.nonzero(target)
        dx, dy = int(u[0] - x[0]), int(v[0] - y[0])
        if (dx or dy) and np.array_equal(x + dx, u) and np.array_equal(y + dy, v):
            shifts.append({'rgb': _rgb(color), 'pixels': n, 'dx': dx, 'dy': dy})
    return sorted(shifts, key=lambda row: -row['pixels'])[:2]


def compare_frames(before, after, *, detail=True, native_preview=False):
    """Compare two public PNGs at original size. Native runtime previews are 1280×800 only."""
    a, b = (_pixels(frame, native_preview=native_preview) for frame in (before, after))
    return _compare_pixels(a, b, detail=detail)[0]


def _compare_pixels(a, b, *, detail):
    """Expose the existing change mask to the per-session tracker without decoding again."""
    if a.shape != b.shape:
        return {'comparable': False, 'before_wh': list(a.shape[::-1]), 'after_wh': list(b.shape[::-1])}, None
    mask = a != b
    count = int(mask.sum())
    result = {'changed_pixels': count, 'small_local_change': False, 'regions_xywh': []}
    if not count:
        return result, mask
    bounds = _box(mask)
    _, _, w, h = bounds
    # A display label only. No small change is discarded or used as evidence
    # of equality, task progress, or whether a future action should execute.
    result['small_local_change'] = (w <= max(1, a.shape[1]//4) and h <= max(1, a.shape[0]//4)
                                    and w*h <= max(4, a.size//64))
    result['regions_xywh'] = _regions(mask, bounds) if detail else [list(bounds)]
    if detail:
        edits = exact_rgb_edits(a, b, mask)
        if edits:
            result['image_wh'] = list(a.shape[::-1])
            result['xywh_before_after_rgb'] = edits
    if detail and 1 < count <= min(65536, a.size//2):
        shifts = _mask_shifts(a, b, mask)
        if shifts:
            result['color_mask_shifts'] = shifts
    return result, mask


@dataclass(frozen=True)
class _LocalTail:
    """Consecutive sparse edits inside one small envelope, across decisions."""
    from_frame: str
    steps: int
    bounds: tuple[int, int, int, int]
    low: int
    high: int

    def extend(self, box, count, area_limit):
        x, y, w, h = self.bounds
        u, v, a, b = box
        left, top = min(x, u), min(y, v)
        width, height = max(x + w, u + a) - left, max(y + h, v + b) - top
        if width * height > area_limit:
            return None
        return _LocalTail(self.from_frame, self.steps + 1, (left, top, width, height),
                          min(self.low, count), max(self.high, count))


@dataclass
class SpatialChanges:
    """Ephemeral, bounded activity in one uninterrupted visual scope."""
    decision_id: str = ''
    before_id: str = ''
    after_id: str = ''
    batch: dict = field(default_factory=dict)
    window: deque = field(default_factory=lambda: deque(maxlen=16))
    _tail: _LocalTail | None = None
    _edits: deque = field(default_factory=lambda: deque(maxlen=16), repr=False)
    _near: dict | None = None
    _single: dict | None = field(default=None, repr=False, compare=False)

    def _near_return(self, before_id, a, b, mask, count):
        """Find a close earlier view separated by a substantially different view.

        Walk sparse RGBA edits backwards. Replacing the newer values by the older
        ones changes distance to the current image only at the edited indices.
        This gives exact pixel counts even for overlapping edits, with at most
        16 × 4096 × 12 bytes of history. A resize or dense redraw breaks the chain.
        """
        if mask is None or count > 4096:
            self._edits.clear()
            return
        if not count:
            self._edits.append((before_id, b''))
            return
        indices = np.flatnonzero(mask).astype('<u4')
        current = b.ravel()
        changes = np.asarray((indices, a.ravel()[indices], current[indices]), dtype='<u4')
        self._edits.append((before_id, changes.tobytes()))
        prior = reversed(self._edits)
        next(prior)  # Immediate comparison already has its own report.
        distance = peak = count
        limit = max(1, b.size // 200)
        best = None
        for steps, (frame, edits) in enumerate(prior, 2):
            if not edits:
                continue
            idx, old, new = np.frombuffer(edits, dtype='<u4').reshape(3, -1)
            values = current[idx]
            distance += np.count_nonzero(old != values) - np.count_nonzero(new != values)
            if not distance:
                return  # Exact recurrence already has a separate evidence path.
            # At most 0.5% residual change and a 3x larger intervening difference.
            # Suppress ordinary small successive edits and prefer the nearest tie.
            if distance <= limit and distance * 3 <= peak:
                best = dict(prior_id=frame, steps_ago=steps, different_pixels=int(distance), total_pixels=b.size)
                limit = distance - 1
            peak = max(peak, distance)
        if best:
            # Restore only the selected pair's residual mask, using the already
            # computed latest mask and the older sparse edits. No PNG reload.
            residual = mask.flatten()
            for steps, (_, edits) in enumerate(reversed(self._edits), 1):
                if steps > best['steps_ago']:
                    break
                if steps > 1 and edits:
                    idx, old, _ = np.frombuffer(edits, dtype='<u4').reshape(3, -1)
                    residual[idx] = old != current[idx]
            best['bounds_xywh'] = list(_box(residual.reshape(b.shape)))
        return best

    def observe(self, decision_id, before_id, after_id, frames):
        if self.after_id != before_id:
            self._tail = None
            self.window.clear()
            self._edits.clear()
        if decision_id != self.decision_id:
            self.decision_id, self.before_id = decision_id, before_id
            self.batch = dict(steps=0, small_local_steps=0, unchanged_steps=0, small_local_tail=0)
        self.after_id = after_id
        self.batch['steps'] += 1
        single = self.batch['steps'] == 1
        if before_id == after_id:
            self._near = None
            self._edits.append((before_id, b''))
            delta = {'changed_pixels': 0, 'small_local_change': False, 'regions_xywh': []}
        else:
            a, b = _pixels(frames[before_id]), _pixels(frames[after_id])
            delta, mask = _compare_pixels(a, b, detail=single)
            self._near = self._near_return(before_id, a, b, mask, delta.get('changed_pixels', 0))
        # The common one-step decision already has the full endpoint comparison.
        # A later step invalidates that shortcut for the whole-batch report.
        self._single = deepcopy(delta) if single else None
        if delta.get('comparable') is False:
            self.window.clear()
            self.batch['resizes'] = self.batch.get('resizes', 0) + 1
        self.batch['unchanged_steps'] += int(delta.get('changed_pixels') == 0)
        if delta.get('small_local_change'):
            self.batch['small_local_steps'] += 1
            self.batch['small_local_tail'] += 1
            regions = delta['regions_xywh']
            box = tuple(regions[0]) if len(regions) == 1 else _box(mask)
            count = delta['changed_pixels']
            self.window.append((*box, count))
            # Keep the actual extent of a moving edit even when the sequence
            # outlasts the short shape window. No extra image reads or masks.
            frame = frames[after_id]
            area_limit = frame['width'] * frame['height'] // 16
            if self._tail:
                self._tail = self._tail.extend(box, count, area_limit)
            if not self._tail and box[2] * box[3] <= area_limit:
                self._tail = _LocalTail(before_id, 1, box, count, count)
        else:
            self._tail = None
            self.batch['small_local_tail'] = 0
            self.window.append(None)
        return delta

    def feedback(self, frames):
        if not self.decision_id:
            return None
        result = (deepcopy(self._single) if self._single is not None
                  else compare_frames(frames[self.before_id], frames[self.after_id]))
        result.update(before_id=self.before_id, after_id=self.after_id, within_batch=dict(self.batch))
        if self._near:
            result['near_return'] = deepcopy(self._near)
        tail = self._tail
        if tail and tail.steps >= 3:
            result['localized_tail'] = dict(steps=tail.steps, from_frame=tail.from_frame,
                only_changes_xywh=list(tail.bounds), pixels_per_step_range=[tail.low, tail.high])
        # Match extent and count only. Report the full area visited, since a
        # recurring change can appear at different coordinates on every step.
        recent = list(self.window)
        current = {r[2:] for r in recent[-self.batch['steps']:] if r}
        counts = Counter(r[2:] for r in recent if r and r[2:] in current)
        if counts:
            (w, h, pixels), n = counts.most_common(1)[0]
            if n > 1:
                positions = [r[:2] for r in recent if r and r[2:] == (w, h, pixels)]
                xs, ys = zip(*positions)
                result['recurring_local'] = dict(window_steps=len(recent), matching_steps=n,
                    box_wh=[w, h], changed_pixels=pixels, area_xywh=[
                        min(xs), min(ys), max(xs)-min(xs)+w, max(ys)-min(ys)+h])
        return result
