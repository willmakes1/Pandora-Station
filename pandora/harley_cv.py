"""Offline OpenCV helpers for scripts in the workspace. No network, UI or model loading.

Use uint8 gray, BGR or straight-alpha BGRA arrays and uint8 masks (0..255).
Coordinates are (x, y), sizes (width, height), boxes [x, y, width, height].
Inputs are never edited in place. Measurements and atlas metadata are JSON-ready.
"""
from math import ceil, hypot, isfinite, pi, sqrt
from pathlib import Path

import cv2
import numpy as np

# The isolated script runtime disallows spawning worker threads.
cv2.setNumThreads(1)


def _image(image):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or not image.size
            or not (image.ndim == 2 or image.ndim == 3 and image.shape[2] in (3, 4))):
        raise ValueError('Use a nonempty uint8 gray, BGR or BGRA image.')
    return np.ascontiguousarray(image)


def _mask(mask):
    if _image(mask).ndim != 2:
        raise ValueError('A mask must be a single channel.')
    return mask


def _int(number, label, low=None, high=None):
    if (isinstance(number, bool) or not isinstance(number, (int, np.integer))
            or low is not None and number < low or high is not None and number > high):
        raise ValueError(f'Invalid {label} integer.')
    return int(number)


def _number(value, label, low=0, high=None):
    if (isinstance(value, bool) or not isinstance(value, (float, int, np.floating, np.integer))
            or not isfinite(value) or value < low or high is not None and value > high):
        raise ValueError(f'Invalid {label}.')
    return float(value)


def _box(box):
    x, y, w, h = box
    return [_int(x, 'x', 0), _int(y, 'y', 0), _int(w, 'width', 1), _int(h, 'height', 1)]


def _bgra(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA) if image.shape[2] == 3 else image


def _premultiply(image):
    pixels = _bgra(image).astype(np.float32)
    pixels[:, :, :3] *= pixels[:, :, 3:] / 255
    return pixels


def _straight(pixels):
    alpha = pixels[:, :, 3:]
    np.divide(pixels[:, :, :3], alpha / 255, out=pixels[:, :, :3], where=alpha > 0)
    return np.rint(pixels).clip(0, 255).astype(np.uint8)


def read(path):
    """Decode one local raster without dropping alpha. Reject unsupported bit depth."""
    path = Path(path)
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f'Expected a nonempty local image file at {path}.')
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    return _image(image)


def write(path, image):
    """Write PNG, JPEG or WebP to the given local file. Prefer PNG for alpha."""
    path, image = Path(path), _image(image)
    ext = path.suffix.lower()
    if ext not in ('.png', '.jpg', '.jpeg', '.webp'):
        raise ValueError('Choose PNG, JPEG or WebP.')
    if ext in ('.jpg', '.jpeg') and image.ndim == 3 and image.shape[2] == 4:
        raise ValueError('Choose PNG for alpha or composite explicitly before JPEG encoding.')
    if path.is_symlink() or path.exists() and not path.is_file():
        raise ValueError('Expected a regular output file.')
    ok, data = cv2.imencode(ext, image)
    if not ok:
        raise ValueError('Image encoding failed.')
    path.write_bytes(data.tobytes())
    return str(path)


def gray(image):
    """Convert to grayscale, ignoring alpha. Composite first for visible luminance."""
    image = _image(image)
    return image.copy() if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def color_mask(image, lower, upper):
    """Inclusive HSV range, H 0..179, S/V 0..255. H can wrap. Ignore invisible pixels."""
    image = _image(image)
    def triplet(h, s, v):
        return _int(h, 'hue', 0, 179), _int(s, 'saturation', 0, 255), _int(v, 'value', 0, 255)
    lo, hi = triplet(*lower), triplet(*upper)
    if image.ndim == 2 or lo[1] > hi[1] or lo[2] > hi[2]:
        raise ValueError('Use a color image and ordered saturation and value ranges.')
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    if lo[0] <= hi[0]:
        result = cv2.inRange(hsv, lo, hi)
    else:
        result = cv2.inRange(hsv, lo, (179, *hi[1:])) | cv2.inRange(hsv, (0, *lo[1:]), hi)
    if image.shape[2] == 4:
        result[image[:, :, 3] == 0] = 0
    return result


def alpha_mask(image, threshold=127):
    """Make a binary mask of pixels whose alpha exceeds the threshold."""
    image = _image(image)
    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError('Expected BGRA. Supply a mask for an opaque source.')
    return cv2.threshold(image[:, :, 3], _int(threshold, 'threshold', 0, 255), 255, cv2.THRESH_BINARY)[1]


def clean_mask(mask, radius=1, min_area=0):
    """Binarize, optionally open and close, then discard small connected regions."""
    result = cv2.threshold(_mask(mask), 0, 255, cv2.THRESH_BINARY)[1]
    radius = _int(radius, 'radius', 0, min(result.shape))
    if radius:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        result = cv2.morphologyEx(result, cv2.MORPH_OPEN, kernel)
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
    if _int(min_area, 'min_area', 0) > 1:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(result, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= min_area
        keep[0] = False
        result = keep[labels].astype(np.uint8) * 255
    return result


def cutout(image, mask, feather=0):
    """Apply an opacity mask to existing alpha, optionally blurring the mask in pixels."""
    image, mask = _image(image), _mask(mask)
    if image.shape[:2] != mask.shape or not isfinite(feather) or not 0 <= feather <= min(mask.shape):
        raise ValueError('Match image dimensions and use a nonnegative feather within the image.')
    if feather:
        mask = cv2.GaussianBlur(mask, (0, 0), feather)
    result = _bgra(image).copy()
    result[:, :, 3] = cv2.multiply(result[:, :, 3], mask, scale=1 / 255)
    return result


def composite(background, foreground, x=0, y=0):
    """Source-over blending, clipped to the background. Returns BGRA."""
    result, fg = _bgra(_image(background)).copy(), _image(foreground)
    x, y = _int(x, 'x'), _int(y, 'y')
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(result.shape[1], x + fg.shape[1]), min(result.shape[0], y + fg.shape[0])
    if x1 > x0 and y1 > y0:
        front = _premultiply(fg[y0-y:y1-y, x0-x:x1-x])
        back = _premultiply(result[y0:y1, x0:x1])
        result[y0:y1, x0:x1] = _straight(front + back * (1 - front[:, :, 3:] / 255))
    return result


def bounds(mask):
    """Smallest box containing all nonzero pixels, or None for an empty mask."""
    box = cv2.boundingRect(_mask(mask))
    return list(box) if box[2] else None


def crop(image, box):
    """Copy a fully contained nonempty region without implicit clipping or wrapping."""
    image = _image(image)
    x, y, w, h = _box(box)
    if x+w > image.shape[1] or y+h > image.shape[0]:
        raise ValueError('Crop box must fit inside the source.')
    return image[y:y+h, x:x+w].copy()


def map_point(point, source, target):
    """Map a pixel center between two boxes. Use the content box to exclude padding."""
    sx, sy, sw, sh = _box(source)
    tx, ty, tw, th = _box(target)
    x, y = point
    x = _number(x, 'source x', sx, sx + sw - 1)
    y = _number(y, 'source y', sy, sy + sh - 1)
    return [tx + int((x - sx + .5) * tw / sw), ty + int((y - sy + .5) * th / sh)]


def atlas(frames, columns=None, padding=1, pivot=None):
    """Pack equal canvases into a transparent grid. Keep frame-local pivot and alpha bounds."""
    frames = list(frames)
    if not frames:
        raise ValueError('At least one frame is required.')
    h, w = _image(frames[0]).shape[:2]
    cols = ceil(sqrt(len(frames))) if columns is None else _int(columns, 'columns', 1, len(frames))
    pad = _int(padding, 'padding', 0, max(w, h))
    px, py = (w / 2, h / 2) if pivot is None else pivot
    if not isfinite(px) or not isfinite(py):
        raise ValueError('Use finite pivot coordinates.')
    if any(_image(frame).shape[:2] != (h, w) for frame in frames):
        raise ValueError('Keep a common canvas size to avoid animation jitter.')
    width, height = cols * (w + 2*pad), ceil(len(frames) / cols) * (h + 2*pad)
    sheet = np.zeros((height, width, 4), dtype=np.uint8)
    entries = []
    for index, frame in enumerate(frames):
        row, col = divmod(index, cols)
        x, y = col * (w + 2*pad) + pad, row * (h + 2*pad) + pad
        pixels = _bgra(frame)
        sheet[y:y+h, x:x+w] = pixels
        entries.append(dict(rect=[x, y, w, h], pivot=[float(px), float(py)], bounds=bounds(pixels[:, :, 3])))
    return sheet, dict(size=[width, height], columns=cols, padding=pad, frames=entries)


def edges(image, low=50, high=150):
    """Canny edge pixels at the supplied gradient thresholds."""
    if not isfinite(low) or not isfinite(high) or not 0 <= low < high:
        raise ValueError('Use increasing nonnegative thresholds.')
    return cv2.Canny(gray(image), low, high)


def components(mask, min_area=1):
    """8-connected foreground regions, largest pixel area first."""
    threshold = _int(min_area, 'min_area', 1)
    _, _, stats, centers = cv2.connectedComponentsWithStats(_mask(mask), connectivity=8)
    rows = [dict(box=stat[:4].tolist(), area=int(stat[4]), center=center.tolist())
            for stat, center in zip(stats[1:], centers[1:]) if stat[4] >= threshold]
    return sorted(rows, key=lambda item: (-item['area'], item['box'][1], item['box'][0]))


class Tracker:
    """Short-lived local IDs from mutual nearest predictions within max_step pixels.

    Use detections with a box and optional center and label. Keep the same camera
    and scale. Reset by creating a fresh Tracker when the view or run changes.
    Missing detections are retained briefly for association but never returned.
    """
    def __init__(self, max_step=30, ambiguity=1.0, max_missed=1):
        self.radius = _number(max_step, 'max_step', 1)
        self.margin = _number(ambiguity, 'ambiguity')
        self.max_missed = _int(max_missed, 'max_missed', 0)
        self._tracks = {}
        self._next = 1

    def update(self, detections, dt=1.0, ahead=1.0):
        """Return observed rows in input order. dt and forecast horizon ahead share units.

        Velocity is pixels per unit. New IDs lack velocity and prediction.
        Ambiguous associations have no ID. No frames are stored.
        """
        dt, ahead = _number(dt, 'dt'), _number(ahead, 'ahead')
        if not dt:
            raise ValueError('Use positive time between frames.')
        active, grid = {}, {}
        for ident, (label, x, y, vx, vy, lag, misses) in self._tracks.items():
            elapsed = lag + dt
            px, py = x + vx * elapsed, y + vy * elapsed
            grid.setdefault((label, px // self.radius, py // self.radius), []).append((ident, px, py))
            if misses < self.max_missed:
                active[ident] = (label, x, y, vx, vy, elapsed, misses + 1)

        def consider(table, key, candidate, distance):
            # Retain only the closest candidate and its separation from alternatives.
            best, _, second = table.get(key, (float('inf'), None, float('inf')))
            if distance < best:
                table[key] = (distance, candidate, best)
            elif distance < second:
                table[key] = (best, table[key][1], distance)

        def unique(match):
            best, result, second = match
            return result if second - best > self.margin else None

        nearest, reverse, rows = {}, {}, []
        for i, item in enumerate(detections):
            left, top, w, h = box = _box(item['box'])
            label = item.get('label', '')
            if not isinstance(label, str):
                raise ValueError('Use text labels for detections.')
            x, y = item.get('center', (left + (w-1)/2, top + (h-1)/2))
            x = _number(x, 'center x', left, left + w - 1)
            y = _number(y, 'center y', top, top + h - 1)
            rows.append(dict(label=label, box=box, center=[x, y], id=None,
                             velocity=None, predicted=None, ambiguous=False))
            col, line = x // self.radius, y // self.radius
            for ix in (col-1, col, col+1):
                for iy in (line-1, line, line+1):
                    for ident, px, py in grid.get((label, ix, iy), ()):
                        distance = hypot(x - px, y - py)
                        if distance <= self.radius:
                            consider(nearest, i, ident, distance)
                            consider(reverse, ident, i, distance)

        for i, row in enumerate(rows):
            x, y = row['center']
            if i in nearest:
                ident = unique(nearest[i])
                if ident is None or unique(reverse[ident]) != i:
                    row['ambiguous'] = True
                    continue
                _, ox, oy, _, _, lag, _ = self._tracks[ident]
                vx, vy = (x - ox) / (lag + dt), (y - oy) / (lag + dt)
                row.update(velocity=[vx, vy], predicted=[x + vx*ahead, y + vy*ahead])
            else:
                ident, vx, vy = self._next, 0.0, 0.0
                self._next += 1
            row['id'] = ident
            active[ident] = (row['label'], x, y, vx, vy, 0.0, 0)
        self._tracks = active
        return rows


def overlay(image, detections):
    """Draw boxes, optional IDs and velocity forecasts on a separate BGR debug view."""
    frame = _image(image)
    view = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame[:, :, :3].copy()
    for row in detections:
        if row.get('box') is None:
            continue
        x, y, w, h = _box(row['box'])
        uncertain = row.get('ambiguous')
        color = (30, 165, 255) if uncertain else (140, 230, 70)
        cv2.rectangle(view, (x, y), (x+w-1, y+h-1), color)
        text = '?' if uncertain else str(row['id']) if row.get('id') is not None else ''
        if text:
            cv2.putText(view, text, (x, max(12, y-2)), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
        if row.get('predicted') is not None:
            cv2.arrowedLine(view, tuple(map(round, row['center'])), tuple(map(round, row['predicted'])), color)
    return view


def shapes(mask, min_area=1):
    """External contour geometry. Polygon area differs from filled pixel count."""
    threshold = _int(min_area, 'min_area', 0)
    contours, _ = cv2.findContours(_mask(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area >= threshold:
            perimeter = cv2.arcLength(contour, True)
            result.append(dict(box=list(cv2.boundingRect(contour)), area=area, perimeter=perimeter,
                               circularity=4*pi*area/perimeter**2 if perimeter else 0.0))
    return sorted(result, key=lambda item: -item['area'])


def _template_matches(image, template, compare):
    image, template = _image(image), _image(template)
    h, w = template.shape[:2]
    if h > image.shape[0] or w > image.shape[1]:
        raise ValueError('Template exceeds the source dimensions.')
    fg = _bgra(template)
    mask = alpha_mask(fg, 0)
    count = cv2.countNonZero(mask)
    if not count:
        raise ValueError('Template is fully transparent.')
    reference, target = _bgra(image)[:, :, :3], fg[:, :, :3]
    scores = cv2.matchTemplate(reference, target, cv2.TM_SQDIFF, mask=mask)
    def score(x, y):
        error = cv2.norm(reference[y:y+h, x:x+w], target, cv2.NORM_L2, mask)
        return max(0.0, 1 - error / (255*sqrt(3*count)))
    x, y = cv2.minMaxLoc(scores)[2]
    best = dict(box=[x, y, w, h], score=score(x, y))
    if compare:
        # Neighboring shifts of this same patch should not count as a second object.
        scores[max(0,y-h+1):y+h, max(0,x-w+1):x+w] = np.inf
        minimum, _, pos, _ = cv2.minMaxLoc(scores)
        best['second_score'] = score(*pos) if isfinite(minimum) else None
    return best


def match(image, template):
    """Best same-scale patch. Score is 1 minus normalized RMSE, not a probability."""
    return _template_matches(image, template, False)


def calibrate(positives, negatives):
    """Choose a match threshold between labeled scores. Refuse overlapping samples."""
    hit = min(_number(v, 'positive score', high=1) for v in positives)
    miss = max(_number(v, 'negative score', high=1) for v in negatives)
    if hit <= miss:
        raise ValueError('Scores overlap. Use a more distinctive template or narrower search region.')
    return (hit + miss) / 2


def detect(image, template, minimum, margin=.05):
    """Same metric as match. Return a usable box only for a distinct match."""
    minimum = _number(minimum, 'minimum', high=1)
    margin = _number(margin, 'margin', high=1)
    result = _template_matches(image, template, True)
    best, other = result['score'], result['second_score']
    if best < minimum:
        result.update(status='absent', box=None)
    elif other is not None and (other >= minimum or best - other < margin):
        result.update(status='ambiguous', box=None)
    else:
        result.update(status='matched')
    return result


def _warp(image, matrix, size):
    warp = cv2.warpAffine if matrix.shape == (2, 3) else cv2.warpPerspective
    if image.ndim == 3 and image.shape[2] == 4:
        return _straight(warp(_premultiply(image), matrix, size))
    return warp(image, matrix, size)


def _pair(before, after):
    before, after = _image(before), _image(after)
    if before.shape[:2] != after.shape[:2]:
        raise ValueError('Use equal canvas dimensions.')
    return before, after


def align(reference, image):
    """Undo a translation. Report measured input shift and phase response for review."""
    reference, image = _pair(reference, image)
    a, b = (gray(v).astype(np.float32) for v in (reference, image))
    if min(a.shape) < 3 or not np.ptp(a) or not np.ptp(b):
        raise ValueError('Translation estimation needs textured images.')
    h, w = a.shape
    # Phase correlation uses the center of the padded DFT as its origin.
    # Even dimensions avoid a half-pixel bias on odd-length optimal DFTs.
    size = tuple(2 * cv2.getOptimalDFTSize((v + 1) // 2) for v in (h, w))
    pad = ((0, size[0] - h), (0, size[1] - w))
    (x, y), response = cv2.phaseCorrelate(np.pad(a, pad), np.pad(b, pad))
    if not all(map(isfinite, (x, y, response))):
        raise ValueError('Could not estimate a finite translation.')
    matrix = np.float32([[1, 0, -x], [0, 1, -y]])
    return _warp(image, matrix, (w, h)), dict(shift=[x, y], response=response)


def _changed_pixels(before, after, threshold):
    before, after = _pair(before, after)
    threshold = _int(threshold, 'threshold', 0, 255)
    if before.shape == after.shape and (before.ndim == 2 or before.shape[2] == 3):
        diff = cv2.absdiff(before, after)
    else:
        diff = cv2.absdiff(_premultiply(before), _premultiply(after))
    if diff.ndim == 3:
        diff = np.max(diff, axis=2)
    return (diff > threshold).astype(np.uint8)


def changes(before, after, threshold=20, min_area=1):
    """Compare visible color and opacity. Return a filtered change mask and regions."""
    mask = clean_mask(_changed_pixels(before, after, threshold), 0, min_area)
    return mask, components(mask)


def region_change(before, after, box, threshold=20, min_fraction=.01):
    """Check a region without segmenting the entire frame. A pixel change alone has no semantic meaning."""
    _pair(before, after)
    minimum = _number(min_fraction, 'minimum fraction', high=1)
    mask = _changed_pixels(crop(before, box), crop(after, box), threshold)
    pixels = cv2.countNonZero(mask)
    fraction = pixels / mask.size
    return dict(changed=pixels > 0 and fraction >= minimum, pixels=pixels, fraction=fraction)


def scan(image):
    """Adaptive document binarization for dark ink on light paper. No OCR."""
    return cv2.adaptiveThreshold(gray(image), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 9)


def rectify(image, corners, size=None):
    """Rectify four ordered source pixel centers TL, TR, BR, BL into a flat image."""
    image = _image(image)
    p = np.asarray(corners, dtype=np.float32)
    if (p.shape != (4, 2) or not np.isfinite(p).all() or (p < 0).any()
            or (p[:, 0] >= image.shape[1]).any() or (p[:, 1] >= image.shape[0]).any()
            or not cv2.isContourConvex(p) or cv2.contourArea(p, oriented=True) <= 0):
        raise ValueError('Provide a convex ordered TL, TR, BR, BL quadrilateral inside the image.')
    if size is None:
        top, right, bottom, left = np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)
        size = (round(float(max(top, bottom))) + 1, round(float(max(left, right))) + 1)
    w, h = (_int(v, 'size', 2, 32766) for v in size)
    target = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    return _warp(image, cv2.getPerspectiveTransform(p, target), (w, h))


def flow(before, after):
    """Dense Farneback motion estimate in pixels per frame pair, H x W x (dx,dy)."""
    before, after = _pair(before, after)
    return cv2.calcOpticalFlowFarneback(gray(before), gray(after), None, 0.5, 3, 15, 3, 5, 1.2, 0)
