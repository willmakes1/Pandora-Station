"""On-demand OpenCV recipes. Host search never imports cv2 or runs example code."""
from functools import lru_cache
import re
from typing import NamedTuple


class _Recipe(NamedTuple):
    key: str
    name: str
    description: str
    terms: str
    inputs: str
    approach: str
    check: str
    pitfall: str
    source: str


_RECIPES = (
    _Recipe('cutout', 'Remove a solid background',
        'Make a transparent PNG from a color key while retaining the original alpha.',
        'chroma hsv mask cutout sprite matte green screen transparency opacity asset feather',
        'BGR or BGRA image and two HSV triples. Hue runs from 0 to 179 and can wrap around red.',
        'Sample the background, invert the key, clean the mask and clip it to existing opacity.',
        'Check fine edges against both dark and light backgrounds.',
        'A matching foreground color also disappears. Use a foreground selection instead.',
        """
def process(image, lower, upper, feather=0):
    keep = cv.bitwise_not(h.color_mask(image[:, :, :3], lower, upper))
    keep = h.clean_mask(keep, radius=1)
    if h.bounds(keep) is None:
        raise ValueError("No foreground remains")
    return h.cutout(image, keep, feather=feather)
"""),
    _Recipe('grabcut', 'Isolate a foreground object',
        'Extract an object from a varied background using a rough selection rectangle.',
        'segmentation select crop mask alpha background removal product photo cutout',
        'BGR image and an inner rectangle (x, y, width, height) enclosing the subject.',
        'Give GrabCut examples of the background outside the box. Combine definite and probable foreground.',
        'Inspect the silhouette, especially gaps and parts near the box edge.',
        'A tight box clips the subject. Enlarge it while retaining some known background.',
        """
def process(image, box):
    x, y, w, height = box
    rows, cols = image.shape[:2]
    if not (0 <= x < x+w <= cols and 0 <= y < y+height <= rows and w*height < rows*cols):
        raise ValueError("Keep some background outside the selection")
    labels = np.zeros((rows, cols), np.uint8)
    bg, fg = (np.zeros((1, 65), np.float64) for _ in range(2))
    cv.grabCut(image, labels, box, bg, fg, 5, cv.GC_INIT_WITH_RECT)
    mask = np.isin(labels, [cv.GC_FGD, cv.GC_PR_FGD]).astype(np.uint8) * 255
    if not mask.any():
        raise ValueError("Select a more distinct foreground")
    return h.cutout(image, mask)
"""),
    _Recipe('icon', 'Scale an icon without dark fringes',
        'Fit a transparent asset into a square button or thumbnail while preserving aspect ratio.',
        'logo resize png alpha premultiply antialias downsample gui interface toolbar',
        'BGRA image and a positive square size in pixels.',
        'Premultiply the color channels before interpolation, undo it afterward and center on a clear canvas.',
        'Check the icon at its actual screen size on contrasting backgrounds.',
        'RGB in fully transparent pixels can bleed into visible edges during ordinary resizing.',
        """
def process(image, size=64):
    height, width, channels = image.shape
    if channels != 4 or size <= 0:
        raise ValueError("Expected BGRA and a positive size")
    scale = size / max(height, width)
    w, t = [max(1, round(v * scale)) for v in (width, height)]
    src = image.astype(np.float32) / 255
    src[:, :, :3] *= src[:, :, 3:]
    tile = cv.resize(src, (w, t), interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)
    tile[:, :, :3] /= np.maximum(tile[:, :, 3:], 1e-6)
    out = np.zeros((size, size, 4), np.uint8)
    x, y = (size - w)//2, (size - t)//2
    out[y:y+t, x:x+w] = np.rint(tile.clip(0, 1) * 255).astype(np.uint8)
    return out
"""),
    _Recipe('composite', 'Check transparency on two backgrounds',
        'Make side-by-side dark and light previews of the same transparent layer.',
        'alpha blend overlay matte composite proof asset preview png shadow halo',
        'A BGRA foreground at the desired viewing scale.',
        'Composite the same pixels over two flat tones and compare the edges.',
        'Check faint outlines, shadows and unintended opaque margins.',
        'Saving the proof instead of the original layer discards transparency.',
        """
def process(layer):
    tones = [np.full((*layer.shape[:2], 3), level, np.uint8) for level in (20, 235)]
    return np.hstack([h.composite(background, layer) for background in tones])
"""),
    _Recipe('atlas', 'Pack frames with a shared pivot',
        'Build a padded sprite sheet and a manifest from an ordered animation.',
        'texture atlas animation frames spritesheet flipbook transparent png pivot anchor export',
        'Ordered equal-size BGRA frames, a frame rate and a common frame-space pivot in pixels.',
        'Keep a stable canvas for every pose. Pack the atlas and store its frame rectangles with the image.',
        'Crop each rectangle back out and compare it to the corresponding input frame.',
        'Trimming each frame independently can cause motion jitter.',
        """
def process(frames, fps=12, pivot=None):
    if not frames or fps <= 0:
        raise ValueError("Supply frames and a positive frame rate")
    sheet, manifest = h.atlas(frames, padding=2, pivot=pivot)
    manifest["fps"] = fps
    for frame, item in zip(frames, manifest["frames"]):
        if not np.array_equal(h.crop(sheet, item["rect"]), frame):
            raise ValueError("Atlas changed frame pixels")
    return sheet, manifest
"""),
    _Recipe('collision', 'Build a collision mask',
        'Create a binary body mask and bounds independently of the visual glow or shadow.',
        'sprite hitbox hit box collider silhouette alpha erosion interactive game physics pygame',
        'BGRA frame, opacity threshold from 0 to 254 and optional inset in pixels.',
        'Threshold a body-only layer if available and erode conservatively. Cache each transformed pose.',
        'Overlay the bounds on the frame and test grazes at the final display scale.',
        'A high threshold or large inset can erase thin features or the entire body.',
        """
def process(frame, threshold=160, inset=0):
    if inset < 0 or not 0 <= threshold <= 254:
        raise ValueError("Invalid threshold or inset")
    mask = h.alpha_mask(frame, threshold=threshold)
    if inset:
        mask = cv.erode(mask, np.ones((3, 3), np.uint8), iterations=inset,
                        borderType=cv.BORDER_CONSTANT, borderValue=0)
    box = h.bounds(mask)
    if box is None:
        raise ValueError("Empty collision mask")
    return mask, box
"""),
    _Recipe('hit_test', 'Check overlap between two masks',
        'Test pixel contact with an early rectangle rejection for distant objects.',
        'hit box hitbox collision sprite mouse pointer interaction click game mask contact physics',
        'Two binary masks and each mask canvas origin (x, y) in the same pixel coordinate system.',
        'Intersect the rectangles first. Compare only the overlapping mask slices.',
        'Test exact contact, one-pixel separation, overlap and negative positions.',
        'A visual pivot is rarely the top left corner. Convert pivots to origins before testing.',
        """
def process(a, origin_a, b, origin_b):
    ax, ay = origin_a
    bx, by = origin_b
    x0, y0 = max(ax, bx), max(ay, by)
    x1 = min(ax + a.shape[1], bx + b.shape[1])
    y1 = min(ay + a.shape[0], by + b.shape[0])
    if x1 <= x0 or y1 <= y0:
        return False
    left = a[y0-ay:y1-ay, x0-ax:x1-ax]
    right = b[y0-by:y1-by, x0-bx:x1-bx]
    return bool(np.any((left != 0) & (right != 0)))
"""),
    _Recipe('outline', 'Trace silhouettes and holes',
        'Convert a binary mask into simplified polygon rings with parent indices.',
        'contour vector svg outline silhouette geometry cad path simplify polygon shape tracing',
        'Binary mask and a simplification tolerance in pixels.',
        'Use contour hierarchy to retain cutouts. Compare simplified rings against the original mask.',
        'Confirm ring nesting and check thin bridges after simplification.',
        'Small remnants may have fewer than three vertices. Do not use those as closed faces.',
        """
def process(mask, tolerance=1.0):
    contours, hierarchy = cv.findContours(mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    result = []
    for i, contour in enumerate(contours):
        points = cv.approxPolyDP(contour, tolerance, True).reshape(-1, 2)
        result.append({"parent": int(hierarchy[0, i, 3]), "points": points.tolist()})
    return result
"""),
    _Recipe('regions', 'Count color regions',
        'Locate separate regions of a chosen color and summarize their areas and centroids.',
        'segment hsv threshold morphology connected component count object blobs color range',
        'BGR image, lower and upper HSV triples, and the smallest region area in pixels.',
        'Threshold the selected hue, remove small artifacts and sort components left to right.',
        'Overlay each returned rectangle and compare the count with the source.',
        'Touching objects can merge. Check separation before relying on counts.',
        """
def process(image, lower, upper, min_area=16):
    mask = h.clean_mask(h.color_mask(image, lower, upper), radius=1, min_area=min_area)
    regions = h.components(mask, min_area=min_area)
    return mask, sorted(regions, key=lambda region: region["center"][0])
"""),
    _Recipe('measure', 'Estimate planar dimensions',
        'Estimate oriented bounding dimensions with a known scale in the same plane.',
        'cad measurements distance calibrated scale millimeter length size width manufacturing rectangle',
        'Binary silhouette of one part, a measured reference span in pixels and its known length.',
        'Fit a minimum-area rectangle to the largest outline and apply the same reference scale to both sides.',
        'Compare another known length and record scale, units and measurement uncertainty.',
        'Perspective or distortion changes the scale. This estimate cannot establish manufacturing tolerances.',
        """
def process(mask, reference_pixels, reference_length):
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours or min(reference_pixels, reference_length) <= 0:
        raise ValueError("Need a silhouette and a positive reference scale")
    rect = cv.minAreaRect(max(contours, key=cv.contourArea))
    if min(rect[1]) <= 0:
        raise ValueError("Degenerate silhouette")
    scale = reference_length / reference_pixels
    return {"lengths": sorted(d * scale for d in rect[1]), "corners_px": cv.boxPoints(rect).tolist()}
"""),
    _Recipe('shape_diff', 'Compare two silhouettes',
        'Measure intersection over union and mark missing or surplus geometry in different colors.',
        'cad comparison defect mask shape missing difference IoU tolerance coverage',
        'Two aligned binary masks of the same size, expected first.',
        'Show shared pixels in gray, missing pixels in red and extra pixels in blue.',
        'Review local discrepancies even when the aggregate overlap is high.',
        'An incorrect alignment changes the score. Two empty regions have no defined overlap ratio.',
        """
def process(expected, actual):
    if expected.shape != actual.shape:
        raise ValueError("Align the two masks first")
    a, b = expected != 0, actual != 0
    union = np.count_nonzero(a | b)
    overlap = np.count_nonzero(a & b) / union if union else None
    preview = np.zeros((*a.shape, 3), np.uint8)
    preview[a & b], preview[a & ~b], preview[b & ~a] = (150,150,150), (0,0,255), (255,0,0)
    return preview, overlap
"""),
    _Recipe('seams', 'Check repeating texture edges',
        'Compare opposite edges against ordinary neighboring pixels and build a tiled proof.',
        'material tile texture seamless repeat seam border pattern game blender',
        'Gray or BGR texture of at least two pixels in each dimension.',
        'Measure absolute jumps at each seam and compare with changes inside the texture.',
        'Inspect the center of the tiled proof at the intended viewing distance.',
        'Natural strong gradients affect the numbers. Avoid a pass or fail based only on the average.',
        """
def process(image):
    if min(image.shape[:2]) < 2:
        raise ValueError("Expected a nontrivial texture")
    values = image.astype(np.float32)
    jumps = {}
    for name, axis in (("vertical", 1), ("horizontal", 0)):
        lines = np.moveaxis(values, axis, 0)
        jumps[name] = {"seam": float(np.abs(lines[0] - lines[-1]).mean()),
                       "interior": float(np.abs(np.diff(lines, axis=0)).mean())}
    return cv.repeat(image, 2, 2), jumps
"""),
    _Recipe('template', 'Locate a unique interface element',
        'Find one distinct template match in a screenshot or decline an ambiguous result.',
        'ui button automation matching locate control anchor gui icon visual testing',
        'Screenshot and textured template at the same scale. Tune the score and separation on labeled examples.',
        'Find the highest correlation, suppress overlapping boxes and check the next candidate.',
        'Include screens containing no target and repeated copies. Verify the surrounding context separately.',
        'Correlation is not a probability or permission to act. Different DPI settings change the match.',
        """
def process(image, template, minimum=0.9, margin=0.08):
    source, patch = h.gray(image), h.gray(template)
    height, width = patch.shape
    if height > source.shape[0] or width > source.shape[1] or not patch.std():
        raise ValueError("Use a smaller, textured template")
    scores = cv.matchTemplate(source, patch, cv.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv.minMaxLoc(scores)
    scores[max(0,y-height+1):y+height, max(0,x-width+1):x+width] = -1
    if best < minimum or best - scores.max() < margin:
        return None
    return {"box": [x, y, width, height], "score": best}
"""),
    _Recipe('align', 'Register translated frames',
        'Estimate translation before comparing two still images of a fixed scene.',
        'alignment phase correlation shift registration match offset document camera screenshots',
        'Same-sized textured reference and candidate images with only small translation expected.',
        'Reject uncertain or large shifts. Crop away edges that may be filled by the warp.',
        'Verify that stable landmarks coincide in the overlap. Keep the original frames.',
        'Alignment can erase genuine layout movement. Skip it when positioning is the feature under test.',
        """
def process(reference, image, min_response=0.3, max_shift=20):
    aligned, fit = h.align(reference, image)
    displacement = max(abs(v) for v in fit["shift"])
    if fit["response"] < min_response or displacement > max_shift:
        raise ValueError("Unreliable registration")
    pad = int(np.ceil(displacement)) + 1
    if min(image.shape[:2]) <= 2 * pad:
        raise ValueError("No useful overlap")
    return reference[pad:-pad, pad:-pad], aligned[pad:-pad, pad:-pad], fit
"""),
    _Recipe('changes', 'Find visual regressions',
        'Compare two UI captures and return the changed regions outside ignored areas.',
        'before after screenshot gui application testing regression pixel differences diff ignore motion',
        'Equally sized BGR frames and optional binary mask of deliberately ignored pixels.',
        'Threshold pixel changes, suppress known transient regions and recalculate connected components.',
        'Inspect changed regions and check the intended feature directly.',
        'A change can be incidental. A static screen can be a correct result.',
        """
def process(before, after, ignore=None, threshold=20, min_area=8):
    mask, _ = h.changes(before, after, threshold=threshold, min_area=1)
    if ignore is not None:
        if ignore.shape != mask.shape:
            raise ValueError("Use an ignore mask matching the frame")
        mask[ignore != 0] = 0
    return mask, h.components(mask, min_area=min_area)
"""),
    _Recipe('scan', 'Rectify a photographed document',
        'Turn four page corners into a flat page and make a high-contrast reading copy.',
        'perspective warp scan receipt form page paper threshold scanner rectify OCR preprocess',
        'BGR image and convex page corners in top-left, top-right, bottom-right, bottom-left order.',
        'Choose the output aspect ratio from the paper size when known. Keep the rectified color image.',
        'Check all four margins and fine text against the original color image.',
        'Thresholding can lose pale text or handwriting. It does not transcribe text.',
        """
def process(image, corners, size=None):
    page = h.rectify(image, corners, size=size)
    return page, h.scan(page)
"""),
    _Recipe('deskew', 'Straighten ruled pages',
        'Estimate a small tilt from long horizontal lines and rotate without clipping corners.',
        'deskew straighten horizon lines rotate document worksheet forms page',
        'Gray or BGR page with several long near-horizontal ruling lines.',
        'Use the median line angle. Decline corrections if the angles disagree.',
        'Compare edge and center rows after rotation and check for clipped corners.',
        'Perspective distortion requires a four-corner correction first.',
        """
def process(image):
    height, width = image.shape[:2]
    segments = cv.HoughLinesP(h.edges(image), 1, np.pi / 360, 25,
                              minLineLength=max(24, width//4), maxLineGap=6)
    if segments is None:
        raise ValueError("No clear ruling lines")
    lines = segments.reshape(-1, 4)
    angles = np.degrees(np.arctan2(lines[:,3] - lines[:,1], lines[:,2] - lines[:,0]))
    angles = (angles + 90) % 180 - 90
    candidates = angles[np.abs(angles) < 15]
    if len(candidates) < 2 or np.std(candidates) > 2:
        raise ValueError("Ambiguous page tilt")
    angle = float(np.median(candidates))
    matrix = cv.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    shape = np.ceil(np.abs(matrix[:, :2]) @ [width, height]).astype(int)
    matrix[:, 2] += (shape - [width, height]) / 2
    return cv.warpAffine(image, matrix, tuple(shape), borderValue=(255,255,255)), angle
"""),
    _Recipe('table', 'Locate a ruled table grid',
        'Find row and column boundaries in a flat form or spreadsheet screenshot.',
        'table extraction worksheet excel grid cells document layout rows columns morphology',
        'Cropped, deskewed table with dark straight rules on a bright background.',
        'Separate long horizontal and vertical strokes. Merge adjacent grid pixels into one coordinate.',
        'Compare the boundaries with visible cell edges. Confirm merged cells separately.',
        'Borderless tables and text underlines can defeat line-based detection.',
        """
def process(image):
    ink = 255 - h.scan(image)
    height, width = ink.shape
    def centers(length, axis):
        lines = cv.morphologyEx(ink, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_RECT, length))
        coords = np.flatnonzero(np.mean(lines > 0, axis=axis) > 0.45)
        return [int(np.round(group.mean())) for group in np.split(coords, np.where(np.diff(coords)>1)[0]+1)
                if group.size]
    return {"rows": centers((max(5, width//5), 1), 1),
            "columns": centers((1, max(5, height//5)), 0)}
"""),
    _Recipe('chart', 'Sample a colored chart series',
        'Extract approximate points from a calibrated plot without inventing missing samples.',
        'digitize line graph data research chart curve measurement axes series values spreadsheet',
        'A plot cropped to its axis bounds. Supply HSV limits, left/right x values and bottom/top y values.',
        'Use the center of one contiguous stroke per column and omit ambiguous or empty columns.',
        'Compare sampled points against known ticks. Prefer the original numeric series if available.',
        'This mapping assumes linear axes. Matching legends, labels or multiple curves contaminate the sample.',
        """
def process(plot, lower, upper, x_range, y_range):
    mask = h.color_mask(plot, lower, upper)
    height, width = mask.shape
    if min(height, width) < 2:
        raise ValueError("Crop to the true plot area")
    points = []
    for x in range(width):
        rows = np.flatnonzero(mask[:, x])
        if not rows.size or np.any(np.diff(rows) > 1):
            continue
        u, v = x/(width-1), 1-float(np.median(rows))/(height-1)
        points.append([x_range[0]+u*(x_range[1]-x_range[0]), y_range[0]+v*(y_range[1]-y_range[0])])
    return points
"""),
    _Recipe('motion', 'Visualize a motion field',
        'Overlay sampled displacement vectors on a frame and return dense optical flow.',
        'video animation movement optical flow direction arrows vector displacement tracking',
        'Consecutive BGR frames from the same fixed view. Spacing is in pixels.',
        'Estimate flow, then draw a sparse subset of vectors large enough to review.',
        'Check directions against visible landmarks and compare several pairs of frames.',
        'Textureless regions give weak estimates. Camera motion can dominate independent movement.',
        """
def process(before, after, spacing=16):
    flow = h.flow(before, after)
    view = before.copy()
    for y in range(spacing//2, flow.shape[0], spacing):
        for x in range(spacing//2, flow.shape[1], spacing):
            dx, dy = map(float, flow[y, x])
            if dx*dx + dy*dy >= 1:
                cv.arrowedLine(view, (x, y), (round(x+dx), round(y+dy)), (0,220,255), 1, cv.LINE_AA)
    return view, flow
"""),
    _Recipe('track', 'Track a colored marker',
        'Follow a measured marker across frames while preserving missing observations.',
        'tracking centroid hsv marker temporal trajectory position motion object blobs',
        'Iterable of BGR frames, HSV limits and a maximum plausible shift in pixels between frames.',
        'Start from a single candidate. Keep only unambiguous nearby detections and reset after a miss.',
        'Test empty frames, multiple markers and reappearance after occlusion.',
        'A reacquired marker is a new observation. Color alone cannot prove continuity.',
        """
def process(frames, lower, upper, max_step=30):
    previous = None
    for frame in frames:
        points = [r["center"] for r in h.components(h.color_mask(frame, lower, upper), min_area=8)]
        if previous is not None:
            points = [p for p in points if np.linalg.norm(np.subtract(p, previous)) <= max_step]
        previous = points[0] if len(points) == 1 else None
        yield previous
"""),
    _Recipe('tracks', 'Track objects and forecast motion',
        'Associate labeled boxes across frames and inspect a separate debugging overlay.',
        'tracker real time detection trajectory prediction velocity tracking identities object controller motion',
        'BGR frame stream, HSV limits and maximum distance from a predicted center in pixels.',
        'Use h.components or supply dicts with box and optional label. Keep the tracker between frames. '
        'Use dt and ahead in seconds for pixels per second, or leave both in frames.',
        'Compare forecasts with the next observations. IDs are local estimates. Reset on a cut or resize.',
        'Missing objects have no row. Ambiguous rows have no ID. Never pass the overlay back as input.',
        """
def process(frames, lower, upper, max_step=30):
    tracker = h.Tracker(max_step=max_step)
    for frame in frames:
        observations = h.components(h.color_mask(frame, lower, upper), min_area=8)
        tracks = tracker.update(observations)
        yield tracks, h.overlay(frame, tracks)
"""),
    _Recipe('region_check', 'Verify a region and map coordinates',
        'Measure local visual change and translate a point from a scaled crop into the source.',
        'assertion region of interest roi pixel comparison threshold feedback mapping coordinates viewport scale',
        'Before and after frames of the same size, a source box [x,y,width,height] and a point in its resized crop.',
        'Use content bounds for both coordinate systems. Exclude letterbox padding.',
        'Check the expected region against a stationary baseline. Confirm the intended effect independently.',
        'Account for animations or cursor movement. An unrelated change can exceed the threshold.',
        """
def process(before, after, box, resized_wh, point):
    changed = h.region_change(before, after, box, threshold=20, min_fraction=0.02)
    mapped = h.map_point(point, [0, 0, *resized_wh], box)
    return changed, mapped
"""),
    _Recipe('calibration', 'Calibrate a visual detector',
        'Choose a template score threshold from labeled samples and reject ambiguous hits.',
        'calibration threshold confidence recognition object detection unique matching controller visual assertion',
        'Same-scale positive and negative frames, a template and an independent sample to test.',
        'Compute minimum once. Reuse h.detect on subsequent samples. A matched result includes a box.',
        'Check misses, duplicates and altered backgrounds on held-out frames before issuing inputs.',
        'The score measures visual similarity. Overlapping calibration scores need a different signal.',
        """
def process(positives, negatives, template, sample):
    hits = [h.match(frame, template)["score"] for frame in positives]
    misses = [h.match(frame, template)["score"] for frame in negatives]
    minimum = h.calibrate(hits, misses)
    return minimum, h.detect(sample, template, minimum)
"""),
    _Recipe('events', 'Keep visual state transitions',
        'Yield a keyframe when a measured state changes, dropping consecutive repeats.',
        'event keyframe test checkpoint visual replay trace selector compact evidence transition stream',
        'Iterable of frames and a callable returning a comparable value such as a string or integer.',
        'Compare a compact signal on successive frames. Preserve uncertainty as a separate state.',
        'Try a sequence that returns to the initial state and check that both transitions appear.',
        'Raw floating-point signals can jitter. Quantize or debounce them before comparison.',
        """
def process(frames, measure):
    previous = object()
    for index, frame in enumerate(frames):
        state = measure(frame)
        if state != previous:
            yield index, state, frame.copy()
            previous = state
"""),
    _Recipe('live_test', 'Test a live project window',
        'Run a repeatable visual test on an authorized native preview using a local Python controller.',
        'opencv interactive testing automation script agent player live feedback controller capture replay session',
        'One .py file defining step(frame, state). Frame is uint8 BGR. State persists locally with seed, step, '
        'elapsed and your own keys. Select a meaningful region. Only enable an input when appropriate. '
        'For browser_test or an approved browser_action controller, use frame.shape. Browser frames fit within '
        '1280x800. Online coordinates are relative to the selected surface. Use left-pointer actions or focused '
        'navigation keys. Local previews also support letters and digits.',
        'Return optional actions (interact format), boxes [[x,y,w,h]], numeric metrics and mark=True for a keyframe. '
        'To finish, omit actions and return stop="observed", "uncertain" or "failed".',
        'Check the marked frames against the intended effect. This example detects a visible change only.',
        'An uncertain input may already have executed. Observe before deciding what to do next.',
        """
def step(frame, state):
    height, width = frame.shape[:2]
    box = [width//4, height//4, width//2, height//2]
    sample = h.crop(frame, box)
    if "baseline" not in state:
        state["baseline"] = sample
        command = None  # Optional one-time input, e.g. {"type": "key", "key": "Tab"}
        return {"boxes": [box], "mark": True, "actions": [command] if command else []}
    check = h.region_change(state["baseline"], sample, [0, 0, *box[2:]])
    result = {"boxes": [box], "metrics": {"changed_fraction": check["fraction"]}}
    if check["changed"]:
        result.update(stop="observed", mark=True)
    return result
"""),
    _Recipe('control_loop', 'Test an interactive app from its own frames',
        'Exercise a local simulation or preview with a small scripted observe, act and verify loop.',
        'pygame automation test testing player interactive control loop visual input feedback callback game run simulation live',
        'Owned in-process callbacks. observe returns a BGR frame, decide returns a command or None, '
        'advance applies it and ticks once, and reached checks an observable result.',
        'For Pygame read the rendered surface with pygame.surfarray.array3d(surface).transpose(1,0,2) '
        'and cv.cvtColor(rgb, cv.COLOR_RGB2BGR). A sample reached callback is '
        'lambda frame: h.match(frame, target)["score"] >= threshold. Calibrate against known misses. '
        'Use a fixed simulation timestep. Keep controls inside the tested app.',
        'Review the first and last frame and confirm the stopping condition with an independent check.',
        'A scripted loop needs a reliable visual signal. Stop on uncertainty. Do not replay uncertain input.',
        """
def process(observe, decide, advance, reached, max_steps):
    if max_steps < 0:
        raise ValueError("Choose a nonnegative test length")
    first = observe().copy()
    frame = first
    for step in range(max_steps+1):
        if reached(frame):
            status = "observed"
            break
        if step == max_steps:
            status = "test window ended"
            break
        command = decide(frame)
        if command is None:
            status = "uncertain"
            break
        advance(command)
        frame = observe().copy()
    return {"status": status, "inputs": step}, first, frame
"""),
    _Recipe('keyframes', 'Select representative frames',
        'Stream the first frame and subsequent changes relative to the last selected view.',
        'video trace thumbnails time lapse key frame sequence storyboard scene change animation sampling',
        'Iterable of frames and a minimum mean thumbnail change in grayscale levels.',
        'Compare downsampled grayscale frames, then retain original pixels only for selected indices.',
        'Check that short but important events survive the chosen threshold.',
        'Small controls can disappear in whole-frame averages. Crop to the relevant region first.',
        """
def process(frames, threshold=10):
    previous = None
    for i, frame in enumerate(frames):
        mini = cv.resize(h.gray(frame), (96, 54), interpolation=cv.INTER_AREA)
        if previous is None or cv.absdiff(mini, previous).mean() >= threshold:
            previous = mini
            yield i, frame.copy()
"""),
    _Recipe('quality', 'Screen an image dataset',
        'Measure contrast, clipping and edge detail to identify files worth reviewing.',
        'quality checks blank black gray frame blur focus sharpness exposure saturation dataset curation',
        'Images at comparable scales and with comparable subject matter.',
        'Compare values within each asset category. Inspect outliers before excluding any file.',
        'Review a sample of both flagged and unflagged images.',
        'A flat graphic can be intentionally simple. Low detail alone cannot prove a failed render.',
        """
def process(image):
    gray = h.gray(image)
    return {"width": gray.shape[1], "height": gray.shape[0],
            "contrast": float(gray.std()), "detail": float(cv.Laplacian(gray, cv.CV_64F).var()),
            "dark_fraction": float((gray <= 2).mean()), "light_fraction": float((gray >= 253).mean())}
"""),
    _Recipe('duplicates', 'Find similar image candidates',
        'Compare coarse structure and brightness to flag near-duplicates for human review.',
        'image dataset curation similar duplicate dedup perceptual hash match',
        'Two source images whose aspect ratios and crops have been checked.',
        'Compare adjacent brightness gradients at thumbnail size, then compare actual pixel differences.',
        'Review the originals side by side. Keep both files unless removal was explicitly requested.',
        'Different assets can share a gradient pattern. Similarity is not file identity.',
        """
def process(a, b):
    def sample(image):
        thumb = cv.resize(h.gray(image), (33, 32), interpolation=cv.INTER_AREA)
        return thumb, thumb[:, 1:] > thumb[:, :-1]
    x, gx = sample(a)
    y, gy = sample(b)
    return {"gradient_disagreement": float((gx != gy).mean()),
            "mean_delta": float(cv.absdiff(x, y).mean())}
"""),
    _Recipe('contact_sheet', 'Build a labeled contact sheet',
        'Review multiple candidates, render passes or checkpoints on one canvas.',
        'thumbnail gallery mosaic preview image tile candidate comparison dataset montage grid',
        'A nonempty list of BGR images and the desired column count.',
        'Fit without stretching and keep input order. Number the tiles so a reviewer can identify their sources.',
        'Inspect the selected original at full resolution before making a final judgment.',
        'A thumbnail can hide small text or edge artifacts.',
        """
def process(images, columns=4):
    if not images or columns < 1:
        raise ValueError("Need images and a positive column count")
    page = np.full((((len(images)+columns-1)//columns)*180, columns*240, 3), 28, np.uint8)
    for i, image in enumerate(images):
        height, width = image.shape[:2]
        scale = min(232/width, 150/height)
        w, t = max(1, round(width*scale)), max(1, round(height*scale))
        row, col = divmod(i, columns)
        x, y = col*240+(240-w)//2, row*180+(156-t)//2
        page[y:y+t, x:x+w] = cv.resize(image, (w, t), interpolation=cv.INTER_AREA)
        cv.putText(page, str(i+1), (col*240+5, row*180+172), cv.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,220), 1, cv.LINE_AA)
    return page
"""),
)

_BY_ID = {'cv.' + row.key: row for row in _RECIPES}
_IGNORE = {'cv', 'cv2', 'opencv', 'a', 'an', 'for', 'in', 'of', 'to', 'the', 'with', 'using', 'and',
           'helper', 'helpers', 'guides', 'recipes', 'examples', 'toolkit'}
_FORMS = {'boxes': 'box', 'icons': 'icon', 'images': 'image', 'masks': 'mask', 'frames': 'frame',
          'sprites': 'sprite', 'layers': 'layer', 'hitboxes': 'hitbox', 'edges': 'edge', 'photos': 'photo'}


def _words(value):
    return frozenset(_FORMS.get(w, w) for w in re.findall(r'[^\W_]+', value.casefold()) if w not in _IGNORE)


@lru_cache(maxsize=1)
def _index():
    return tuple((key, _words(key + ' ' + row.name), _words(row.description + ' ' + row.terms))
                 for key, row in _BY_ID.items())


def _info(key):
    row = _BY_ID[key]
    return dict(id=key, name=row.name, category='cv', description=row.description)


def cv_catalog(query='', *, offset=0, limit=8):
    """Rank short index entries only. No source or examples in a search page."""
    if not isinstance(query, str) or type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
        raise ValueError('Use a text query, nonnegative offset and positive limit.')
    wanted = _words(query)
    matches = []
    for key, names, tags in _index():
        direct = wanted & names
        hits = direct | (wanted & tags)
        if hits or not wanted:
            rank = (query.casefold().strip() == key, len(hits), len(direct))
            matches.append((rank, key))
    matches.sort(key=lambda pair: pair[0], reverse=True)
    end = offset + limit
    return {'records': [_info(key) for _, key in matches[offset:end]], 'total': len(matches),
            'next_offset': end if end < len(matches) else None}


def cv_guide(identifier):
    """Read an inert, editable Python starter for one local operation."""
    if not isinstance(identifier, str) or identifier not in _BY_ID:
        raise ValueError('Unknown OpenCV workflow. Search workflows for OpenCV and use an exact ID.')
    row = _BY_ID[identifier]
    execution = ('Use a Python script in /work. Call process with your local inputs. '
                 'Images are uint8 gray, BGR or BGRA. Read with h.read and save previews with h.write '
                 'under /data. Review actual outputs.')
    if row.key == 'live_test':
        execution = ('Save the adapted controller in the same project. Use vm_project_test (project mode test) '
                     'with run_id, path and expected_sha256 of that file. Optional steps and seed. '
                     'For a deliberate replay use vm_project_replay with run_id, from_run_id and test_id. '
                     'For browser surfaces pass controller={path,expected_sha256,steps?,fps?,seed?} with a /work-relative path '
                     'to vm_browser_test or approved browser_action kind=controller with element_id. Only local tests save replay data.')
    return dict(**_info(identifier), inputs=row.inputs, steps=[row.inputs, row.approach],
                acceptance_checks=[row.check], common_failures=[row.pitfall],
                provenance='pandora.authored_workflow', tools=['read_self', 'mini_task'],
                execution=execution,
                verification='The example defines a function. Run it on the intended inputs and inspect the result.',
                example_source='import cv2 as cv\nimport numpy as np\nimport harley_cv as h\n\n' + row.source)
