"""HUD drawing helpers, shared by live_loop.py (continuous demo) and
welcome_once.py (single-shot wake check).

The face mesh is a live Delaunay triangulation over 106 REAL per-frame
landmarks (insightface buffalo_l's bundled landmark_2d_106 model -- a
second, cheap crop-based model run alongside the primary detector, not a
synthetic shape) covering the actual jaw contour, both eyebrows, both
eyes, the nose bridge/nostrils, and both lip contours -- see
_dense_landmarks/_draw_triangulated_mesh below. Because every vertex is a
real detected point, the mesh boundary IS the actual face silhouette
(jawline, hairline-side temples), and it re-triangulates fresh every
frame, so it tracks position/rotation/expression exactly rather than
approximating it. If that model can't be loaded, draw_dense_face_mesh
falls back to the old synthetic fading oval mesh (_fading_mesh_lattice)
built from the primary detector's 5-point landmarks, so the HUD still
renders something.

Also draws viewfinder-style corner brackets framing the detected face,
the real 5-point landmarks, and a welcome panel.

Public API is deliberately unchanged (draw_overlay, draw_idle_hud,
draw_challenge_hint, draw_scanning_hint, draw_welcome_panel) -- callers
don't need to change, only the drawing style underneath does.
"""

import math
import os
import time
from typing import Any

import cv2
import numpy as np
from insightface.app.common import Face as _InsightFace
from insightface.model_zoo.landmark import Landmark
from numpy.typing import NDArray

from app.config import Settings
from app.pipeline.orchestrator import FaceResult
from app.pipeline.policy import effective_decision

RING_PADDING_FRAC = 0.18  # how far the head oval sits outside the raw face bbox

COLOR_SCANNING = (208, 208, 63)  # cyan/teal, BGR (matches docs/banner.svg's palette)
COLOR_SCANNING_BRIGHT = (245, 232, 143)
COLOR_GRANTED = (255, 140, 40)  # vivid blue, BGR -- kept distinct from scanning for a clear grant signal
COLOR_DENIED = (80, 80, 235)  # soft red, BGR -- kept distinct for a clear deny signal
COLOR_TEXT_PRIMARY = (245, 245, 245)
COLOR_TEXT_SECONDARY = (180, 180, 180)

FONT = cv2.FONT_HERSHEY_DUPLEX

# Indices into FaceResult.landmarks: (left_eye, right_eye, nose, left_mouth, right_mouth)
LEFT_EYE, RIGHT_EYE, NOSE, LEFT_MOUTH, RIGHT_MOUTH = 0, 1, 2, 3, 4


def _face_ellipse(bbox: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Returns (cx, cy, rx, ry) for an ellipse padded outward from bbox --
    the head oval sits around the face, not tight against it.
    """
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    cx, cy = int(x1 + w / 2), int(y1 + h / 2)
    rx = int(w / 2 * (1 + RING_PADDING_FRAC))
    ry = int(h / 2 * (1 + RING_PADDING_FRAC * 1.3))  # a touch more vertical room for chin/forehead
    return cx, cy, rx, ry


def draw_landmark_points(
    frame: NDArray[np.uint8], landmarks: NDArray[np.float32], color: tuple[int, int, int]
) -> None:
    """Marks the REAL detected 5-point landmarks (left_eye, right_eye,
    nose, left_mouth, right_mouth) -- not a decorative approximation,
    these are the actual coordinates RetinaFace returned for this frame.
    Dots only, no connecting lines -- an earlier version connected them
    into a quadrilateral/X shape, which read as a distracting blob in the
    middle of the face rather than useful detail.
    """
    for i in range(5):
        p = tuple(int(v) for v in landmarks[i])
        cv2.circle(frame, p, 3, color, -1, lineType=cv2.LINE_AA)


def _face_orientation(landmarks: NDArray[np.float32]) -> tuple[float, float, float]:
    """Returns (cx, cy, angle_degrees) computed from the real 5-point
    landmarks -- cx/cy is the landmark centroid (tracks the actual face
    center, including left/right shift, better than the raw bbox center),
    and angle is the head roll from the eye line, so a tilted head gets a
    tilted mesh instead of an oval that's always perfectly upright
    regardless of actual head pose.
    """
    left_eye, right_eye = landmarks[LEFT_EYE], landmarks[RIGHT_EYE]
    angle = math.degrees(math.atan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]))
    cx = float(np.mean(landmarks[:, 0]))
    cy = float(np.mean(landmarks[:, 1]))
    return cx, cy, angle


def _face_shape_radius(nx: float, ny: float) -> float:
    """Normalized "distance from center" used for the mesh's fade/visible
    boundary, shaped like an actual face silhouette instead of a plain
    ellipse: a real jaw is narrower than the cheekbones AND comes to a
    chin point well above where an ellipse of the same height would still
    be wide open -- a plain ellipse (or a width-only taper) keeps
    reaching just as far down, past the chin into the neck. `ny` is
    signed distance below (+) or above (-) the landmark centroid.
    Below the centroid both axes compress as ny grows: nx compression
    narrows the visible width toward the jaw, and ny compression makes
    distance-from-center grow faster than linear with depth, so the fade
    boundary is reached at a shallower actual ny -- pulling the bottom of
    the mesh up into a chin point instead of hanging on toward the
    collar. Above the centroid a milder taper rounds the forehead instead
    of a flat-topped oval.
    """
    if ny > 0.05:  # below the eye/nose/mouth centroid: taper toward the chin
        t = min(1.0, (ny - 0.05) / 0.95)
        width_scale = 1.0 - 0.55 * t
        depth_scale = 1.0 - 0.4 * t
    elif ny < -0.35:  # above the brow line: taper toward the rounded forehead/hairline
        t = min(1.0, (-ny - 0.35) / 0.65)
        width_scale = 1.0 - 0.22 * t
        depth_scale = 1.0
    else:
        width_scale = depth_scale = 1.0
    return math.hypot(nx / width_scale, ny / depth_scale)


def _fading_mesh_lattice(
    bbox: tuple[float, float, float, float],
    spacing: int,
    center: tuple[float, float] | None = None,
    angle_deg: float = 0.0,
) -> dict[tuple[int, int], tuple[int, int, float]]:
    """A triangular lattice (pure geometry, no external triangulation
    library) generated well past the face's actual size, with each point
    carrying a fade value (1.0 at center, smoothly down to 0.0 by the
    edge of the generated area) instead of a hard include/exclude cutoff.
    There is deliberately no boundary here for a hard edge to form at --
    density just tapers to nothing, so nothing reads as a drawn shape.
    Point positions come from the real detection bbox (via _face_ellipse)
    for sizing, so this scales with the actual detected face size; `center`
    and `angle_deg` (from _face_orientation, when real landmarks are
    available) let the whole lattice recenter and rotate to match the
    actual face position/tilt instead of always sitting as an
    axis-aligned oval around the bbox middle.
    """
    _bx, _by, rx, ry = _face_ellipse(bbox)
    cx, cy = center if center is not None else (float(_bx), float(_by))
    extent = 1.6  # generated well past r=1.0 so the fade reaches ~0 smoothly, no visible cutoff ring
    row_h = spacing * math.sqrt(3) / 2
    cos_a, sin_a = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    points: dict[tuple[int, int], tuple[int, int, float]] = {}
    row = 0
    ly: float = -ry * extent
    while ly <= ry * extent:
        offset = spacing / 2 if row % 2 else 0.0
        lx = -rx * extent + offset
        col = 0
        while lx <= rx * extent:
            nx, ny = lx / rx, ly / ry
            r = _face_shape_radius(nx, ny)
            # Smoothstep-style falloff: 1.0 up to r=0.35 (full density near
            # the real landmarks), linearly down to 0.0 by r=1.3 -- a
            # gradient, not a cutoff, so there's no edge to read as a shape.
            # r comes from _face_shape_radius, not a plain ellipse, so the
            # falloff -- and therefore the mesh's visible outline -- tapers
            # in toward the jaw/forehead like a real face instead of a
            # symmetric oval.
            # Every generated point is kept regardless of its fade value
            # (including exactly 0) -- excluding low-fade points here was
            # the actual bug in the previous version: it left still-
            # included neighboring points missing a connection right at
            # that radius, which formed a real (if dim) ring boundary.
            # Fade already makes distant points draw as black-on-black;
            # generation just stops naturally past r=1.3 since fade
            # clamps to exactly 0 there.
            fade = 1.0 - min(1.0, max(0.0, (r - 0.35) / (1.3 - 0.35)))
            # Rotate the local (pre-rotation) point into image space around
            # (cx, cy) -- fade above stays keyed to the local, unrotated
            # axes so the rotation doesn't distort the ellipse's shape.
            x = cx + lx * cos_a - ly * sin_a
            y = cy + lx * sin_a + ly * cos_a
            points[(row, col)] = (int(x), int(y), fade)
            lx += spacing
            col += 1
        ly += row_h
        row += 1
    return points


_DENSE_LANDMARK_MODEL_PATH = os.path.expanduser("~/.insightface/models/buffalo_l/2d106det.onnx")
_dense_landmark_model: Landmark | None = None
_dense_landmark_load_attempted = False


def _get_dense_landmark_model() -> Landmark | None:
    """Lazily loads insightface buffalo_l's bundled 106-point landmark
    model -- already downloaded locally as part of buffalo_l (see
    app/detection/retinaface_detector.py), just not loaded by the primary
    detector (which only needs "detection"). Loaded at most once; if it
    fails (e.g. the file is missing on some other machine), that failure
    is cached so every subsequent frame doesn't retry and re-fail --
    callers fall back to the synthetic mesh instead.
    """
    global _dense_landmark_model, _dense_landmark_load_attempted
    if not _dense_landmark_load_attempted:
        _dense_landmark_load_attempted = True
        try:
            model = Landmark(model_file=_DENSE_LANDMARK_MODEL_PATH)
            model.prepare(ctx_id=0)
            _dense_landmark_model = model
        except Exception:
            _dense_landmark_model = None
    return _dense_landmark_model


def get_dense_landmarks(
    frame: NDArray[np.uint8], bbox: tuple[float, float, float, float]
) -> NDArray[np.float32] | None:
    """Returns this frame's real 106-point face landmarks (jaw contour,
    both eyebrows, both eyes, nose bridge/nostrils, both lip contours) by
    running the actual model on the real pixels in `bbox` -- not derived
    or approximated from the primary detector's 5 points. None if the
    model isn't available.
    """
    model = _get_dense_landmark_model()
    if model is None:
        return None
    face = _InsightFace(bbox=np.asarray(bbox, dtype=np.float32))
    return np.asarray(model.get(frame, face), dtype=np.float32)


def _draw_triangulated_mesh(
    frame: NDArray[np.uint8], points: NDArray[np.float32], color: tuple[int, int, int]
) -> None:
    """Live Delaunay triangulation (cv2.Subdiv2D) over the real 106
    landmark points for this frame -- not a fixed edge list, so it needs
    no hardcoded assumption about which of the 106 indices are jaw vs.
    eyebrow vs. eye vs. nose vs. mouth; the triangulation just connects
    whichever real points are actually adjacent this frame. Re-run every
    call (every frame), so as the face moves, rotates, or changes
    expression, the mesh is re-derived from scratch each time rather than
    warped from a fixed topology -- it always exactly matches the current
    detection. The mesh boundary here is the real jaw/temple contour
    (real points), not a synthetic cutoff, so unlike the fallback mesh
    there's nothing to fade -- solid edges are the correct look.
    """
    pts = [(int(round(x)), int(round(y))) for x, y in points]
    unique_pts = list(dict.fromkeys(pts))  # cv2.Subdiv2D chokes on exact-duplicate points
    if len(unique_pts) < 3:
        return
    xs = [p[0] for p in unique_pts]
    ys = [p[1] for p in unique_pts]
    margin = 5
    # cv2.Subdiv2D's rect is (x, y, w, h) and every inserted point must
    # lie strictly inside it -- sized from the points themselves (not the
    # frame), so it works regardless of where the face sits in frame.
    rect = (
        min(xs) - margin,
        min(ys) - margin,
        (max(xs) - min(xs)) + margin * 2,
        (max(ys) - min(ys)) + margin * 2,
    )
    subdiv = cv2.Subdiv2D(rect)
    for p in unique_pts:
        subdiv.insert(p)

    # getTriangleList() also returns Subdiv2D's own auxiliary triangles
    # touching its bounding rect's corners -- keeping only triangles whose
    # 3 vertices are all real inserted points drops those synthetic ones.
    point_set = set(unique_pts)
    edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for t in subdiv.getTriangleList():
        verts = (
            (int(round(t[0])), int(round(t[1]))),
            (int(round(t[2])), int(round(t[3]))),
            (int(round(t[4])), int(round(t[5]))),
        )
        if all(v in point_set for v in verts):
            for a, b in ((0, 1), (1, 2), (2, 0)):
                va, vb = verts[a], verts[b]
                edges.add((va, vb) if va <= vb else (vb, va))  # dedup shared triangle edges

    line_color = tuple(int(c * 0.55) for c in color)
    for (x1, y1), (x2, y2) in edges:
        cv2.line(frame, (x1, y1), (x2, y2), line_color, 1, lineType=cv2.LINE_AA)
    for x, y in unique_pts:
        cv2.circle(frame, (x, y), 2, color, -1, lineType=cv2.LINE_AA)


def draw_dense_face_mesh(
    frame: NDArray[np.uint8],
    bbox: tuple[float, float, float, float],
    color: tuple[int, int, int],
    landmarks: NDArray[np.float32] | None = None,
) -> None:
    """The face mesh: a live Delaunay triangulation over 106 real
    per-frame landmarks (see _draw_triangulated_mesh) when that model is
    available, so the mesh traces this exact face's jaw/brow/eye/nose/lip
    contours and re-tracks them every frame. Falls back to a synthetic
    fading oval mesh (below) built from the primary detector's 5-point
    `landmarks` if the dense model couldn't be loaded, so the HUD still
    renders something.
    """
    dense_points = get_dense_landmarks(frame, bbox)
    if dense_points is not None:
        _draw_triangulated_mesh(frame, dense_points, color)
        return

    _cx, _cy, rx, _ry = _face_ellipse(bbox)
    # Denser than before (rx/7 -> rx/13): at the old spacing the lattice
    # only had a handful of rings between full-fade center and zero-fade
    # edge, so the falloff boundary landed on just a few points and read
    # as a hard-edged hexagon/diamond instead of a smooth taper -- caught
    # by rendering this over a real photo, where the facet edges were
    # obvious. More points per ring makes that boundary actually smooth.
    spacing = max(6, int(rx / 13))
    center, angle = None, 0.0
    if landmarks is not None:
        lcx, lcy, angle = _face_orientation(landmarks)
        center = (lcx, lcy)
    lattice = _fading_mesh_lattice(bbox, spacing, center=center, angle_deg=angle)

    # Drawn directly onto `frame`, not via an overlay + a FIXED global
    # cv2.addWeighted blend -- that was the actual bug in the previous
    # version: addWeighted(overlay, 0.6, frame, 0.4) darkens the frame by
    # a flat 40% at every pixel touched by ANY drawn primitive, including
    # ones whose color was already scaled down to near-(0,0,0) for a
    # faded-out point. That flat darkening, applied across the whole
    # (large) generated area, is what still read as a visible boundary.
    # Skipping near-zero-fade elements entirely, at full opacity for the
    # rest, avoids both problems: nothing darkens real frame content
    # except lines that are actually meant to be visible.
    fade_epsilon = 0.03
    for (row, col), (x, y, fade) in lattice.items():
        if fade > fade_epsilon:
            line_color = tuple(int(c * 0.4 * fade) for c in color)
            right = lattice.get((row, col + 1))
            if right is not None and right[2] > fade_epsilon:
                cv2.line(frame, (x, y), right[:2], line_color, 1, lineType=cv2.LINE_AA)
            below_cols = (col - 1, col) if row % 2 == 0 else (col, col + 1)
            for bc in below_cols:
                below = lattice.get((row + 1, bc))
                if below is not None and below[2] > fade_epsilon:
                    cv2.line(frame, (x, y), below[:2], line_color, 1, lineType=cv2.LINE_AA)
    for x, y, fade in lattice.values():
        if fade > fade_epsilon:
            dot_color = tuple(int(c * 0.4 * fade) for c in color)
            cv2.circle(frame, (x, y), 1, dot_color, -1, lineType=cv2.LINE_AA)


def _face_frame_bbox(
    bbox: tuple[float, float, float, float], frame_w: int, frame_h: int
) -> tuple[int, int, int, int]:
    """The padded (bx0, by0, bx1, by1) box framing a detected face --
    shared by draw_corner_brackets and draw_overlay's label placement so
    the labels line up with the bracket corners they're meant to sit near.
    """
    x1, y1, x2, y2 = bbox
    pad = (x2 - x1) * RING_PADDING_FRAC
    bx0, by0 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    bx1, by1 = min(frame_w, int(x2 + pad)), min(frame_h, int(y2 + pad))
    return bx0, by0, bx1, by1


def draw_corner_brackets(
    frame: NDArray[np.uint8],
    color: tuple[int, int, int],
    bbox: tuple[float, float, float, float] | None = None,
    margin: int = 24,
    length: int = 34,
) -> None:
    """Viewfinder-style corner brackets. With `bbox`, frames the detected
    face itself (padded outward), matching docs/banner.svg's scan-frame
    look applied to the actual face region rather than the whole camera
    view. Without one (e.g. the idle HUD, where there's no face to frame),
    falls back to the four corners of the frame.
    """
    h, w = frame.shape[:2]
    if bbox is not None:
        bx0, by0, bx1, by1 = _face_frame_bbox(bbox, w, h)
    else:
        bx0, by0, bx1, by1 = margin, margin, w - margin, h - margin
    corners = [
        (bx0, by0, 1, 1),
        (bx1, by0, -1, 1),
        (bx0, by1, 1, -1),
        (bx1, by1, -1, -1),
    ]
    for cx, cy, dx, dy in corners:
        cv2.line(frame, (cx, cy), (cx, cy + dy * length), color, 2, lineType=cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx + dx * length, cy), color, 2, lineType=cv2.LINE_AA)


_PANEL_FONT = cv2.FONT_HERSHEY_PLAIN  # closest built-in cv2 font to a monospace readout look

# Colon-labeled format matches a reference "face scan" readout style, but
# deliberately doesn't include that reference's GENDER/AGE/ETHNICITY
# fields -- this system doesn't do demographic classification at all, so
# those would be fabricated data, not a real capability being reported.
# Every field here is computed live (face count, threshold, position,
# time), not a fixed architecture-name list.


def draw_score_bar(
    frame: NDArray[np.uint8],
    origin: tuple[int, int],
    width: int,
    label: str,
    value: float,
    color: tuple[int, int, int],
) -> None:
    """A labeled fill bar driven by a REAL value (0-1) -- e.g. the actual
    match score or liveness score for this frame, not a decorative
    placeholder animation.
    """
    x, y = origin
    height = 6
    cv2.rectangle(frame, (x, y), (x + width, y + height), (70, 70, 70), 1, cv2.LINE_AA)
    fill_w = int(width * max(0.0, min(1.0, value)))
    if fill_w > 0:
        cv2.rectangle(frame, (x, y), (x + fill_w, y + height), color, -1, lineType=cv2.LINE_AA)
    cv2.putText(frame, f"{label}: {value:.2f}", (x, y - 6), _PANEL_FONT, 0.8, color, 1, cv2.LINE_AA)


def draw_dot_row(
    frame: NDArray[np.uint8], origin: tuple[int, int], count: int, filled: int, color: tuple[int, int, int]
) -> None:
    """A row of dots, `filled` of `count` lit -- driven by a real
    quantity (see draw_data_panel: rounded match score), not a fixed
    decorative pattern.
    """
    x, y = origin
    for i in range(count):
        cx = x + i * 14
        if i < filled:
            cv2.circle(frame, (cx, y), 4, color, -1, lineType=cv2.LINE_AA)
        else:
            cv2.circle(frame, (cx, y), 4, color, 1, lineType=cv2.LINE_AA)


def _data_panel_rect(
    frame: NDArray[np.uint8], settings: Settings, face: FaceResult, num_faces: int
) -> tuple[int, int, int, int]:
    """Returns (x0, y0, panel_w, panel_h) for the data readout panel --
    factored out of draw_data_panel so draw_welcome_panel can anchor
    itself directly below this panel (same side) instead of recomputing
    or guessing its size.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, _y2 = _face_frame_bbox(face.bbox, w, h)
    scale = max(0.7, min(1.0, w / 960))
    line_h = int(20 * scale)
    pad = int(12 * scale)
    extras_h = int(56 * scale)
    fx1, fy1, fx2, fy2 = face.bbox
    pos_x, pos_y = int((fx1 + fx2) / 2), int((fy1 + fy2) / 2)
    face_word = "FACE" if num_faces == 1 else "FACES"
    lines = (
        f"NO:         {num_faces} {face_word}",
        f"THRESHOLD:  {settings.match_threshold:.4f}",
        f"POS (X/Y):  {pos_x} / {pos_y}",
        f"TIME:       {time.strftime('%H:%M:%S')}",
    )
    text_w = max(cv2.getTextSize(line, _PANEL_FONT, scale, 1)[0][0] for line in lines)
    panel_w = max(text_w + pad * 2, int(150 * scale))
    panel_h = pad + line_h * len(lines) + extras_h

    margin = 24
    if x2 + margin + panel_w <= w:
        x0 = int(x2 + margin)
    else:
        x0 = max(8, int(x1 - margin - panel_w))
    y0 = max(8, min(int(y1), h - panel_h - 8))
    return x0, y0, panel_w, panel_h


def draw_data_panel(
    frame: NDArray[np.uint8], settings: Settings, face: FaceResult, num_faces: int
) -> None:
    """Technical readout panel positioned beside the detected face -- the
    actual configured match threshold, this frame's real detected-face
    count/position/time, and a match-score fill bar and dot row -- not
    the fabricated demographic-style fields a generic stock "face scan"
    graphic would show. Placed to the right of the face by default (same
    side as draw_welcome_panel), flipped to the left if there isn't room
    on the right at the frame's actual width.
    """
    w = frame.shape[1]
    scale = max(0.7, min(1.0, w / 960))
    pad = int(12 * scale)
    x0, y0, panel_w, panel_h = _data_panel_rect(frame, settings, face, num_faces)
    line_h = int(20 * scale)
    fx1, fy1, fx2, fy2 = face.bbox
    pos_x, pos_y = int((fx1 + fx2) / 2), int((fy1 + fy2) / 2)
    face_word = "FACE" if num_faces == 1 else "FACES"
    lines = (
        f"NO:         {num_faces} {face_word}",
        f"THRESHOLD:  {settings.match_threshold:.4f}",
        f"POS (X/Y):  {pos_x} / {pos_y}",
        f"TIME:       {time.strftime('%H:%M:%S')}",
    )

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (25, 22, 18), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, dst=frame)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), COLOR_SCANNING, 1, cv2.LINE_AA)

    y = y0 + pad + int(14 * scale)
    for line in lines:
        cv2.putText(frame, line, (x0 + pad, y), _PANEL_FONT, scale, COLOR_SCANNING_BRIGHT, 1, cv2.LINE_AA)
        y += line_h

    y += int(12 * scale)
    draw_score_bar(frame, (x0 + pad, y), panel_w - pad * 2, "MATCH", face.score, COLOR_SCANNING_BRIGHT)
    y += int(26 * scale)
    filled_dots = round(max(0.0, min(1.0, face.score)) * 10)
    draw_dot_row(frame, (x0 + pad + 4, y), 10, filled_dots, COLOR_SCANNING_BRIGHT)


def draw_checkmark(
    frame: NDArray[np.uint8], center: tuple[int, int], size: int, color: tuple[int, int, int]
) -> None:
    cx, cy = center
    pts = np.array(
        [
            [cx - size, cy],
            [cx - int(size * 0.3), cy + int(size * 0.6)],
            [cx + size, cy - int(size * 0.7)],
        ],
        dtype=np.int32,
    )
    cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=4, lineType=cv2.LINE_AA)


_OUTLINE_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1))


def _draw_label(
    frame: NDArray[np.uint8],
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 0.6,
) -> None:
    # 8-directional 1px-offset outline, not thickness=4 on a single draw --
    # cv2's Hershey-font stroke widening duplicates closed-loop glyphs (e.g.
    # trailing "e") into a phantom second glyph at thickness>=2, reproducible
    # at any origin/background (caught by rendering onto a real photo before
    # shipping this). Offset stamping gives the same dark-outline contrast
    # without touching glyph stroke width.
    ox, oy = origin
    for dx, dy in _OUTLINE_OFFSETS:
        cv2.putText(frame, text, (ox + dx, oy + dy), FONT, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, text, origin, FONT, scale, color, 1, cv2.LINE_AA)


def draw_overlay(frame: NDArray[np.uint8], faces: list[FaceResult], t: float, settings: Settings) -> None:
    for face in faces:
        # NOT face.decision -- that reflects the separate, still-unvalidated
        # match_threshold placeholder (accepts almost anything) and would
        # show/log a stranger's face as "granted". This is the real,
        # strict owner-only gate -- see app/pipeline/policy.py.
        decision = effective_decision(face, settings)
        granted = decision == "granted"
        color = COLOR_GRANTED if granted else COLOR_DENIED

        draw_corner_brackets(frame, COLOR_SCANNING, bbox=face.bbox)
        draw_dense_face_mesh(frame, face.bbox, color, landmarks=face.landmarks)
        draw_landmark_points(frame, face.landmarks, color)
        draw_data_panel(frame, settings, face, len(faces))
        if granted:
            _bx, _by, _rx, ry = _face_ellipse(face.bbox)
            cx, cy, _angle = _face_orientation(face.landmarks)
            draw_checkmark(frame, (int(cx), int(cy) - ry - 22), 12, COLOR_GRANTED)

        # Pinned to the bottom-left of the frame, not near the face -- a
        # persistent status readout rather than something that moves
        # around with the reticle. Bottom rather than top: the data panel
        # (drawn just above) can start high enough in frame to collide
        # with a top-pinned label depending on where the face actually is.
        h = frame.shape[0]
        name = face.matched_name or "Unknown"
        status = "Verified" if granted else "Access denied -- not in system"
        if not face.is_live:
            status = "Liveness check failed"
        label = f"{name} -- {status}" if granted else status
        _draw_label(frame, label, (20, h - 34), COLOR_TEXT_PRIMARY, 0.6)
        _draw_label(frame, f"match {face.score:.2f}", (20, h - 14), COLOR_TEXT_SECONDARY, 0.45)


def draw_idle_hud(frame: NDArray[np.uint8]) -> None:
    draw_corner_brackets(frame, COLOR_SCANNING)
    _draw_label(frame, "Idle -- close and reopen the laptop to re-arm", (20, 34), COLOR_TEXT_SECONDARY, 0.6)


def draw_challenge_hint(frame: NDArray[np.uint8], face: FaceResult, progress: float) -> None:
    # `progress` is unused now that the circular progress ring is
    # removed -- kept as a parameter so callers (live_loop.py,
    # welcome_once.py) don't need to change; see draw_scanning_hint too.
    del progress
    draw_dense_face_mesh(frame, face.bbox, COLOR_SCANNING, landmarks=face.landmarks)
    draw_landmark_points(frame, face.landmarks, COLOR_SCANNING)


def draw_scanning_hint(frame: NDArray[np.uint8], face: FaceResult, progress: float) -> None:
    """Same visual treatment as draw_challenge_hint, but for ANY face
    before its owner/denied decision is final -- gives every face the
    same visible "fully scanning" moment live_loop.py already gave the
    owner, instead of an unrecognized face instantly flashing red with no
    scan step at all.
    """
    del progress
    x1, y1, _x2, _y2 = (int(v) for v in face.bbox)
    draw_dense_face_mesh(frame, face.bbox, COLOR_SCANNING, landmarks=face.landmarks)
    draw_landmark_points(frame, face.landmarks, COLOR_SCANNING)
    _draw_label(frame, "Scanning...", (x1, max(20, y1 - 14)), COLOR_SCANNING_BRIGHT, 0.55)


def _text_width(text: str, scale: float) -> int:
    # +2 covers the 1px outline stamped on each side by _draw_label.
    (w, _h), _baseline = cv2.getTextSize(text, FONT, scale, 1)
    return w + 2


def draw_welcome_panel(
    frame: NDArray[np.uint8],
    face: FaceResult,
    profile: dict[str, Any],
    message: str,
    settings: Settings,
    num_faces: int,
) -> None:
    h, w = frame.shape[:2]
    lines = wrap_text(message, max_chars=28)
    extra_lines = [f"{k}: {v}" for k, v in profile.items() if k != "birthday"]

    # Size the panel to the actual widest rendered line, not a guessed
    # constant -- a fixed width overflowed real messages past the border
    # (caught by rendering this onto a real photo before shipping it).
    widest_line = max((_text_width(line, 0.62) for line in lines), default=0)
    widest_extra = max((_text_width(line, 0.52) for line in extra_lines), default=0)
    panel_w = max(widest_line, widest_extra) + 24
    panel_h = 20 + len(lines) * 30 + len(extra_lines) * 26 + 16

    # Anchored below the data readout panel, on the same side (right of
    # the face by default) -- previously this sat beside the face at the
    # same height as the data panel and overlapped/blocked it. Stacking
    # them (data panel on top, welcome panel below) keeps both visible
    # and keeps the welcome panel on the right side as intended.
    data_x0, data_y0, _data_w, data_h = _data_panel_rect(frame, settings, face, num_faces)
    panel_x = max(8, min(data_x0, w - panel_w - 8))
    panel_y0 = max(10, min(data_y0 + data_h + 16, h - panel_h - 18))

    # semi-transparent rounded-feeling card behind the text -- a plain
    # rectangle with a blended alpha reads far cleaner on a live camera
    # feed than text floating directly on the frame.
    top_left = (panel_x - 16, panel_y0 - 10)
    bottom_right = (panel_x + panel_w, panel_y0 + panel_h)

    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, dst=frame)
    cv2.rectangle(frame, top_left, bottom_right, COLOR_GRANTED, 1, cv2.LINE_AA)

    line_y = panel_y0 + 22
    for line in lines:
        _draw_label(frame, line, (panel_x, line_y), COLOR_GRANTED, 0.62)
        line_y += 30

    for line in extra_lines:
        line_y += 26
        _draw_label(frame, line, (panel_x, line_y), COLOR_TEXT_PRIMARY, 0.52)


def wrap_text(text: str, max_chars: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > max_chars and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines
