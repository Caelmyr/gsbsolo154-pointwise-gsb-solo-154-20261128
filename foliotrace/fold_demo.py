"""Synthetic four-panel pre-creased fold exercise with visible colour points.

The strip is deliberately procedural so every geometric and optical claim can
be reproduced.  Panels are equal width, the three bright vertical lines are the
only pre-creased lines, and the folded reflected view shows exactly the single
top layer that the fold planner predicts.
"""

from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .colour import linear_to_srgb
from .frame import Frame, Scene
from .folding import fold_plan

FOLD_SOURCE = "foliotrace-fold-exercise-v1"
FOLD_LABEL = "Fold strip FT-F1 · Pre-creased four-panel exercise"
PANEL_COUNT = 4
PANEL_WIDTH = 64
MARGIN_X = 16
MARGIN_TOP = 18
MARGIN_BOTTOM = 26
WIDTH = MARGIN_X * 2 + PANEL_WIDTH * PANEL_COUNT
HEIGHT = 132

# Reference colours entered by the user (display RGB).
SITE_A_REFERENCE = [198, 72, 64]
SITE_B_REFERENCE = [62, 118, 176]
# The folded reflected view deliberately records the wrong colour at site A.
SITE_A_PHOTOGRAPHED = [112, 150, 96]
PAPER = (0.47, 0.42, 0.34)
CREASE_RGB = (232, 226, 202)

CREASE_MARKS = [
    {"id": "c1", "boundary": 1, "mark": "valley"},
    {"id": "c2", "boundary": 2, "mark": "mountain"},
    {"id": "c3", "boundary": 3, "mark": "valley"},
]
INSPECTION_SITES = [
    # This verso site ends on the top layer whose verso faces upward: exposed after folding.
    {"name": "face-alpha", "panel": 3, "face": "verso", "x": 0.5, "y": 0.42,
     "expected_rgb": SITE_A_REFERENCE, "tolerance": [18, 18, 18]},
    # This recto site ends at the bottom of the finished stack: covered, needs a clamp reopen.
    {"name": "face-beta", "panel": 0, "face": "recto", "x": 0.5, "y": 0.62,
     "expected_rgb": SITE_B_REFERENCE, "tolerance": [18, 18, 18]},
]


def exercise_plan():
    return fold_plan(CREASE_MARKS, INSPECTION_SITES)


def panel_bounds(panel):
    left = MARGIN_X + panel * PANEL_WIDTH
    return left, left + PANEL_WIDTH


def crease_column(boundary):
    return MARGIN_X + boundary * PANEL_WIDTH


def site_origin(site):
    left, right = panel_bounds(site["panel"])
    x = int(round(left + site["x"] * (right - left - 1)))
    y = int(round(MARGIN_TOP + site["y"] * (HEIGHT - MARGIN_TOP - MARGIN_BOTTOM - 1)))
    return x, y


def _paper_field(rng):
    y, x = np.indices((HEIGHT, WIDTH))
    grain = 0.012 * rng.normal(size=(HEIGHT, WIDTH)) + 0.010 * np.sin(x * 0.21 + y * 0.11)
    field = np.zeros((HEIGHT, WIDTH, 3), dtype=float)
    field[:] = np.array(PAPER) + grain[..., None]
    # Laid lines across the strip.
    field += (0.028 * np.exp(-(((y % 7) - 3) / 0.8) ** 2))[..., None]
    return field


def _paint_dot(draw, x, y, colour, radius=4):
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=tuple(colour), outline=(38, 34, 28))


def _draw_support(draw):
    # Coordinate fixture ruler along the lower edge and side rails.
    for column in range(MARGIN_X, MARGIN_X + PANEL_WIDTH * PANEL_COUNT + 1, 8):
        draw.line((column, HEIGHT - 18, column, HEIGHT - 13), fill=(150, 156, 142))
    draw.line((MARGIN_X, HEIGHT - 10, WIDTH - MARGIN_X, HEIGHT - 10), fill=(132, 144, 136))
    draw.line((MARGIN_X - 6, MARGIN_TOP, MARGIN_X - 6, HEIGHT - MARGIN_BOTTOM), fill=(120, 132, 124))


def _draw_creases(draw, bright=CREASE_RGB):
    for crease in CREASE_MARKS:
        column = crease_column(crease["boundary"])
        draw.line((column, MARGIN_TOP - 4, column, HEIGHT - MARGIN_BOTTOM + 4), fill=bright, width=2)


def flat_transmitted(index, rng):
    field = _paper_field(rng)
    image = Image.fromarray(linear_to_srgb(field))
    draw = ImageDraw.Draw(image)
    _draw_support(draw)
    _draw_creases(draw)
    for site, colour in zip(INSPECTION_SITES, (SITE_A_REFERENCE, SITE_B_REFERENCE)):
        x, y = site_origin(site)
        _paint_dot(draw, x, y, colour)
    draw.text((MARGIN_X, 4), f"FT-F1 FLAT TRANSMITTED {index}", fill=(176, 184, 168))
    return np.asarray(image)


def flat_reflected(rng):
    field = _paper_field(rng) * 0.92
    image = Image.fromarray(linear_to_srgb(field))
    draw = ImageDraw.Draw(image)
    _draw_support(draw)
    # Reflected view keeps the same grid; creases are visible but subtler.
    _draw_creases(draw, bright=(196, 188, 166))
    for site, colour in zip(INSPECTION_SITES, (SITE_A_REFERENCE, SITE_B_REFERENCE)):
        x, y = site_origin(site)
        _paint_dot(draw, x, y, colour)
    draw.text((MARGIN_X, 4), "FT-F1 FLAT REFLECTED", fill=(150, 146, 132))
    return np.asarray(image)


def folded_reflected(plan, rng):
    """Render only the top layer after folding, placed at the final stack panel."""
    field = _paper_field(rng) * 0.9
    image = Image.fromarray(linear_to_srgb(field))
    draw = ImageDraw.Draw(image)
    top_panel = plan["final_stack"]["panels_bottom_to_top"][-1]
    face_up = plan["final_stack"]["face_up_bottom_to_top"][-1]
    target_left, target_right = panel_bounds(plan["final_stack"]["position"])
    source_left, source_right = panel_bounds(top_panel)
    # Blank the whole strip, then repaint only the folded footprint.
    draw.rectangle((0, 0, WIDTH - 1, HEIGHT - 1), fill=(48, 52, 56))
    draw.rectangle((target_left, MARGIN_TOP, target_right - 1, HEIGHT - MARGIN_BOTTOM),
                   fill=tuple(int(round(c * 255)) for c in PAPER))
    for column in range(target_left, target_right, 8):
        draw.line((column, HEIGHT - 18, column, HEIGHT - 13), fill=(150, 156, 142))
    # Only the top layer's recto-facing sites can be photographed from above.
    for site in INSPECTION_SITES:
        if site["panel"] != top_panel:
            continue
        origin = site_origin(site)
        local_x = origin[0] - source_left
        if face_up == "verso":
            local_x = (source_right - source_left - 1) - local_x
        x = target_left + local_x
        colour = SITE_A_PHOTOGRAPHED if site["name"] == "face-alpha" else SITE_B_REFERENCE
        _paint_dot(draw, x, origin[1], colour)
    draw.text((MARGIN_X, 4), "FT-F1 FOLDED REFLECTED (TOP LAYER ONLY)", fill=(196, 200, 190))
    return np.asarray(image)


def fold_frames():
    started = datetime(2026, 11, 24, 9, 0, tzinfo=timezone.utc)
    rng = np.random.default_rng(9417)
    plan = exercise_plan()
    views = [
        ("FT-F1 · Flat transmitted paper", "transmitted", flat_transmitted(1, rng)),
        ("FT-F1 · Flat reflected surface", "reflected", flat_reflected(rng)),
        ("FT-F1 · Folded reflected surface", "reflected", folded_reflected(plan, rng)),
        ("FT-F1 · Folded raking surface", "raking", folded_reflected(plan, rng)),
    ]
    frames = []
    for index, (name, light_mode, rgb) in enumerate(views):
        support = np.ones((HEIGHT, WIDTH), dtype=bool)
        metadata = Scene.read({
            "name": name, "captured_at": (started + timedelta(minutes=6 * index)).isoformat(),
            "instrument": "Synthetic fold documentation camera", "orientation": "upright",
            "light_mode": light_mode, "paper_kind": "laid", "page_face": "recto",
            "mm_per_pixel": 0.25,
            "notes": "Procedural fold exercise. Bright vertical lines are the only confirmed pre-creases.",
        }, synthetic=True)
        frames.append(Frame(rgb, support, metadata))
    return frames
