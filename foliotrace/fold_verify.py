"""Fold planning and folded-state colour-point checks."""

import numpy as np

from .colour import inspect_point
from .folding import fold_plan, folded_pixel_origin, parse_creases, parse_sites
from .values import InputError, integer, rounded, value_range


def grid_geometry(width, panel_count, panel_width, margin_x=None):
    """The strip grid starts at the fixture's left margin and spans the panels."""
    panel_width = int(round(panel_width))
    if margin_x is None:
        margin_x = max(0, (width - panel_width * panel_count) // 2)
    margin_x = int(round(margin_x))
    if margin_x + panel_width * panel_count > width:
        raise InputError("The panel grid and left margin do not fit the photograph width.")
    return panel_width, margin_x


def folded_panel_bounds(position, panel_width, margin_x, width):
    left = margin_x + int(round(position * panel_width))
    right = margin_x + int(round((position + 1) * panel_width))
    return left, min(width, right)


def site_pixel(origin, frame_shape, panel_width, margin_x):
    height, width = frame_shape
    left, right = folded_panel_bounds(origin["folded_panel_position"], panel_width, margin_x, width)
    if right <= left:
        raise InputError("The folded panel has no measurable width on this grid.")
    x = int(round(left + origin.get("within_panel_x", 0.5) * (right - left - 1)))
    y = int(round(origin.get("across_sheet_y", 0.5) * (height - 1)))
    return min(max(x, 0), width - 1), min(max(y, 0), height - 1)


def within_tolerance(observed, expected, tolerance):
    return all(abs(o - e) <= t for o, e, t in zip(observed, expected, tolerance, strict=True))


def channel_departures(observed, expected):
    return [int(o - e) for o, e in zip(observed, expected, strict=True)]


def verify_fold_colours(plan, reflected_frame, params):
    """Sample the same-grid reflected photo at each folded inspection origin."""
    if reflected_frame.metadata.light_mode not in ("reflected", "raking"):
        raise InputError("Choose the reflected or raking-light photograph taken after folding.")
    panel_width_raw = value_range(params.get("panel_width_px"), "Panel width in pixels", 1, 100000)
    radius = integer(params.get("aperture_radius", 2), "Colour sampling radius", 0, 30)
    height, width = reflected_frame.shape
    panel_width, margin_x = grid_geometry(width, plan["panel_count"], panel_width_raw, params.get("margin_x_px"))
    rows = []
    match_mask = np.zeros(reflected_frame.shape, dtype=bool)
    mismatch_mask = np.zeros(reflected_frame.shape, dtype=bool)
    pending_mask = np.zeros(reflected_frame.shape, dtype=bool)
    exposed_mask = np.zeros(reflected_frame.shape, dtype=bool)

    def mark_disk(mask, x, y):
        height, width = reflected_frame.shape
        rows, cols = np.ogrid[max(0, y - radius):min(height, y + radius + 1),
                              max(0, x - radius):min(width, x + radius + 1)]
        disk = (rows - y) ** 2 + (cols - x) ** 2 <= radius ** 2
        mask[max(0, y - radius):min(height, y + radius + 1),
             max(0, x - radius):min(width, x + radius + 1)] |= disk

    for site in plan["sites"]:
        origin = folded_pixel_origin(plan, site)
        x, y = site_pixel(origin, reflected_frame.shape, panel_width, margin_x)
        reading = inspect_point(reflected_frame, x, y, radius)
        base = {
            "site": site["name"], "panel": site["panel"], "marked_face": site["face"],
            "folded_position": [x, y], "stack_depth": origin["stack_depth"],
            "accessible_from_above": bool(site["accessible"]),
            "expected_rgb": site["colour"], "tolerance": site["tolerance"],
        }
        if not site["accessible"]:
            mark_disk(pending_mask, x, y)
            rows.append({**base, "status": "pending",
                         "reason": site["reason"], "observed_rgb": None, "channel_departure": None})
            continue
        mark_disk(exposed_mask, x, y)
        if reading["median_rgb"] is None or reading["valid"] == 0:
            mark_disk(pending_mask, x, y)
            rows.append({**base, "status": "pending",
                         "reason": "The promised origin is not supported by a measured pixel in this photograph.",
                         "observed_rgb": None, "channel_departure": None})
            continue
        observed = [int(round(channel)) for channel in reading["median_rgb"]]
        if site["colour"] is None:
            mark_disk(pending_mask, x, y)
            rows.append({**base, "status": "pending",
                         "reason": "No reference RGB was provided for this exposed site.",
                         "observed_rgb": observed, "channel_departure": None})
            continue
        departure = channel_departures(observed, site["colour"])
        fits = within_tolerance(observed, site["colour"], site["tolerance"])
        mark_disk(match_mask if fits else mismatch_mask, x, y)
        rows.append({
            **base, "status": "match" if fits else "mismatch",
            "observed_rgb": observed, "channel_departure": departure,
            "reason": "Observed RGB lies within the per-channel tolerance." if fits else
                      "Observed RGB leaves the per-channel tolerance at this folded table position.",
        })
    counts = {status: sum(row["status"] == status for row in rows) for status in ("match", "mismatch", "pending")}
    promises = [row for row in rows if row["accessible_from_above"]]
    covered = [row for row in rows if not row["accessible_from_above"]]
    promised_kept = all(row["status"] == "match" for row in promises) and bool(promises)
    decision = {
        "usable": bool(promised_kept),
        "reason": "Every exposed inspection origin matches its reference RGB within tolerance."
        if promised_kept else
        "A promised exposed site is missing or outside tolerance; reopen or retake before verification.",
    }
    report = {
        "title": "Folded colour-point verification",
        "statistics": {"sites": len(rows), **counts,
                       "exposed_sites": len(promises),
                       "covered_sites": len(covered),
                       "covered_pending": [row["site"] for row in covered]},
        "sites": rows, "decision": decision,
        "legend": "Same-grid reflected-light readings taken at the true exposed origin of each folded site.",
    }
    main = np.zeros(reflected_frame.shape, dtype=float)
    support = exposed_mask | pending_mask
    main[match_mask] = 1.0
    main[mismatch_mask] = -1.0
    main[pending_mask] = 0.5
    arrays = {
        "main": np.where(support, main, np.nan), "support": support,
        "fold_match": match_mask, "fold_mismatch": mismatch_mask,
        "fold_pending": pending_mask, "fold_exposed": exposed_mask,
    }
    return report, arrays


def fold_planning(frame, params):
    """Operation handler: build the complete fold sequence on the flat sheet."""
    panel_count = integer(params.get("panel_count"), "Panel count", 2, 40)
    creases = parse_creases(params.get("creases"), panel_count)
    sites = parse_sites(params.get("sites", []))
    height, width = frame.shape
    default_width = (width - 2) / panel_count
    panel_width, margin_x = grid_geometry(
        width, panel_count,
        value_range(params.get("panel_width_px", default_width), "Panel width in pixels", 1, width),
        params.get("margin_x_px"))
    plan = fold_plan([{"id": c["id"], "position": c["boundary"], "mark": c["mark"]} for c in creases], sites)
    top_mask = np.zeros(frame.shape, dtype=bool)
    path_mask = np.zeros(frame.shape, dtype=bool)
    site_mask = np.zeros(frame.shape, dtype=bool)
    covered_mask = np.zeros(frame.shape, dtype=bool)
    layer_plane = np.full(frame.shape, np.nan)
    if plan["feasible"]:
        final_position = plan["final_stack"]["position"]
        left, right = folded_panel_bounds(final_position, panel_width, margin_x, width)
        top_mask[:, left:right] = True
        for crease in creases:
            column = margin_x + crease["boundary"] * panel_width
            if 0 <= column < width:
                path_mask[:, max(0, column - 1):min(width, column + 2)] = True
        for site in plan["sites"]:
            origin = folded_pixel_origin(plan, site)
            x, y = site_pixel(origin, frame.shape, panel_width, margin_x)
            site_mask[y, x] = True
            if not site["accessible"]:
                covered_mask[y, x] = True
        for panel in range(plan["panel_count"]):
            p_left, p_right = folded_panel_bounds(panel, panel_width, margin_x, width)
            layer_plane[:, p_left:p_right] = panel + 1
    support = top_mask | path_mask | site_mask
    main = np.where(support, np.nan_to_num(layer_plane, nan=0.0), np.nan)
    plan_report = {
        "title": "Fold reconstruction plan",
        "statistics": plan["statistics"],
        "decision": plan["decision"],
        "steps": plan["steps"], "sites": plan["sites"],
        "final_stack": plan.get("final_stack"),
        "exposed_sites": plan.get("exposed_sites", []),
        "covered_sites": plan.get("covered_sites", []),
        "creases": plan["creases"], "panel_count": plan["panel_count"],
        "panel_width_px": rounded(panel_width, 4), "margin_x": margin_x,
        "legend": "Only confirmed pre-creased lines are folded; the sequence ends when every crease is consumed.",
    }
    arrays = {
        "main": main, "support": support, "fold_path": path_mask,
        "fold_top": top_mask, "fold_sites": site_mask, "fold_covered": covered_mask,
    }
    return plan_report, arrays


def fold_colour_check(first, second, params):
    """Operation handler: verify exposed colour points on the folded reflected view."""
    if first.metadata.light_mode != "transmitted":
        raise InputError("Choose the flat transmitted-light view as the fold reference.")
    if second.metadata.light_mode not in ("reflected", "raking"):
        raise InputError("Choose the reflected or raking photograph taken after folding.")
    if first.shape != second.shape or abs(first.metadata.mm_per_pixel / second.metadata.mm_per_pixel - 1) > 0.005:
        raise InputError("Use the same original grid and scale for the flat and folded photographs.")
    panel_count = integer(params.get("panel_count"), "Panel count", 2, 40)
    creases = parse_creases(params.get("creases"), panel_count)
    sites = parse_sites(params.get("sites", []))
    plan = fold_plan([{"id": c["id"], "position": c["boundary"], "mark": c["mark"]} for c in creases], sites)
    if not plan["feasible"]:
        raise InputError("Save a complete fold plan before checking folded colour points.")
    default_width = (first.shape[1] - 2) / plan["panel_count"]
    panel_width = value_range(params.get("panel_width_px", default_width),
                              "Panel width in pixels", 1, first.shape[1])
    return verify_fold_colours(plan, second, {**params, "panel_width_px": panel_width})
