"""Transmission evidence for watermark candidates seen in a saved watermark window."""

import numpy as np
from scipy.ndimage import label

from .chains import transmitted
from .cover import area_mm2, share
from .colour import local_average
from .marks import watermark
from .spatial import read_polygon
from .store import MissingRecord
from .values import InputError, integer, rounded, value_range


PREFERENCES = ("extent", "evidence")


def _same_grid(first, second):
    if second.metadata.light_mode != "transmitted":
        raise InputError("Choose a transmitted-light repeat photograph for the second view.")
    if first.shape != second.shape or abs(first.metadata.mm_per_pixel / second.metadata.mm_per_pixel - 1) > 0.005:
        raise InputError("Use a repeat photograph already on the same original scale and grid.")


def _load_watermark(store, workspace_id, params):
    identifier = params.get("watermark_result")
    if not isinstance(identifier, str) or not identifier:
        raise InputError("Choose the saved watermark window finding that already detected the candidates.")
    try:
        finding = store.find_result(identifier)
    except MissingRecord as exc:
        raise InputError("The saved watermark window finding no longer exists.") from exc
    if finding.workspace_id != workspace_id or finding.operation != "watermark":
        raise InputError("Choose a watermark window finding saved in this survey.")
    return finding


def _load_transmission(store, workspace_id, params):
    identifier = params.get("transmission_result")
    if not isinstance(identifier, str) or not identifier:
        raise InputError("Choose the saved paper transmission index finding with the blank paper reference.")
    try:
        finding = store.find_result(identifier)
    except MissingRecord as exc:
        raise InputError("The saved paper transmission index finding no longer exists.") from exc
    if finding.workspace_id != workspace_id or finding.operation != "sheet-transmission":
        raise InputError("Choose a paper transmission index finding saved in this survey.")
    if "blank_reference" not in finding.params:
        raise InputError("The saved paper transmission index has no blank paper reference polygon.")
    return finding


def _candidate_masks(frame, finding, smallest):
    # Recompute the exact watermark window from the saved finding's original parameters.
    options = dict(finding.params)
    options["minimum_pixels"] = smallest
    report, _ = watermark(frame, options)
    rows = sorted(
        (row for row in report["marks"] if row["samples"] >= smallest),
        key=lambda row: (-row["samples"], row["patch"]),
    )
    if len(rows) < 2:
        raise InputError(
            f"The saved watermark window must contain at least two candidates above {smallest} pixels; "
            f"it currently presents {len(rows)}."
        )
    # The two largest detected regions are the two watermark candidates carried into this check.
    rows = rows[:2]
    # Rebuild the eligible component masks directly from the watermark rule so each candidate keeps its own region.
    light, original = transmitted(frame)
    _, zone = read_polygon(options.get("points"), frame.shape)
    diameter = value_range(options.get("reference_radius", 9), "Nearby paper reference radius", 1, 35)
    threshold = value_range(options.get("minimum_mark_contrast", 0.10), "Contrast against nearby paper", 0.005, 0.9)
    background, stable = local_average(light, original, diameter, 0.9)
    visible = zone & original & stable
    relief = light - background
    mapped, component_count = label(visible & (relief >= threshold))
    sizes = np.bincount(mapped.ravel(), minlength=component_count + 1)
    masks = []
    for row in rows:
        patch = integer(row["patch"], "Watermark component label", 1, component_count)
        if sizes[patch] < smallest:
            raise InputError("The saved watermark candidates no longer reproduce from the original frame.")
        masks.append(mapped == patch)
    return rows, masks


def _contour_evidence(candidate, valid):
    """Contour pixels with a neighbour outside the watermark region, kept only when all four neighbours are shot."""
    up = np.zeros_like(candidate)
    down = np.zeros_like(candidate)
    left = np.zeros_like(candidate)
    right = np.zeros_like(candidate)
    up[1:, :] = candidate[:-1, :]
    down[:-1, :] = candidate[1:, :]
    left[:, 1:] = candidate[:, :-1]
    right[:, :-1] = candidate[:, 1:]
    touches_outside = candidate & ~(up & down & left & right)
    four_native = np.zeros_like(valid)
    four_native[1:-1, 1:-1] = (
        valid[1:-1, 2:] & valid[1:-1, :-2] & valid[2:, 1:-1] & valid[:-2, 1:-1]
    )
    evidenced = touches_outside & four_native
    return touches_outside, evidenced


def watermark_transmission(store, workspace_id, first, second, params):
    _same_grid(first, second)
    watermark_finding = _load_watermark(store, workspace_id, params)
    transmission_finding = _load_transmission(store, workspace_id, params)
    smallest = integer(params.get("minimum_pixels", 100), "Smallest retained watermark candidate", 2, 50000)
    contour_floor = value_range(
        params.get("minimum_contour_evidence", 0.85), "Minimum contour paper-evidence share", 0.0, 1.0
    )
    transmission_floor = value_range(
        params.get("minimum_transmission_share", 0.75), "Minimum transmitted-evidence share", 0.0, 1.0
    )
    relative_threshold = value_range(
        params.get("transmission_threshold", 1.05), "Relative transmission threshold", 0.05, 8.0
    )
    preference = params.get("candidate_preference", "extent")
    if preference not in PREFERENCES:
        raise InputError("Candidate preference must be 'extent' (keep more watermark) or 'evidence' (stronger contour proof).")

    rows, masks = _candidate_masks(first, watermark_finding, smallest)
    candidates = []
    for row, mask in zip(rows, masks, strict=True):
        contour, evidenced = _contour_evidence(mask, first.valid)
        contour_total = int(contour.sum())
        evidenced_total = int(evidenced.sum())
        contour_share = share(evidenced_total, contour_total)
        candidates.append(
            {
                "patch": int(row["patch"]),
                "watermark_pixels": int(mask.sum()),
                "area_mm2": rounded(area_mm2(mask.sum(), first.metadata.mm_per_pixel), 6),
                "bounds": [int(v) for v in row["bounds"]],
                "contour_pixels": contour_total,
                "paper_backed_contour_pixels": evidenced_total,
                "contour_evidence_share": contour_share,
                "contour_qualified": bool(contour_share is not None and contour_share >= contour_floor),
                "mask": mask,
                "evidenced": evidenced,
            }
        )
    qualified = [item for item in candidates if item["contour_qualified"]]
    if len(qualified) != 2:
        raise InputError(
            "Both detected watermark candidates must meet the contour paper-evidence floor; "
            f"{len(qualified)} of 2 qualify. Lower the floor or inspect the original window."
        )

    if preference == "extent":
        chosen = max(qualified, key=lambda item: (item["watermark_pixels"], item["contour_evidence_share"]))
        preference_label = "Keeps the larger watermark preimage."
    else:
        chosen = max(qualified, key=lambda item: (item["contour_evidence_share"], item["watermark_pixels"]))
        preference_label = "Keeps the candidate with stronger native contour proof."

    outer = chosen["mask"]
    # Ordinary relative transmission on the same-grid repeat, reusing the archived blank paper reference.
    repeat_light, repeat_valid = transmitted(second)
    _, reference_zone = read_polygon(transmission_finding.params.get("blank_reference"), second.shape)
    in_reference = repeat_valid & reference_zone
    if int(in_reference.sum()) < 8:
        raise InputError("The archived blank paper reference needs eight measured pixels in the repeat photograph.")
    reference_light = float(np.median(repeat_light[in_reference]))
    if reference_light <= 0.008:
        raise InputError("The archived blank reference is too dark in the repeat for a transmission ratio.")
    ratio = repeat_light / reference_light

    outer_original = int(outer.sum())
    measured_repeat = outer & repeat_valid
    bright = measured_repeat & (ratio >= relative_threshold)
    measured_total = int(measured_repeat.sum())
    unmeasured_total = outer_original - measured_total
    bright_total = int(bright.sum())
    evidence_share = share(bright_total, outer_original)
    confirmed = bool(evidence_share is not None and evidence_share >= transmission_floor)

    candidate_rows = []
    for item in candidates:
        candidate_rows.append(
            {
                "patch": item["patch"], "watermark_pixels": item["watermark_pixels"],
                "area_mm2": item["area_mm2"], "bounds": item["bounds"],
                "contour_pixels": item["contour_pixels"],
                "paper_backed_contour_pixels": item["paper_backed_contour_pixels"],
                "contour_evidence_share": item["contour_evidence_share"],
                "contour_qualified": item["contour_qualified"],
                "adopted": bool(item is chosen),
            }
        )

    report = {
        "title": "Watermark transmission evidence",
        "annotation": read_polygon(watermark_finding.params.get("points"), first.shape)[0].tolist(),
        "statistics": {
            "candidate_count": 2,
            "qualified_candidates": len(qualified),
            "adopted_patch": chosen["patch"],
            "adopted_watermark_pixels": chosen["watermark_pixels"],
            "contour_evidence_share": chosen["contour_evidence_share"],
            "original_outer_frame_pixels": outer_original,
            "repeat_measured_pixels": measured_total,
            "repeat_unmeasured_pixels": unmeasured_total,
            "repeat_bright_pixels": bright_total,
            "relative_transmission_threshold": rounded(relative_threshold, 6),
            "transmitted_evidence_share": evidence_share,
            "required_transmission_share": rounded(transmission_floor, 6),
            "transmission_confirmed": confirmed,
        },
        "candidates": candidate_rows,
        "references": {
            "watermark_finding": watermark_finding.id,
            "transmission_finding": transmission_finding.id,
            "blank_reference_pixels": int(in_reference.sum()),
            "blank_reference_median_luminance": rounded(reference_light, 6),
            "candidate_preference": preference,
        },
        "decision": {
            "usable": bool(confirmed),
            "reason": (
                "The adopted watermark preimage reaches the required repeat-transmission share inside its own outer frame."
                if confirmed else
                "The repeat-transmission share inside the adopted outer frame is below the required proportion."
            ),
        },
        "legend": (
            "Contour proof counts only outline pixels whose four neighbours are original measurements; "
            "transmission proof is the share of the saved watermark preimage that is bright in the same-grid repeat "
            "using the archived blank paper reference. Other bright pixels outside the preimage never count."
        ),
        "preference_note": preference_label,
        "unit": "relative light",
    }

    arrays = {
        "main": np.where(measured_repeat, ratio, np.nan),
        "support": measured_repeat,
        "selection": bright,
        "outer_frame": outer,
        "contour_evidence": chosen["evidenced"],
        "uncertain": outer & ~repeat_valid,
    }
    return report, arrays
