"""Workbench operation metadata, dispatch and numerical reproduction."""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from . import colour, colour_change, cover, contours, inlets, lineaments, chains, mosaic, patch_grid, native_check, objects, optical_quality, marks, quality, reflectance, registration, render, routes, scale, sheet, texture, transects, watermark_evidence
from .store import hash_data, json_text
from .values import InputError, mapping, record_id, sequence


@dataclass(frozen=True)
class Operation:
    title: str
    group: str
    minimum: int
    maximum: int
    drawing: str
    handler: object
    defaults: dict
    layer: str | None
    unit: str
    store_context: bool = False

    def public(self):
        return {
            "title": self.title, "group": self.group, "minimum": self.minimum,
            "maximum": self.maximum, "drawing": self.drawing, "defaults": self.defaults,
            "layer": self.layer, "unit": self.unit, "store_context": self.store_context,
        }


TOOLS = OrderedDict([
    ("chain-profile", Operation("Chain-wire transect", "Paper mould marks", 1, 1, "line", chains.chain_profile,
                               {"spacing_mm":.25,"minimum_wire_luminance":.53,"minimum_wire_contrast":.085,"maximum_wire_width_mm":2.0}, "path", "linear luma")),
    ("chain-spacing", Operation("Chain spacing ledger", "Paper mould marks", 1, 1, "line", chains.chain_spacing,
                               {"spacing_mm":.25,"minimum_wire_luminance":.53,"minimum_wire_contrast":.085,"maximum_wire_width_mm":2.0}, "selection", "mm")),
    ("chain-detail", Operation("Chain line detail", "Paper mould marks", 1, 1, "point", chains.chain_detail,
                              {"side_distance_px":2,"minimum_relief_contrast":.14}, "selection", "linear luma")),
    ("sheet-transmission", Operation("Paper transmission index", "Transmitted paper", 1, 1, "polygon", sheet.paper_transmission,
                                     {"high_ratio":1.12}, "selection", "relative light")),
    ("laid-spacing", Operation("Laid-wire spacing", "Paper mould marks", 1, 1, "line", sheet.laid_spacing,
                               {"spacing_mm":.25,"minimum_laid_prominence":.022,"minimum_laid_spacing_mm":.5}, "path", "mm")),
    ("deckle-margin", Operation("Deckle margin trace", "Transmitted paper", 1, 1, "polygon", sheet.deckle_edge,
                                {"minimum_paper_luminance":.25,"minimum_inward_px":5}, "edge", "mm")),
    ("watermark", Operation("Watermark window", "Paper mould marks", 1, 1, "polygon", marks.watermark,
                            {"reference_radius":9,"minimum_mark_contrast":.10,"minimum_pixels":7}, "selection", "linear luma")),
    ("watermark-transmission", Operation("Watermark transmission evidence", "Paper mould marks", 2, 2, "none",
                                         watermark_evidence.watermark_transmission,
                                         {"minimum_pixels":100,"minimum_contour_evidence":.85,
                                          "minimum_transmission_share":.75,"transmission_threshold":1.05,
                                          "candidate_preference":"extent"},
                                         "selection", "relative light", store_context=True)),
    ("fibre-specks", Operation("Dense fibre specks", "Transmitted paper", 1, 1, "polygon", marks.fibre_specks,
                              {"reference_radius":6,"minimum_dark_departure":.12,"minimum_pixels":4,"maximum_pixels":85}, "selection", "linear luma")),
    ("fold-light", Operation("Fold-light comparison", "Repeat examination", 2, 2, "polygon", marks.paired_fold,
                             {"reference_radius":6,"minimum_optical_difference":.14}, "selection", "linear luma")),
    ("transect", Operation("Cross-boundary profile", "Paper sheet", 1, 1, "line", transects.transect,
                          {"spacing_mm": .012, "half_width_mm": .024, "dense_fibre_threshold": .02, "min_change": .019}, "edge", "relative cue")),
    ("boundary-compare", Operation("Compare boundary transects", "Paper sheet", 2, 2, "line", transects.boundary_difference,
                               {"second_shift_x":0,"second_shift_y":0,"dense_fibre_threshold":.02,"half_width_mm":.024}, None, "relative cue")),
    ("channel", Operation("Paper transmission patch continuity", "Paper sheet", 1, 1, "pair", inlets.check_channel,
                         {"dense_fibre_threshold":.018}, "path", "relative cue")),
    ("basin", Operation("Connected dense fibre regions", "Paper sheet", 1, 1, "polygon", inlets.classify_basins,
                       {"dense_fibre_threshold":.025,"minimum_pixels":14}, "dense_fibre", "relative cue")),
    ("section-point", Operation("Section spot evidence check", "Paper sheet", 1, 1, "point", transects.section_pin,
                              {"radius":1,"threshold":.02}, None, "relative cue")),
    ("area", Operation("Paper sheet area ledger", "Paper sheet", 1, 1, "polygon", cover.area_ledger,
                      {"warm_floor":.10,"blue_floor":.06,"minimum_cover":.75}, "warm_sizing", "magenta cue")),
    ("classify", Operation("Material by reference colour", "Paper sheet", 1, 1, "polygon", cover.classify_cover,
                          {"distance_cutoff":5,"ambiguity":1.1}, "uncertain", "colour score")),
    ("support", Operation("Original coverage gaps", "Paper sheet", 1, 1, "polygon", cover.survey_gap,
                         {"reliable_margin_mm":.12}, "gaps", "mm")),
    ("patch", Operation("Colour patch readings", "Photometry", 1, 1, "polygon", colour.patch_colour,
                       {"maximum_chroma":10.5}, "unusual", "L*")),
    ("neutral", Operation("Neutral-panel balance", "Photometry", 1, 1, "polygon", colour.neutral_balance,
                         {"gain_limit":1.55}, "clipping", "L*")),
    ("exposure", Operation("Broad exposure consistency", "Photometry", 1, 1, "polygon", colour.exposure_falloff,
                          {"radius":12,"limit":.18}, "shade", "relative luma")),
    ("tone", Operation("Image tone clipping", "Photometry", 1, 1, "none", render.histogram_review,
                      {"palette":"relief","low":.06,"high":.55}, None, "linear luma")),
    ("glint", Operation("Specular glint", "Photometry", 1, 1, "polygon", reflectance.glint_map,
                       {"light_limit":.65,"departure":.17,"minimum_pixels":6}, "glint", "linear luma")),
    ("shadow", Operation("Shadow interpretation", "Photometry", 1, 1, "polygon", reflectance.shadows,
                        {"reference_radius":12,"shadow_ratio":.67,"blue_change":.19}, "shade", "relative luma")),
    ("hue", Operation("Local hue departure", "Photometry", 1, 1, "polygon", reflectance.glare_gradient,
                     {"radius":4.2,"minimum":.15}, "unusual", "degrees")),
    ("registration", Operation("Repeat scan registration", "Repeat examination", 2, 2, "none", registration.registration_report,
                               {"model":"translation","shift_x":0,"shift_y":0}, None, "linear luma")),
    ("light-compare", Operation("Paired image luminance", "Repeat examination", 2, 2, "polygon", registration.paired_light,
                               {"model":"translation","shift_x":0,"shift_y":0,"delta_light":.12}, "selection", "linear luma difference")),
    ("overlay", Operation("Optical layer overlay", "Repeat examination", 2, 2, "none", registration.overlay_payload,
                         {"shift_x":0,"shift_y":0,"weight":.5}, None, "linear luma")),
    ("lab-pair", Operation("Matched photo colour change", "Repeat examination", 2, 2, "polygon", colour_change.matched_lab,
                          {"model":"translation","shift_x":0,"shift_y":0,"minimum_delta":8}, "unusual", "ΔE Lab")),
    ("overlap", Operation("Adjacent fragment overlap", "Repeat examination", 2, 9, "none", mosaic.assemble_survey,
                         {"max_conflict":.12,"feather_px":10}, "uncertain", "linear luma")),
    ("texture", Operation("Surface microtexture", "Surface detail", 1, 1, "polygon", texture.surface_roughness,
                         {"radius":2.4,"rough_limit":.04}, "ripple", "local luma departure")),
    ("direction", Operation("Paper fibre texture direction", "Surface detail", 1, 1, "polygon", texture.surface_direction,
                           {"confidence":.61,"radius":4.5}, "ripple", "degrees")),
    ("spectrum", Operation("Paper texture spacing spectrum", "Surface detail", 1, 1, "polygon", texture.ripple_spectrum,
                          {"minimum_cycle_pixels":4,"maximum_cycle_pixels":50}, "selection", "linear luma")),
    ("edge-density", Operation("Image edge density", "Surface detail", 1, 1, "polygon", texture.edge_density,
                              {"radius":2.5,"threshold":.07}, "edge", "local luma gradient")),
    ("scale", Operation("Section scale cross-check", "Scale", 1, 1, "none", scale.scale_crosscheck,
                       {"min_coverage":.88,"relative_tolerance":.055}, "path", "linear luma")),
    ("known-area", Operation("Known-area calibration check", "Scale", 1, 1, "polygon", scale.polygon_scale,
                            {"reference_area_mm2":.55,"minimum_coverage":.75}, "selection", "linear luma")),
    ("distance", Operation("Measured section distance", "Scale", 1, 1, "line", scale.distance_read,
                          {"spacing_mm":.012}, None, "linear luma")),
    ("objects", Operation("Measured footprint shapes", "Paper sheet", 1, 1, "polygon", objects.outlines,
                          {"descriptor":"dense_fibre","threshold":.041,"min_pixels":12}, "selection", "relative cue")),
    ("margin", Operation("Footprint inner support", "Paper sheet", 1, 1, "polygon", objects.footprint_core,
                         {"descriptor":"dense_fibre","margin_mm":.048}, "selection", "mm")),
    ("cover-grid", Operation("Section-square cover", "Paper sheet", 1, 1, "polygon", patch_grid.cover_grid,
                             {"spacing_mm":2.0,"minimum_support":.73}, "dense_fibre", "fraction")),
    ("square-colour", Operation("Section-square colour agreement", "Paper sheet", 1, 1, "polygon", patch_grid.patch_consistency,
                               {"spacing_mm":2.0,"departure":12}, "unusual", "Lab distance")),
    ("edges", Operation("Connected image edges", "Surface detail", 1, 1, "polygon", lineaments.measured_edge_network,
                        {"strong_edge":.082,"near_edge":.026,"smoothing":1.2}, "edge", "luma gradient")),
    ("landmarks", Operation("Section landmark density", "Surface detail", 1, 1, "polygon", lineaments.survey_distinctness,
                            {"footprint_px":9,"strong":.05}, "selection", "gradient interaction")),
    ("flatness", Operation("Flat target consistency", "Photometry", 1, 1, "polygon", quality.flatness_grid,
                          {"cell_px":24,"maximum_deviation":.09}, "uncertain", "linear luma")),
    ("focus", Operation("Optical focus field", "Photometry", 1, 1, "polygon", quality.focus_grid,
                       {"cell_px":32,"minimum_structure":.025}, "uncertain", "relative support")),
    ("edge-resolution", Operation("Optical edge resolution", "Photometry", 1, 1, "pair", optical_quality.inspect_edge,
                                  {"half_width_px":6.5,"minimum_contrast":.10}, "selection", "linear luma")),
    ("symmetry", Operation("Opposite-side contrast", "Photometry", 1, 1, "polygon", quality.symmetry_check,
                           {"delta_light":.065}, "uncertain", "linear luma")),
    ("contours", Operation("Luminance contour paths", "Surface detail", 1, 1, "polygon", contours.draw_contours,
                           {"smoothing":.85}, "path", "linear luma")),
    ("route", Operation("Continuous sample trace", "Paper sheet", 1, 1, "pair", routes.photo_route,
                       {"maximum_dense_fibre_cue":.027,"minimum_clearance_mm":.028}, "path", "mm")),
    ("clearance", Operation("Boundary clearance profile", "Paper sheet", 1, 1, "pair", routes.line_of_sight,
                           {"min_clearance_mm":.024}, None, "mm")),
    ("transport", Operation("Portable photo fidelity", "Photometry", 1, 1, "none", native_check.transport,
                           {"delta_limit":.05}, "unusual", "Lab distance")),
    ("colour-variation", Operation("Local colour variability", "Photometry", 1, 1, "polygon", native_check.contextual_colour_spread,
                                  {"averaging":3.5,"limit":5}, "unusual", "Lab chroma")),
])


def known_operation(name):
    if not isinstance(name, str) or name not in TOOLS:
        raise InputError("Choose an available measurement operation.")
    return TOOLS[name]


def compute(store, workspace_id, operation, capture_ids, parameters):
    tool = known_operation(operation)
    frame_ids = [
        record_id(item, "capture")
        for item in sequence(capture_ids, "Selected captures", tool.minimum, tool.maximum)
    ]
    if len(set(frame_ids)) != len(frame_ids):
        raise InputError("Choose different captures for this comparison.")
    handles = [store.find_capture(key, workspace_id) for key in frame_ids]
    frames = [store.load_frame(handle) for handle in handles]
    options = dict(tool.defaults)
    options.update(mapping(parameters, "Measurement parameters"))
    if tool.store_context:
        report, arrays = tool.handler(store, workspace_id, *frames, options)
    elif tool.maximum > 2:
        report, arrays = tool.handler(frames, options)
    else:
        report, arrays = tool.handler(*frames, options)
    if np.asarray(arrays["main"]).shape != frames[0].shape:
        raise RuntimeError("An operation returned a plane outside its reference coordinate grid.")
    report["unit"] = tool.unit
    report["default_layer"] = tool.layer
    source = [
        {"id": handle.id, "name": handle.measurement.name, "capture_time": handle.measurement.captured_at}
        for handle in handles
    ]
    report["captures"] = source
    return handles, options, report, arrays


def compare_planes(expected, current):
    features = []
    for name in sorted(set(expected) | set(current)):
        a = expected.get(name)
        b = current.get(name)
        if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
            features.append({"plane": name, "match": False, "reason": "Plane dimensions, data type or name changed."})
        elif np.array_equal(a, b, equal_nan=True):
            features.append({"plane": name, "match": True, "size": list(a.shape)})
        else:
            finite = np.isfinite(a) & np.isfinite(b)
            unequal_support = np.count_nonzero(np.isfinite(a) != np.isfinite(b))
            deviation = np.abs(a[finite].astype(float) - b[finite].astype(float))
            features.append(
                {
                    "plane": name, "match": False, "max_abs_change": float(deviation.max()) if len(deviation) else None,
                    "different_support": int(unequal_support), "size": list(a.shape),
                }
            )
    return features


def reproduce(store, result):
    store.verify_result_sources(result)
    expected = store.load_result_arrays(result)
    _, _, report, arrays = compute(store, result.workspace_id, result.operation, result.captures, result.params)
    normalized = {
        key: np.asarray(value, dtype=expected[key].dtype) if key in expected else value for key, value in arrays.items()
    }
    files = compare_planes(expected, normalized)
    same_report = json_text(report) == json_text(result.report)
    return {
        "match": same_report and all(plane["match"] for plane in files),
        "report_match": same_report,
        "current_report_hash": hash_data(json_text(report).encode()),
        "stored_report_hash": hash_data(json_text(result.report).encode()),
        "compared_planes": files,
    }
