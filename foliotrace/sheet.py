"""Original sheet transmission, laid impression spacing and visible paper edge reads."""

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.signal import find_peaks

from .chains import transmitted, transverse_profile
from .colour import luminance_from_frame
from .spatial import read_polygon
from .values import InputError, integer, member, rounded, value_range


PRESET_ORDER = ("paper_luminance_low", "paper_luminance_high")
PRESET_TITLES = {
    "paper_luminance_low": "Low brightness preset",
    "paper_luminance_high": "High brightness preset",
}
EDGE_CHOICES = ("outer_fringe", "evidenced_rows")
EDGE_CHOICE_TITLES = {
    "outer_fringe": "Keep the more outward visible paper fringe",
    "evidenced_rows": "Keep more rows with measured edge evidence",
}


def paper_transmission(frame, params):
    light, support = transmitted(frame)
    outline, zone = read_polygon(params.get("points"), frame.shape)
    _, reference = read_polygon(params.get("blank_reference"),frame.shape)
    in_reference = support & reference
    if int(in_reference.sum())<8:
        raise InputError("The blank paper reference requires eight original measurements.")
    known = support & zone
    if int(known.sum())<4:
        raise InputError("The marked sheet needs four original measurements.")
    reference_light = float(np.median(light[in_reference]))
    if reference_light<=.008:
        raise InputError("The blank reference is too dark for a transmission ratio.")
    ratio = light/reference_light
    valid_ratio = ratio[known]
    light_limit = value_range(params.get("high_ratio",1.12),"Relative transmission warning",.05,8)
    unusually_light = known & (ratio>=light_limit)
    stats = {
        "original_sheet_pixels":int(known.sum()),"original_reference_pixels":int(in_reference.sum()),
        "reference_median_luminance":rounded(reference_light,6),"median_relative_transmission":rounded(np.median(valid_ratio),6),
        "lower_decile":rounded(np.percentile(valid_ratio,10),6),"upper_decile":rounded(np.percentile(valid_ratio,90),6),
        "bright_ratio_pixels":int(unusually_light.sum()),
    }
    return {
        "title":"Paper transmission index","annotation":outline.tolist(),"statistics":stats,
        "legend":"Relative transmitted light of the marked fibre compared with the original blank reference.",
    },{"main":np.where(known,ratio,np.nan),"support":known,"selection":unusually_light,"uncertain":zone&~support}


def laid_spacing(frame, params):
    trace = transverse_profile(frame,params)
    peak_contrast = value_range(params.get("minimum_laid_prominence",.022),"Minimum laid impression prominence",.002,.7)
    spacing = value_range(params.get("minimum_laid_spacing_mm",.5),"Minimum strip spacing (mm)",.007,30)
    data = trace.stations
    native = np.isfinite(data)
    if native.sum()<8:
        raise InputError("Trace the laid impression across at least eight measured pixels.")
    step = trace.path.distances[1]-trace.path.distances[0]
    locs, props = find_peaks(np.where(native,data,-1),prominence=peak_contrast,
                             distance=max(1,int(np.ceil(spacing/step))))
    samples = []
    for idx,prom in zip(locs,props["prominences"],strict=True):
        if idx==0 or idx==len(data)-1 or not native[idx-1:idx+2].all():
            continue
        local = float(data[idx])-max(float(data[idx-1]),float(data[idx+1]))
        if local<peak_contrast*.25:
            continue
        samples.append({"station":int(idx),"distance_mm":rounded(trace.path.distances[idx],5),
                        "position":[int(v) for v in np.rint(trace.path.pixels[idx])],"prominence":rounded(prom,6)})
    gaps = [b["distance_mm"]-a["distance_mm"] for a,b in zip(samples[:-1],samples[1:],strict=True)
            if native[a["station"]:b["station"]+1].all()]
    chosen = np.zeros(frame.shape,dtype=bool)
    original = np.zeros(frame.shape,dtype=bool)
    ux,uy = np.rint(trace.path.pixels[native]).astype(int).T
    original[uy,ux] = True
    for reading in samples:
        x,y = reading["position"]
        chosen[y,x] = True
    return {
        "title":"Laid-wire spacing","annotation":trace.marks.tolist(),
        "statistics":{"original_stations":int(native.sum()),"observed_laid_wires":len(samples),
                      "measured_intervals":len(gaps),"median_laid_interval_mm":rounded(np.median(gaps),5) if gaps else None},
        "positions":samples,"legend":"Estimates fine laid-wire gap from an actual transmitted profile across the wire direction.",
    },{"main":np.where(original,trace.light,np.nan),"support":original,"selection":chosen,"path":original}


def _edge_rows_for_preset(frame, light, inspected, zone, material, span):
    """Per-row outer sheet columns, using original inside pixels and dark outside evidence."""
    candidates = []
    edges = np.zeros(frame.shape,dtype=bool)
    for row in np.flatnonzero(zone.any(axis=1)):
        sheet = np.flatnonzero(inspected[row] & (light[row]>=material))
        if not sheet.size:
            continue
        edge = int(sheet[-1])
        start = edge-span+1
        if start<0 or edge+1>=frame.shape[1] or not inspected[row,start:edge+2].all():
            continue
        if (light[row,start:edge+1]<material).any() or light[row,edge+1]>=material:
            continue
        edges[row,edge] = True
        candidates.append({"original_row":int(row),"outer_sheet_column":edge,
                           "outside_luminance":rounded(light[row,edge+1],6)})
    return candidates, edges


def deckle_edge(frame, params):
    light, original = luminance_from_frame(frame)
    outline, zone = read_polygon(params.get("points"),frame.shape)
    span = integer(params.get("minimum_inward_px",5),"Minimum measured inward paper width",2,30)
    share = value_range(params.get("minimum_evidenced_row_fraction",.5),
                        "Minimum fraction of rows with edge evidence",.05,1)
    low = value_range(params.get("paper_luminance_low",.25),"Low paper brightness preset",.008,.95)
    high = value_range(params.get("paper_luminance_high",.42),"High paper brightness preset",.008,.95)
    if high<=low:
        raise InputError("The high paper brightness preset must be brighter than the low preset.")
    choice = member(params.get("edge_choice","evidenced_rows"),EDGE_CHOICES,"Adopted edge choice")
    inspected = original & zone
    inside = zone & ~binary_erosion(zone)
    requested_rows = int(zone.any(axis=1).sum())
    preset_planes = {}
    readings = []
    for key, material in zip(PRESET_ORDER,(low,high),strict=True):
        candidates, edges = _edge_rows_for_preset(frame,light,inspected,zone,material,span)
        for item in candidates:
            item["preset"] = key
        required = int(np.ceil(share*requested_rows)) if requested_rows else 0
        qualified = bool(requested_rows) and len(candidates)>=required
        columns = [item["outer_sheet_column"] for item in candidates]
        readings.append({
            "preset":key,"label":PRESET_TITLES[key],"paper_luminance":material,
            "measured_edge_rows":len(candidates),"required_edge_rows":required,"qualified":qualified,
            "median_edge_column":int(np.median(columns)) if columns else None,
        })
        preset_planes[key] = (candidates,edges,qualified,columns)
    failed = [item["label"] for item in readings if not item["qualified"]]
    if failed:
        raise InputError(", ".join(failed) + " has fewer than the required fraction of measured edge rows.")
    low_rows, low_edges, _, low_columns = preset_planes["paper_luminance_low"]
    high_rows, high_edges, _, high_columns = preset_planes["paper_luminance_high"]
    options = {
        "outer_fringe": {"candidates":high_rows,"edges":high_edges,
                         "median_edge_column":int(np.median(high_columns))},
        "evidenced_rows": {"candidates":low_rows,"edges":low_edges,
                           "median_edge_column":int(np.median(low_columns))},
    }
    chosen = options[choice]
    candidates = chosen["candidates"]
    edges = chosen["edges"]
    deviations = [abs(a["outer_sheet_column"]-b["outer_sheet_column"]) for a,b in
                  zip(candidates[:-1],candidates[1:],strict=True) if b["original_row"]-a["original_row"]==1]
    return {
        "title":"Deckle margin trace","annotation":outline.tolist(),
        "statistics":{"requested_rows":requested_rows,"measured_edge_rows":len(candidates),
                      "missing_original_border_pixels":int((inside&~original).sum()),
                      "median_edge_step_mm":rounded(frame.metadata.mm_per_pixel*np.median(deviations),5) if deviations else None},
        "edge_choice":choice,"edge_choice_label":EDGE_CHOICE_TITLES[choice],
        "median_edge_column":chosen["median_edge_column"],
        "preset_readings":readings,
        "edge_rows":candidates,"legend":"Reports native edge locations and known evidence of material or background beside that position.",
    },{"main":np.where(inspected,light,np.nan),"support":inspected,"edge":edges,"uncertain":zone&~original}
