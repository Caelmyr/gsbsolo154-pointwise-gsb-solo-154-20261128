"""Original transmitted-light profiles of mould chain-wire impressions."""

from dataclasses import dataclass

import numpy as np

from .colour import luminance_from_frame
from .spatial import LineSamples, along_line, image_points, sample
from .values import InputError, integer, member, rounded, value_range


@dataclass(frozen=True)
class WireProfile:
    path: LineSamples
    marks: np.ndarray
    light: np.ndarray
    native: np.ndarray
    stations: np.ndarray


def transmitted(frame):
    if frame.metadata.light_mode != "transmitted":
        raise InputError("Choose a transmitted-light view of the sheet.")
    return luminance_from_frame(frame)


def transverse_profile(frame, params):
    light, native = transmitted(frame)
    trace = image_points(params.get("points"), frame.shape, "Sheet transect", 2, 25)
    span = value_range(params.get("spacing_mm",frame.metadata.mm_per_pixel), "Station spacing (mm)", .003, 40)
    path = along_line(trace, span/frame.metadata.mm_per_pixel, frame.metadata.mm_per_pixel)
    values, _ = sample(light, native, path.pixels, .98)
    return WireProfile(path, trace, light, native, values)


def wire_bands(profile, floor, min_contrast, maximum_width):
    data = profile.stations
    real = np.isfinite(data)
    bright = real & (data >= floor)
    edges = np.flatnonzero(np.diff(np.r_[False,bright,False]))
    observed = []
    for start, stop in zip(edges[::2],edges[1::2],strict=True):
        if start==0 or stop==len(data) or not (real[start-1] and real[stop]):
            continue
        width = profile.path.distances[stop]-profile.path.distances[start]
        if width>maximum_width:
            continue
        strongest = start+int(np.argmax(data[start:stop]))
        value = float(data[strongest])
        contrast = value-max(float(data[start-1]),float(data[stop]))
        if contrast<min_contrast:
            continue
        observed.append({
            "brighter_station":int(strongest), "left_station":int(start),"first_after_station":int(stop),
            "position":[int(v) for v in np.rint(profile.path.pixels[strongest])],
            "distance_mm":rounded(profile.path.distances[strongest],5),
            "bright_width_mm":rounded(width,5),"wire_contrast":rounded(contrast,6),
        })
    return observed


def sheet_trace(frame, params):
    profile = transverse_profile(frame,params)
    limit = value_range(params.get("minimum_wire_luminance",.55),"Minimum transmitted wire brightness",.015,.97)
    contrast = value_range(params.get("minimum_wire_contrast",.085),"Minimum measured wire contrast",.005,.85)
    width = value_range(params.get("maximum_wire_width_mm",2.0),"Maximum bright impression width (mm)",.02,40)
    candidates = wire_bands(profile,limit,contrast,width)
    trace = np.zeros(frame.shape,dtype=bool)
    cx, cy = np.rint(profile.path.pixels[np.isfinite(profile.stations)]).astype(int).T
    trace[cy,cx] = True
    stations = np.zeros_like(trace)
    for candidate in candidates:
        x,y = candidate["position"]
        stations[y,x] = True
    maps = {"main":np.where(trace,profile.light,np.nan),"support":trace,"path":trace,"selection":stations}
    return profile,candidates,maps


def chain_profile(frame, params):
    profile,candidates,maps = sheet_trace(frame,params)
    return {
        "title":"Chain-wire transect","annotation":profile.marks.tolist(),
        "statistics":{"stations":len(profile.stations),"original_stations":int(np.isfinite(profile.stations).sum()),
                      "wire_candidates":len(candidates)},
        "candidates":candidates,"profile":{"offset_mm":[rounded(v,5) for v in profile.path.distances],
                                            "luminance":[rounded(v,6) for v in profile.stations]},
        "legend":"Visible bright wire candidates have optically darker evidence on both sides of the old profile.",
    },maps


def _station_offset(profile, candidate):
    return float(profile.path.distances[candidate["brighter_station"]])


def chain_spacing(frame, params):
    profile,candidates,maps = sheet_trace(frame,params)
    gaps = []
    for a,b in zip(candidates[:-1],candidates[1:],strict=True):
        points = profile.stations[a["brighter_station"]:b["brighter_station"]+1]
        gaps.append({"first_wire":a["position"], "second_wire":b["position"],
                     "interval_mm":rounded(b["distance_mm"]-a["distance_mm"],5),
                     "native_profile_fraction":rounded(np.isfinite(points).mean(),5)})
    aliases = {"prominent":"brightest", "strongest":"brightest", "most_prominent":"brightest",
               "even":"balanced", "closer":"balanced", "closest":"balanced", "similar":"balanced"}
    maybe_mode = params.get("middle_wire", params.get("middle_wire_mode", "brightest"))
    mode = member(aliases.get(maybe_mode, maybe_mode), ("brightest", "balanced"), "Middle chain wire choice")
    floor_mm = params.get("minimum_outer_spacing_mm",
                          params.get("minimum_middle_spacing_mm",
                          params.get("minimum_spacing_mm", 0.0)))
    required = value_range(floor_mm, "Spacing required to both outer wires (mm)", 0, 150)
    left = candidates[0] if len(candidates)>=3 else None
    right = candidates[-1] if len(candidates)>=3 else None
    alternatives = []
    chosen = None
    reason = "The line reports no interior chain impression to choose as the middle wire."
    if left is not None:
        left_offset = _station_offset(profile,left)
        right_offset = _station_offset(profile,right)
        for candidate in candidates[1:-1]:
            offset = _station_offset(profile,candidate)
            left_mm = offset-left_offset
            right_mm = right_offset-offset
            alternatives.append({
                "position":candidate["position"],
                "wire_contrast":candidate["wire_contrast"],
                "left_outer_mm":rounded(left_mm,5),
                "right_outer_mm":rounded(right_mm,5),
                "meets_required_spacing":bool(left_mm>=required and right_mm>=required),
            })
        qualified = [row for row in alternatives if row["meets_required_spacing"]]
        if not alternatives:
            reason = "The line reports no interior chain impression between the fixed outer wires."
        elif not qualified:
            reason = "No interior chain wire keeps at least the required spacing to both outer wires."
        else:
            if mode=="brightest":
                chosen = max(qualified,key=lambda row:row["wire_contrast"])
            else:
                chosen = min(qualified,key=lambda row:abs(row["left_outer_mm"]-row["right_outer_mm"]))
            chosen["selected"] = True
            reason = ("Kept the most prominent original bright wire between the two fixed outer wires."
                      if mode=="brightest"
                      else "Kept the interior wire whose outer spacings are closest together.")
    spacings = []
    guidance = None
    if chosen is not None:
        spacings = [
            {"side":"left","from_wire":left["position"],"middle_wire":chosen["position"],
             "interval_mm":chosen["left_outer_mm"]},
            {"side":"right","middle_wire":chosen["position"],"to_wire":right["position"],
             "interval_mm":chosen["right_outer_mm"]},
        ]
        guidance = {"position":chosen["position"],"grid":list(frame.shape),"middle_wire":mode,
                    "left_outer_mm":chosen["left_outer_mm"],"right_outer_mm":chosen["right_outer_mm"]}
    statistics = {"wire_candidates":len(candidates),"observed_intervals":len(gaps),
                  "median_interval_mm":rounded(np.median([r["interval_mm"] for r in gaps]),5) if gaps else None,
                  "original_stations":int(np.isfinite(profile.stations).sum()),
                  "middle_alternatives":len(alternatives),
                  "minimum_outer_spacing_mm":rounded(required,5),
                  "left_outer_spacing_mm":chosen["left_outer_mm"] if chosen else None,
                  "right_outer_spacing_mm":chosen["right_outer_mm"] if chosen else None,
                  "middle_wire_contrast":chosen["wire_contrast"] if chosen else None}
    return {
        "title":"Chain spacing ledger","annotation":profile.marks.tolist(),
        "statistics":statistics,
        "candidates":candidates,"intervals":gaps,
        "middles":alternatives,"spacings":spacings,
        "middle":{"mode":mode,"required_mm":rounded(required,5),"position":chosen["position"] if chosen else None},
        "decision":{"usable":bool(chosen is not None),"reason":reason},
        "guidance":guidance,
        "legend":"Fixes the outermost observed wires, offers the measured interior wires as the middle wire, and reports the spacing to each outer wire.",
    },maps


def chain_detail(frame, params):
    light, native = transmitted(frame)
    x = integer(params.get("x",frame.shape[1]//2),"Chain column",0,frame.shape[1]-1)
    y = integer(params.get("y",frame.shape[0]//2),"Detail row",0,frame.shape[0]-1)
    reach = integer(params.get("side_distance_px",2),"Distance to paper shoulder (px)",1,30)
    min_contrast = value_range(params.get("minimum_relief_contrast",.14),"Minimum wire brightness above paper",.005,.95)
    probes = [("left",x-reach),("wire",x),("right",x+reach)]
    measurements = []
    keep = np.zeros(frame.shape,dtype=bool)
    for name,col in probes:
        inside = 0<=col<frame.shape[1]
        seen = bool(inside and native[y,col])
        if seen:
            keep[y,col] = True
        value = float(light[y,col]) if seen else None
        measurements.append({"position":[col,y],"probe":name,"original":seen,
                             "luminance":rounded(value,6) if value is not None else None})
    profile = np.zeros(frame.shape,dtype=bool)
    begin = max(0,x-reach)
    end = min(frame.shape[1],x+reach+1)
    profile[y,begin:end] = native[y,begin:end]
    values=[item["luminance"] for item in measurements]
    mean = (values[0]+values[2])*.5 if values[0] is not None and values[2] is not None else None
    above_left = values[1]-values[0] if values[1] is not None and values[0] is not None else None
    above_right = values[1]-values[2] if values[1] is not None and values[2] is not None else None
    visible = (above_left is not None and above_left>=min_contrast
               and above_right is not None and above_right>=min_contrast)
    if visible:
        reason = "The wire is brighter than each measured paper shoulder by at least the detail contrast."
    elif above_left is not None and above_right is not None:
        if above_left<min_contrast and above_right<min_contrast:
            reason = "The wire is brighter than neither paper shoulder by the detail contrast."
        else:
            weaker = "left" if above_left<min_contrast else "right"
            reason = f"The wire is not brighter than the {weaker} paper shoulder by the detail contrast."
    else:
        reason = "The original wire or paper shoulders are insufficient."
    return {
        "title":"Chain line detail", "annotation":[[x,y]],
        "statistics":{"original_probes":int(keep.sum()),"wire_luminance":values[1],
                      "paper_mean":rounded(mean,4) if mean is not None else None,
                      "left_shoulder_luminance":values[0],"right_shoulder_luminance":values[2],
                      "left_above_shoulder":rounded(above_left,6) if above_left is not None else None,
                      "right_above_shoulder":rounded(above_right,6) if above_right is not None else None,
                      "left_shoulder_meets_contrast":bool(above_left is not None and above_left>=min_contrast),
                      "right_shoulder_meets_contrast":bool(above_right is not None and above_right>=min_contrast)},
        "measurements":measurements,
        "shoulders":{"left":{"above_shoulder":rounded(above_left,6) if above_left is not None else None,
                             "meets_contrast":bool(above_left is not None and above_left>=min_contrast)},
                     "right":{"above_shoulder":rounded(above_right,6) if above_right is not None else None,
                              "meets_contrast":bool(above_right is not None and above_right>=min_contrast)}},
        "decision":{"usable":bool(visible),"reason":reason},
        "legend":"Compares the native chain impression with each of two measured paper shoulders; both shoulders must show the detail contrast.",
    },{"main":np.where(profile,light,np.nan),"support":profile,"selection":keep}
