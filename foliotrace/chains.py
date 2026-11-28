"""Original transmitted-light profiles of mould chain-wire impressions."""

from dataclasses import dataclass

import numpy as np

from .colour import luminance_from_frame
from .spatial import LineSamples, along_line, image_points, sample
from .values import InputError, integer, rounded, value_range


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
    limit = value_range(params.get("minimum_wire_luminance",.53),"Minimum transmitted wire brightness",.015,.97)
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


def chain_spacing(frame, params):
    profile,candidates,maps = sheet_trace(frame,params)
    gaps = []
    for a,b in zip(candidates[:-1],candidates[1:],strict=True):
        points = profile.stations[a["brighter_station"]:b["brighter_station"]+1]
        gaps.append({"first_wire":a["position"], "second_wire":b["position"],
                     "interval_mm":rounded(b["distance_mm"]-a["distance_mm"],5),
                     "native_profile_fraction":rounded(np.isfinite(points).mean(),5)})
    interior = candidates[1:-1] if len(candidates)>2 else candidates
    guide = max(interior,key=lambda item:item["wire_contrast"],default=None)
    return {
        "title":"Chain spacing ledger","annotation":profile.marks.tolist(),
        "statistics":{"wire_candidates":len(candidates),"observed_intervals":len(gaps),
                      "median_interval_mm":rounded(np.median([r["interval_mm"] for r in gaps]),5) if gaps else None,
                      "original_stations":int(np.isfinite(profile.stations).sum())},
        "candidates":candidates,"intervals":gaps,
        "guidance":{"position":guide["position"],"grid":list(frame.shape)} if guide else None,
        "legend":"Reports consecutive observed wire spacings and keeps the strongest interior wire as a detail guide.",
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
        seen = bool(0<=col<frame.shape[1] and native[y,col])
        if seen:
            keep[y,col] = True
        measurements.append({"position":[col,y],"probe":name,"original":seen,
                             "luminance":rounded(light[y,col],6) if seen else None})
    profile = np.zeros(frame.shape,dtype=bool)
    begin = max(0,x-reach)
    end = min(frame.shape[1],x+reach+1)
    profile[y,begin:end] = native[y,begin:end]
    values=[item["luminance"] for item in measurements]
    mean = (values[0]+values[2])*.5 if values[0] is not None and values[2] is not None else None
    visible = values[1] is not None and mean is not None and values[1]-mean>=min_contrast
    return {
        "title":"Chain line detail", "annotation":[[x,y]],
        "statistics":{"original_probes":int(keep.sum()),"wire_luminance":values[1],"paper_mean":rounded(mean,4)},
        "measurements":measurements,"decision":{"usable":bool(visible),"reason":"The wire is brighter than the mean paper." if visible else "The original wire or paper shoulders are insufficient."},
        "legend":"Compares the native chain impression with the mean of two measured paper shoulders.",
    },{"main":np.where(profile,light,np.nan),"support":profile,"selection":keep}
