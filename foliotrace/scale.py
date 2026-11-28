"""Read original photo lengths and validate a stored survey scale."""

from dataclasses import dataclass

import numpy as np

from .colour import luminance_from_frame
from .sheet import EDGE_CHOICE_TITLES
from .spatial import along_line, image_points, polygon_area, read_polygon, sample
from .store import MissingRecord
from .values import InputError, mapping, rounded, sequence, value_range


@dataclass(frozen=True)
class Segment:
    label: str
    pixels: float
    length_mm: float
    supported: float
    angle: float
    points: list

    def implied_scale(self):
        return self.length_mm / self.pixels


def _normal_distance(points):
    x,y = points[-1]-points[0]
    angle = np.degrees(np.arctan2(y,x))%180
    total = np.linalg.norm(np.diff(points,axis=0),axis=1).sum()
    return float(total), float(angle)


def reference_segment(frame, values):
    row=mapping(values,"Scale reference")
    positions=image_points(row.get("points"),frame.shape,"Scale endpoint",2,2)
    actual=value_range(row.get("length_mm"),"Reference length in millimetres",.02,6000)
    distance,angle=_normal_distance(positions)
    if distance < 3:
        raise InputError("Scale markers must lie at least three image pixels apart.")
    traverse=along_line(positions,1,1)
    observed,share=sample(np.ones(frame.shape),frame.valid,traverse.pixels)
    return Segment(str(row.get("label","Measured line"))[:90],distance,actual,float(np.mean(np.isfinite(observed))),angle,positions.tolist())


def scale_crosscheck(frame, params):
    entries=sequence(params.get("references"),"Known scale lines",1,12)
    references=[reference_segment(frame,source) for source in entries]
    minimum=value_range(params.get("min_coverage",.88),"Minimum line coverage",.2,1)
    tolerance=value_range(params.get("relative_tolerance",.055),"Scale disagreement tolerance",.002,.6)
    actual=frame.metadata.mm_per_pixel
    rows=[]
    kept=[]
    px,valid=luminance_from_frame(frame)
    fitted=np.zeros(frame.shape,dtype=bool)
    for entry in references:
        implied=entry.implied_scale()
        ratio=implied/actual-1
        qualifying=entry.supported>=minimum
        agrees=qualifying and abs(ratio)<=tolerance
        rows.append({
            "line":entry.label,"angle_degrees":rounded(entry.angle),"indicated_mm_per_pixel":rounded(implied,6),
            "difference_fraction":rounded(ratio,7),"supported_fraction":rounded(entry.supported,5),
            "agrees_with_record":bool(agrees),"markers":entry.points,
        })
        if qualifying:
            kept.append(implied)
            pixels=along_line(np.asarray(entry.points),.8,1).pixels
            pxs,pys=np.rint(pixels).astype(int).T
            clip=(pxs>=0)&(pys>=0)&(pxs<frame.shape[1])&(pys<frame.shape[0])
            fitted[pys[clip],pxs[clip]]=True
    combined=bool(kept and all(row["agrees_with_record"] for row in rows if row["supported_fraction"]>=minimum))
    return {
        "title":"Surface scale cross-check",
        "statistics":{
            "recorded_mm_per_pixel":actual,"tested_lines":len(references),"measurable_lines":len(kept),
            "line_median_scale":rounded(np.median(kept),6) if kept else None,"agrees":combined,
        },
        "references":rows,
        "decision":{"usable":combined,"reason":"Qualified lines agree with the recorded section scale." if combined else "One or more tested lines have insufficient scale evidence."},
        "legend":"Scale checks use the physically measured length and the source photo pixel positions.",
    }, {"main":px,"support":valid,"path":fitted}


def polygon_scale(frame, params):
    polygon, selected=read_polygon(params.get("points"),frame.shape)
    determined=value_range(params.get("reference_area_mm2",10),"Known patch area (mm²)",.00001,5e7)
    minimum=value_range(params.get("minimum_coverage",.75),"Known-area support fraction",.05,1)
    count=int(selected.sum())
    if count < 4:
        raise InputError("Choose a known section patch containing at least four image pixel centres.")
    visible=frame.valid & selected
    theoretical=polygon_area(polygon)
    if theoretical<=0:
        raise InputError("The geometric area of this patch cannot be evaluated.")
    inferred=np.sqrt(determined/theoretical)
    stated=frame.metadata.mm_per_pixel
    measured=count*(stated)**2
    coverage=int(visible.sum())/count
    px,valid=luminance_from_frame(frame)
    return {
        "title":"Known-area calibration check","annotation":polygon.tolist(),
        "statistics":{
            "known_area_mm2":determined,"current_sampled_area_mm2":rounded(measured,6),
            "inferred_mm_per_pixel":rounded(inferred,6),"recorded_mm_per_pixel":stated,
            "measured_fraction":rounded(coverage,5),"grid_pixels":count,
        },
        "decision":{"usable":coverage>=minimum,"reason":"The reference area is supported." if coverage>=minimum else "The known area has insufficient measured coverage."},
    }, {"main":px,"support":valid,"selection":visible}


def _stored_deckle_edges(store, workspace_id, capture_id, frame, params):
    """Load the actually saved deckle edge columns for the rows on this line."""
    raw = params.get("deckle_result_id")
    if raw in (None, ""):
        return None
    try:
        result = store.find_result(raw)
    except (MissingRecord, InputError, TypeError) as exc:
        raise InputError("Choose a saved Deckle margin trace for this section line.") from exc
    if result.operation != "deckle-margin":
        raise InputError("The selected saved finding is not a Deckle margin trace.")
    if result.workspace_id != workspace_id:
        raise InputError("Choose a Deckle margin trace saved in this survey.")
    stored_capture = store.find_capture(capture_id)
    source_capture = store.find_capture(result.captures[0])
    if (source_capture.width, source_capture.height) != (stored_capture.width, stored_capture.height):
        raise InputError("The saved deckle trace was measured on a different image grid.")
    if abs(source_capture.measurement.mm_per_pixel/stored_capture.measurement.mm_per_pixel-1) > .005:
        raise InputError("The saved deckle trace uses a different recorded scale.")
    if source_capture.measurement.orientation != stored_capture.measurement.orientation:
        raise InputError("The saved deckle trace has a different image orientation.")
    report = result.report
    if report.get("edge_choice") not in EDGE_CHOICE_TITLES:
        raise InputError("The saved deckle finding does not record its adopted edge choice.")
    edge_by_row = {}
    for item in report.get("edge_rows", []):
        if not isinstance(item, dict):
            continue
        row = item.get("original_row")
        column = item.get("outer_sheet_column")
        if isinstance(row, int) and isinstance(column, int):
            edge_by_row[row] = column
    if not edge_by_row:
        raise InputError("The saved deckle finding contains no measured edge rows.")
    return {
        "result_id": result.id, "edge_choice": report["edge_choice"],
        "edge_choice_label": report.get("edge_choice_label") or EDGE_CHOICE_TITLES[report["edge_choice"]],
        "edge_by_row": edge_by_row,
    }


def distance_read(frame, params, store=None, capture_id=None, workspace_id=None):
    points=image_points(params.get("points"),frame.shape,"Measured route points",2,27)
    unit=frame.metadata.mm_per_pixel
    spacing=value_range(params.get("spacing_mm",max(.002,unit)),"Check interval (mm)",.002,100)
    data,valid=luminance_from_frame(frame)
    trajectory=along_line(points,spacing/unit,frame.metadata.mm_per_pixel)
    values,samples=sample(data,valid,trajectory.pixels)
    valid_path=np.isfinite(values)
    length=float(trajectory.length)
    indices=trajectory.segment
    segments=[]
    for idx,length_px in enumerate(np.linalg.norm(np.diff(points,axis=0),axis=1)):
        focus=indices==idx
        count=int(focus.sum())
        kept=int((focus & valid_path).sum())
        segments.append({
            "segment":idx+1,"length_mm":rounded(length_px*unit,5),"stations":count,
            "observed":kept,"support_fraction":rounded(kept/count,5) if count else None,
        })
    deckle = _stored_deckle_edges(store, workspace_id, capture_id, frame, params) if store is not None else None
    stations = []
    runs = []
    continuity = None
    if deckle is not None:
        minimum_continuous = value_range(params.get("minimum_continuous_mm",2.0),
                                         "Minimum continuous deckle length (mm)",.001,10000)
        rows_per_station = np.rint(trajectory.pixels[:, 1]).astype(int)
        edge_by_row = deckle["edge_by_row"]
        run_start = None
        run_length = 0.0
        measured_pairs = 0
        height = frame.shape[0]
        for station, row in enumerate(rows_per_station):
            row = int(np.clip(row, 0, height - 1))
            edge_column = edge_by_row.get(row)
            measured = edge_column is not None
            stations.append({
                "station": int(station), "original_row": int(row),
                "distance_mm": rounded(trajectory.distances[station],5),
                "saved_edge_column": edge_column, "measured": bool(measured),
            })
            if measured:
                measured_pairs += 1
                if run_start is None:
                    run_start = station
                    run_length = 0.0
                elif station:
                    run_length += float(trajectory.distances[station]-trajectory.distances[station-1])
            elif run_start is not None:
                runs.append({"first_station": run_start, "last_station": station-1,
                             "length_mm": rounded(run_length,5)})
                run_start = None
                run_length = 0.0
        if run_start is not None:
            runs.append({"first_station": run_start, "last_station": len(rows_per_station)-1,
                         "length_mm": rounded(run_length,5)})
        longest = max((item["length_mm"] for item in runs), default=0.0)
        usable = longest >= minimum_continuous
        continuity = {
            "deckle_result_id": deckle["result_id"], "edge_choice": deckle["edge_choice"],
            "edge_choice_label": deckle["edge_choice_label"],
            "total_stations": len(rows_per_station), "measured_edge_stations": measured_pairs,
            "continuous_runs": runs, "longest_continuous_mm": rounded(longest,5),
            "minimum_continuous_mm": rounded(minimum_continuous,5),
            "decision": {
                "usable": bool(usable),
                "reason": ("The longest run of consecutive measured edge stations meets the mounting requirement."
                           if usable else
                           "The deckle evidence breaks before the required continuous length; separate measured runs are not joined."),
            },
        }
    statistics={"distance_mm":rounded(length,5),"stations":len(values),"observed":int(valid_path.sum())}
    if continuity is not None:
        statistics.update({
            "measured_edge_stations": continuity["measured_edge_stations"],
            "longest_continuous_mm": continuity["longest_continuous_mm"],
            "minimum_continuous_mm": continuity["minimum_continuous_mm"],
        })
    report={
        "title":"Measured section distance",
        "annotation":points.tolist(),"statistics":statistics,
        "segments":segments,"legend":"Sheet length comes from the stored source scale. Measurements with no detector support are displayed separately.",
    }
    if continuity is not None:
        report["deckle_continuity"]=continuity
        report["decision"]=continuity["decision"]
        report["edge_stations"]=stations
        report["legend"]=("Sheet length comes from the stored source scale. The deckle length uses saved edge columns "
                          "read one original row per station; broken evidence stays in separate continuous runs.")
    return report, {"main":data,"support":valid}
