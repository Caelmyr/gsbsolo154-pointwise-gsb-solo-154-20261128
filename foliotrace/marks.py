"""Paper watermark, stock speck and aligned fold-light observations."""

import numpy as np
from scipy.ndimage import binary_dilation, label

from .chains import transmitted
from .colour import local_average, luminance_from_frame
from .cover import area_mm2, share, summaries
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


def watermark(frame, params):
    light, original = transmitted(frame)
    outline, zone = read_polygon(params.get("points"),frame.shape)
    diameter = value_range(params.get("reference_radius",9),"Nearby paper reference radius",1,35)
    threshold = value_range(params.get("minimum_mark_contrast",.10),"Contrast against nearby paper",.005,.9)
    smallest = integer(params.get("minimum_pixels",7),"Smallest visible watermark component",2,50000)
    background, stable = local_average(light, original, diameter, .9)
    visible = zone & original & stable
    relief = light-background
    mapped, count = label(visible & (relief>=threshold))
    sizes = np.bincount(mapped.ravel(),minlength=count+1)
    eligible = (mapped>0) & (sizes[mapped]>=smallest)
    rows = summaries(mapped*eligible, relief, frame.metadata.mm_per_pixel, smallest, 70)
    uncertain = binary_dilation(~visible)
    for item in rows:
        item["reaches_unmeasured_edge"] = bool(((mapped==item["patch"]) & uncertain).any())
    return {
        "title":"Watermark window","annotation":outline.tolist(),
        "statistics":{"native_window_pixels":int(visible.sum()),"bright_mark_pixels":int(eligible.sum()),
                      "mark_regions":len(rows),"mark_area_mm2":rounded(area_mm2(eligible.sum(),frame.metadata.mm_per_pixel),6)},
        "marks":rows,"legend":"Observed transmitted brightness departures; these regions are optical watermark candidates.",
    },{"main":np.where(visible,relief,np.nan),"support":visible,"selection":eligible,"uncertain":zone&~visible}


def fibre_specks(frame, params):
    light, native = transmitted(frame)
    outline, zone = read_polygon(params.get("points"),frame.shape)
    radius = value_range(params.get("reference_radius",6),"Stock reference radius",1,30)
    dark = value_range(params.get("minimum_dark_departure",.12),"Required dark fibre departure",.006,.9)
    lower = integer(params.get("minimum_pixels",4),"Smallest stock speck",2,50000)
    upper = integer(params.get("maximum_pixels",85),"Largest stock speck",lower,60000)
    average, known = local_average(light,native,radius,.9)
    checked = known & zone & native
    delta = average-light
    found,count = label(checked & (delta>=dark))
    sizes = np.bincount(found.ravel(),minlength=count+1)
    retain = (found>0) & (sizes[found]>=lower) & (sizes[found]<=upper)
    rows = summaries(found*retain,delta,frame.metadata.mm_per_pixel,lower,70)
    return {
        "title":"Dense fibre specks","annotation":outline.tolist(),
        "statistics":{"original_paper_pixels":int(checked.sum()),"speck_regions":len(rows),"dark_speck_pixels":int(retain.sum()),
                      "speck_fraction":share(retain.sum(),checked.sum())},
        "specks":rows,
        "legend":"Local dark original inclusions with a bounded optical area, separate from large printed or drawn regions.",
    },{"main":np.where(checked,delta,np.nan),"support":checked,"selection":retain,"uncertain":zone&~checked}


def paired_fold(first, second, params):
    a, a_native = transmitted(first)
    if second.metadata.light_mode not in ("reflected","raking"):
        raise InputError("Choose a reflected or raking-light photograph for the second view.")
    error = abs(first.metadata.mm_per_pixel/second.metadata.mm_per_pixel-1)
    if first.shape != second.shape or error>.005:
        raise InputError("Use paper photographs already on the same original scale and grid.")
    b, b_native = luminance_from_frame(second)
    outline, zone = read_polygon(params.get("points"),first.shape)
    radius = value_range(params.get("reference_radius",6),"Paper texture comparison radius",1,25)
    minimum = value_range(params.get("minimum_optical_difference",.14),"Minimum difference in local response",.005,.9)
    aa, okay_a = local_average(a,a_native,radius,.88)
    bb, okay_b = local_average(b,b_native,radius,.88)
    supported = zone & a_native & b_native & okay_a & okay_b
    delta = (b-bb)-(a-aa)
    marked = supported & (np.abs(delta)>=minimum)
    groups,count = label(marked)
    return {
        "title":"Fold-light comparison","annotation":outline.tolist(),
        "statistics":{"paired_original_pixels":int(supported.sum()),"different_light_pixels":int(marked.sum()),
                      "marked_regions":int(count),"local_response_share":share(marked.sum(),supported.sum())},
        "regions":summaries(groups,delta,first.metadata.mm_per_pixel,5,70),
        "legend":"Local transmitted and surface light departures on the same sheet, recorded independently of uniform exposure.",
    },{"main":np.where(supported,delta,np.nan),"support":supported,"selection":marked,"uncertain":zone&~supported}
