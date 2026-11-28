"""Pre-creased sheet fold reconstruction.

The sheet is described as a row of equal-width panels separated by the
pre-creased bright lines the user confirmed on the transmitted view.  Each
crease carries a single mountain/valley mark made against the original recto
face.  A fold turns one contiguous block of the current stack about one crease
line; every layer crossing the hinge must own that crease unused and the actual
bend must agree with its mark.

The search only returns a sequence that consumes *every* declared crease and
finishes as one stack.  When no such sequence exists the caller is told so and
no fold steps are emitted.
"""

from dataclasses import dataclass

from .values import InputError, integer, member, rounded, sequence, text_value, value_range

VALLEY = "valley"
MOUNTAIN = "mountain"
MARKS = (VALLEY, MOUNTAIN)
BENDS = ("up", "down")
SIDES = ("left", "right")
FACES = ("recto", "verso")


@dataclass(frozen=True)
class Layer:
    panel: int
    orient: int          # 0 = original recto face toward the observer, 1 = reversed
    left_crease: object  # crease id on the layer's current left edge, None at a sheet edge
    right_crease: object


def _initial_layers(panel_count):
    return {
        panel: (Layer(panel, 0, f"c{panel}" if panel else None,
                      f"c{panel + 1}" if panel < panel_count - 1 else None),)
        for panel in range(panel_count)
    }


def _flip(layer):
    return Layer(layer.panel, 1 - layer.orient, layer.right_crease, layer.left_crease)


def parse_creases(payload, panel_count):
    """Validate the user-confirmed crease list and return ordered (id, mark)."""
    entries = sequence(payload, "Pre-creased lines", panel_count - 1, panel_count - 1)
    parsed = []
    seen = set()
    for index, item in enumerate(entries):
        if not isinstance(item, dict):
            raise InputError("Each pre-creased line needs a position and a mountain/valley mark.")
        crease_id = text_value(item.get("id", f"c{index + 1}"), "Crease id", 24)
        if crease_id in seen:
            raise InputError("Crease ids must be unique.")
        seen.add(crease_id)
        boundary_value = item.get("boundary", item.get("position", index + 1))
        position = integer(boundary_value, "Crease boundary", 1, panel_count - 1)
        mark = member(item.get("mark"), MARKS, "Mountain/valley mark")
        parsed.append({"id": crease_id, "boundary": position, "mark": mark,
                       "x": item.get("x"), "label": item.get("label", crease_id)})
    boundaries = sorted(item["boundary"] for item in parsed)
    if boundaries != list(range(1, panel_count)):
        raise InputError("The confirmed creases must be exactly the boundaries between adjacent panels.")
    return parsed


def parse_sites(payload):
    entries = sequence(payload, "Face inspection sites", 0, 12)
    sites = []
    for index, item in enumerate(entries):
        if not isinstance(item, dict):
            raise InputError("Each inspection site needs a panel and a face label.")
        name = text_value(item.get("name", f"site-{index + 1}"), "Inspection site name", 60)
        panel = integer(item.get("panel"), "Inspection panel", 0, 100000)
        face = member(item.get("face", "recto"), FACES, "Inspection face")
        x = value_range(item.get("x", 0.5), "Inspection x within panel", 0.0, 1.0)
        y = value_range(item.get("y", 0.5), "Inspection y across sheet", 0.0, 1.0)
        sites.append({"name": name, "panel": panel, "face": face, "x": x, "y": y,
                      "colour": _parse_colour(item.get("expected_rgb"), name),
                      "tolerance": _parse_tolerance(item.get("tolerance")),
                      "origin": item.get("origin")})
    return sites


def _parse_colour(value, name):
    if value is None:
        return None
    channels = sequence(value, f"Expected RGB for {name}", 3, 3)
    return [integer(channel, "RGB channel", 0, 255) for channel in channels]


def _parse_tolerance(value):
    if value is None:
        return [12, 12, 12]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        single = integer(value, "Per-channel tolerance", 0, 255)
        return [single, single, single]
    channels = sequence(value, "Per-channel tolerance", 3, 3)
    return [integer(channel, "Tolerance channel", 0, 255) for channel in channels]


def try_fold(stacks, boundary, side, bend, marks, used):
    """Attempt one fold about the grid boundary (integer between two panels)."""
    hinge_lo = boundary - 1
    positions = sorted(stacks)
    if side == "right":
        moving = [q for q in positions if q > hinge_lo]
        stay = [q for q in positions if q <= hinge_lo]
    else:
        moving = [q for q in positions if q <= hinge_lo]
        stay = [q for q in positions if q > hinge_lo]
    if not moving or not stay:
        return None
    if moving != list(range(moving[0], moving[-1] + 1)):
        return None
    reflected = [2 * boundary - 1 - q for q in moving]
    stay_set = set(stay)
    if any(abs(r - round(r)) > 1e-9 or int(round(r)) not in stay_set for r in reflected):
        return None
    hinge_column = min(moving) if side == "right" else max(moving)
    consumed = set()
    for layer in stacks[hinge_column]:
        edge = layer.left_crease if side == "right" else layer.right_crease
        if edge is None:
            continue
        if edge in used:
            return None
        face_sign = 1 if layer.orient == 0 else -1
        bend_sign = (1 if bend == "up" else -1) * face_sign
        wanted = VALLEY if bend_sign == 1 else MOUNTAIN
        if marks[edge] != wanted:
            return None
        consumed.add(edge)
    new_stacks = dict(stacks)
    for q in moving:
        del new_stacks[q]
    for q, reflected_position in zip(moving, reflected):
        target = int(round(reflected_position))
        moved = tuple(_flip(layer) for layer in reversed(stacks[q]))
        base = new_stacks.get(target, ())
        new_stacks[target] = base + moved if bend == "up" else moved + base
    return new_stacks, frozenset(used | consumed), tuple(sorted(consumed))


def _state_key(stacks, used):
    compact = tuple(sorted((position, tuple((layer.panel, layer.orient) for layer in stack))
                           for position, stack in stacks.items()))
    return compact, tuple(sorted(used))


def search(stacks, used, marks, steps, panel_count, dead_ends):
    if len(stacks) == 1:
        return stacks if len(used) == panel_count - 1 else None
    key = _state_key(stacks, used)
    if key in dead_ends:
        return None
    positions = sorted(stacks)
    for hinge_lo, next_position in zip(positions, positions[1:]):
        if next_position != hinge_lo + 1:
            continue
        boundary = hinge_lo + 1
        for side in SIDES:
            for bend in BENDS:
                outcome = try_fold(stacks, boundary, side, bend, marks, used)
                if outcome is None:
                    continue
                new_stacks, new_used, consumed = outcome
                steps.append({"boundary": boundary, "side": side, "bend": bend, "creases": consumed})
                resolved = search(new_stacks, new_used, marks, steps, panel_count, dead_ends)
                if resolved is not None:
                    return resolved
                steps.pop()
    dead_ends.add(key)
    return None


def _site_states(final_stack, sites):
    """Top-of-stack panel and face-up side determine direct top access."""
    only_position = next(iter(final_stack))
    stack = final_stack[only_position]
    states = []
    for site in sites:
        depth = next(index for index, layer in enumerate(stack) if layer.panel == site["panel"])
        layer = stack[depth]
        face_up = "recto" if layer.orient == 0 else "verso"
        is_top = depth == len(stack) - 1
        accessible = is_top and site["face"] == face_up
        reason = (
            "Top of the finished stack; directly contactable from above."
            if accessible else
            "Covered by another layer; reopen the clamp to inspect this site."
            if not is_top else
            f"Top layer faces {face_up}; the marked {site['face']} face is turned downward."
        )
        states.append({**site, "folded_position": only_position, "stack_depth": depth,
                       "stack_height": len(stack), "face_up_after_folding": face_up,
                       "is_top_layer": is_top, "accessible": accessible, "reason": reason})
    return states


def normalize_sites(sites):
    """Accept either raw request sites or sites already parsed once."""
    if sites and all("colour" in site and "tolerance" in site for site in sites):
        return list(sites)
    return parse_sites(sites)


def fold_plan(creases, sites=()):
    """Return a complete fold sequence or an explicit infeasibility report."""
    panel_count = len(creases) + 1
    parsed_creases = parse_creases(creases, panel_count)
    parsed_sites = normalize_sites(sites)
    for site in parsed_sites:
        if site["panel"] >= panel_count:
            raise InputError(f"Inspection site {site['name']} references a panel outside the sheet.")
    marks = {item["id"]: item["mark"] for item in parsed_creases}
    boundary_to_id = {item["boundary"]: item["id"] for item in parsed_creases}
    steps = []
    final = search(_initial_layers(panel_count), frozenset(), marks, steps, panel_count, set())
    if final is None:
        return {
            "feasible": False, "panel_count": panel_count, "creases": parsed_creases,
            "steps": [], "statistics": {"creases_total": panel_count - 1, "creases_used": 0,
                                        "folds": 0, "remaining": panel_count - 1},
            "decision": {"usable": False,
                         "reason": "No fold sequence consumes every pre-creased line under the mountain/valley marks."},
            "sites": [],
        }
    public_steps = []
    used_order = []
    for index, step in enumerate(steps, start=1):
        crease_ids = [boundary_to_id[boundary] for boundary in [step["boundary"]]]
        used_order.extend(step["creases"])
        public_steps.append({
            "step": index, "boundary": step["boundary"], "crease_id": crease_ids[0],
            "side": step["side"], "bend": step["bend"],
            "action": f"Fold the {step['side']} block {step['bend']} about {crease_ids[0]}.",
            "consumed_creases": list(step["creases"]),
        })
    only_position = next(iter(final))
    stack = final[only_position]
    site_states = _site_states(final, parsed_sites)
    exposed = [site["name"] for site in site_states if site["accessible"]]
    covered = [site["name"] for site in site_states if not site["accessible"]]
    return {
        "feasible": True, "panel_count": panel_count, "creases": parsed_creases,
        "steps": public_steps,
        "statistics": {"creases_total": panel_count - 1, "creases_used": len(set(used_order)),
                       "folds": len(public_steps), "remaining": panel_count - 1 - len(set(used_order)),
                       "final_stack_position": only_position, "final_stack_height": len(stack),
                       "sites_exposed": len(exposed), "sites_covered": len(covered)},
        "final_stack": {
            "position": only_position,
            "panels_bottom_to_top": [layer.panel for layer in stack],
            "face_up_bottom_to_top": ["recto" if layer.orient == 0 else "verso" for layer in stack],
        },
        "sites": site_states, "exposed_sites": exposed, "covered_sites": covered,
        "decision": {"usable": True, "reason": "Every pre-creased line is consumed and the sheet ends as one stack."},
    }


def folded_pixel_origin(plan, site):
    """Map an inspection site's original panel point to the folded grid position."""
    panel = site["panel"]
    position = plan["final_stack"]["position"]
    stack = plan["final_stack"]["panels_bottom_to_top"]
    depth = stack.index(panel)
    orient = 0 if plan["final_stack"]["face_up_bottom_to_top"][depth] == "recto" else 1
    within = site["x"] if orient == 0 else 1.0 - site["x"]
    return {
        "panel": panel, "folded_panel_position": position, "within_panel_x": rounded(within, 5),
        "across_sheet_y": rounded(site["y"], 5), "stack_depth": depth,
    }
