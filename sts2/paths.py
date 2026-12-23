"""What lies ahead on an act's map: for each node, the rooms on the paths beyond it."""
import math

COUNTED = ("Monster", "Elite", "RestSite", "Shop", "Treasure", "Unknown")
NEAREST = ("Elite", "RestSite", "Shop")
# For each counted room, the fewest and most any one path holds (in fives);
# then 1 / the distance to the nearest elite, campfire and shop (0: none ahead).
PATH_NUM = (*[f"fewest_{r}" for r in COUNTED], *[f"most_{r}" for r in COUNTED], *[f"near_{r}" for r in NEAREST])
NO_PATHS = (0.0,) * len(PATH_NUM)


def paths_beyond(rows):
    """{(col, row): PATH_NUM values} for every node of a map.

    rows: the host's map, rows of {"col", "row", "type", "children": [{"col", "row"}]}.
    A node itself isn't counted in its own values.
    """
    nodes = {(n["col"], n["row"]): n for row in rows for n in row}
    found = {}  # node -> (fewest, most, nearest)

    def beyond(at):
        if at not in found:
            children = [(c["col"], c["row"]) for c in (nodes.get(at) or {}).get("children") or []]
            ahead = []
            for child in children:
                room = (nodes.get(child) or {}).get("type")
                fewest, most, nearest = beyond(child)
                here = [room == r for r in COUNTED]
                ahead.append(([f + h for f, h in zip(fewest, here)], [m + h for m, h in zip(most, here)],
                              [1 if room == r else d + 1 for r, d in zip(NEAREST, nearest)]))
            if ahead:
                fewest, most, nearest = zip(*ahead)
                found[at] = [min(v) for v in zip(*fewest)], [max(v) for v in zip(*most)], [min(v) for v in zip(*nearest)]
            else:
                found[at] = [0] * len(COUNTED), [0] * len(COUNTED), [math.inf] * len(NEAREST)
        return found[at]

    values = {}
    for at in nodes:
        fewest, most, nearest = beyond(at)
        values[at] = (*[f / 5 for f in fewest], *[m / 5 for m in most], *[1 / d for d in nearest])
    return values
