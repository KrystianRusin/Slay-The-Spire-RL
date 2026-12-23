"""What lies ahead on the map (sts2/paths.py)."""
from sts2.paths import NO_PATHS, PATH_NUM, paths_beyond


def node(col, row, room, *children):
    return {"col": col, "row": row, "type": room, "children": [{"col": c, "row": r} for c, r in children]}


#  (0,0) -> (0,1) Elite -> (0,2) RestSite -> boss
#        -> (1,1) Shop  -> (0,2)
#                       -> (1,2) Elite    -> boss
MAP = [[node(0, 0, "Monster", (0, 1), (1, 1))],
       [node(0, 1, "Elite", (0, 2)), node(1, 1, "Shop", (0, 2), (1, 2))],
       [node(0, 2, "RestSite", (0, 3)), node(1, 2, "Elite", (0, 3))]]


def at(col, row):
    return dict(zip(PATH_NUM, paths_beyond(MAP)[(col, row)]))


def test_fewest_and_most_are_over_whole_paths():
    start = at(0, 0)
    assert (start["fewest_Elite"], start["most_Elite"]) == (0, 0.2)  # shop then campfire; any other
    assert (start["fewest_RestSite"], start["most_RestSite"]) == (0, 0.2)
    assert start["most_Monster"] == 0  # the node itself isn't ahead


def test_nearest_is_the_shortest_way_to_a_room():
    start = at(0, 0)
    assert (start["near_Elite"], start["near_RestSite"], start["near_Shop"]) == (1, 1 / 2, 1)
    assert at(0, 1)["near_Shop"] == 0


def test_nothing_is_ahead_of_the_last_row():
    assert paths_beyond(MAP)[(0, 2)] == NO_PATHS
