"""Each character's best runs, kept as recordings (sts2/hall_of_fame.py)."""
import json
import os

from sts2.hall_of_fame import HallOfFame, file_name, rank, rank_of


def run(outcome="defeat", act=1, floor=5, reward=10.0, character="Defect", seed=None):
    return {"character": character, "seed": seed or f"s-{outcome}-{act}-{floor}-{reward}", "outcome": outcome,
            "act": act, "floor": floor, "reward": reward, "commands": [{"send": {"action": "end_turn"}}]}


def kept(hall, character="Defect"):
    return [rank_of(os.path.basename(path)) for _, path in hall.best(character)]


def test_further_beats_better_rewarded():
    order = [run(act=1, floor=17, reward=99.0), run(act=2, floor=1, reward=-5.0),
             run(act=2, floor=3, reward=1.0), run(act=2, floor=3, reward=2.0),
             run(outcome="victory", act=3, floor=1, reward=0.0)]
    assert sorted(order, key=rank) == order


def test_the_file_name_holds_the_rank():
    for recording in (run(reward=-12.3), run(outcome="victory", act=3, floor=17, reward=1234.56)):
        assert rank_of(file_name(recording)) == rank(recording)
    assert "/" not in file_name(run(seed="a/b c"))
    assert rank_of("w1-a3-f17-r+0001.00-x.json.123.tmp") is None  # a half-written file isn't a run


def test_it_keeps_the_best_five_per_character(tmp_path):
    hall = HallOfFame(str(tmp_path))
    for floor in range(1, 9):
        hall.consider(run(floor=floor))
    hall.consider(run(character="Silent", floor=1))
    assert [r[2] for r in kept(hall)] == [8, 7, 6, 5, 4]
    assert len(kept(hall, "Silent")) == 1


def test_a_run_no_better_than_the_worst_kept_is_not_written(tmp_path):
    hall = HallOfFame(str(tmp_path), size=2)
    hall.consider(run(floor=5))
    hall.consider(run(floor=6))
    assert hall.consider(run(floor=4)) is None
    assert hall.consider(run(floor=5, seed="other")) is None  # a tie doesn't displace
    assert [r[2] for r in kept(hall)] == [6, 5]


def test_runs_that_didnt_finish_are_not_kept(tmp_path):
    hall = HallOfFame(str(tmp_path))
    assert hall.consider(run(outcome="cut_off", act=3)) is None
    assert kept(hall) == []


def test_the_kept_file_is_the_whole_recording(tmp_path):
    hall = HallOfFame(str(tmp_path))
    recording = run(outcome="victory", act=3, floor=17)
    path = hall.consider(recording)
    with open(path) as f:
        saved = json.load(f)
    assert saved["commands"] == recording["commands"] and saved["seed"] == recording["seed"]
    assert "recorded_at" in saved


def test_actors_sharing_the_folder_keep_one_top_five(tmp_path):
    actors = [HallOfFame(str(tmp_path)) for _ in range(3)]
    for floor in range(1, 13):
        actors[floor % 3].consider(run(floor=floor))
    assert [r[2] for r in kept(actors[0])] == [12, 11, 10, 9, 8]
    assert not [n for n in os.listdir(tmp_path / "Defect") if n.endswith(".tmp")]
