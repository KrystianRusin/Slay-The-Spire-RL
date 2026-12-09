"""Keep each character's best runs, as recordings to replay (sts2/replay.py).

Best = furthest first, then the run's reward: won, then act reached, then
floor in that act, then reward (elites, HP kept, damage to the boss: which
of two equally far runs played better).

All actors share one folder, one subfolder per character:

    hall_of_fame/Defect/w1-a3-f17-r+0234.51-<seed>.json

The file name holds the run's rank (w won, a act, f floor, r reward), so
ranking a folder is a directory listing, without opening a file. An actor
writes a finished run only if it beats the folder's worst (or the folder isn't
full), then deletes whatever falls below the top SIZE. Actors may do this at
the same moment: a file is written whole under a temporary name and renamed
into place, so no one sees half a file, and deleting a file another actor
already deleted is fine.
"""
import json
import os
import re
import time

SIZE = 5
NAME = re.compile(r"^w(\d)-a(\d+)-f(\d+)-r([+-]\d+\.\d+)-.*\.json$")


def rank(recording):
    """The sort key: bigger is better."""
    return (int(recording.get("outcome") == "victory"), int(recording.get("act") or 0),
            int(recording.get("floor") or 0), float(recording.get("reward") or 0.0))


def file_name(recording):
    won, act, floor, reward = rank(recording)
    seed = re.sub(r"[^A-Za-z0-9_-]", "_", str(recording.get("seed")))
    return f"w{won}-a{act}-f{floor:02d}-r{reward:+08.2f}-{seed}.json"


def rank_of(name):
    """The rank a file name holds, or None for a file that isn't a run (e.g. a temporary one)."""
    match = NAME.match(name)
    if not match:
        return None
    won, act, floor, reward = match.groups()
    return int(won), int(act), int(floor), float(reward)


class HallOfFame:
    def __init__(self, directory, size=SIZE):
        self.directory, self.size = directory, size

    def best(self, character):
        """The character's runs, best first, as (rank, path)."""
        folder = os.path.join(self.directory, character)
        try:
            names = os.listdir(folder)
        except FileNotFoundError:
            return []
        ranked = [(rank_of(n), os.path.join(folder, n)) for n in names]
        return sorted(((r, p) for r, p in ranked if r is not None), reverse=True)

    def consider(self, recording):
        """Keep recording if it's among its character's best. Returns its path, or None."""
        if recording.get("outcome") not in ("victory", "defeat"):
            return None  # cut off (a loop) or broken: not a finished run
        character = recording["character"]
        best = self.best(character)
        if len(best) >= self.size and rank(recording) <= best[-1][0]:
            return None
        folder = os.path.join(self.directory, character)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, file_name(recording))
        temporary = f"{path}.{os.getpid()}.tmp"
        with open(temporary, "w") as f:
            json.dump({**recording, "recorded_at": round(time.time(), 1)}, f)
        os.replace(temporary, path)
        for _, worse in self.best(character)[self.size:]:
            try:
                os.remove(worse)
            except FileNotFoundError:
                pass  # another actor pruned it first
        return path if os.path.exists(path) else None
