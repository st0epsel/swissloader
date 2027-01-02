"""Fine tiles along a course, and what other programs call."""

import json
import os
import signal
import subprocess
import sys

import numpy as np
import pytest

from maploader import fine, library

FLAT = lambda x, y: np.zeros(np.shape(x))


def _line(height):
    x = np.arange(500.0, 1500.0, 2.0)
    return np.column_stack([x, np.full(len(x), 1050.0), np.full(len(x), height)])


def test_tiles_follow_the_course_where_it_is_low():
    tiles = fine.along(_line(10.0), (500, 1050), FLAT, 2000.0)
    for x in range(510, 1500, 50):
        assert (x // 100, 10) in tiles  # the line runs in this row
    assert {j for _, j in tiles} == {9, 10, 11}  # 50 m to each side: within 60 m
    high = fine.along(_line(200.0), (500, 1050), FLAT, 2000.0)
    assert high and all(i < 7 for i, _ in high)  # only around the start gate


def test_a_long_course_keeps_the_nearest_tiles():
    x = np.arange(200.0, 4800.0, 5.0)
    wavy = np.column_stack([x, 2500 + 1500 * np.sin(x / 400), np.full(len(x), 5.0)])
    tiles = fine.along(wavy, wavy[0, :2], FLAT, 5000.0)
    assert len(tiles) == fine.MOST
    under = {(int(a // 100), int(b // 100)) for a, b in wavy[:, :2]}
    assert len(set(tiles) - under) < 15  # those at the start, and corners that it cuts
    side = range(1, 49)
    assert all(i in side and j in side for i, j in tiles)  # the rim of the area stays coarse


def test_joined_tiles_have_no_step_between_them():
    b = fine.Blocks([(3, 3), (4, 3), (3, 4)], 1000.0)
    rng = np.random.default_rng(1)
    n = round(b.size / fine.STEP) + 1
    a, east, north = b.join([rng.random((n, n)) for _ in range(3)], fine.STEP)
    # Their common corner is at the edge of all: there the builder takes the coarse terrain.
    assert np.array_equal(a[:-1, -1], east[:-1, 0]) and np.array_equal(a[-1, :-1], north[0, :-1])
    assert b.which(350, 350) == 0 and b.which(450, 350) == 1 and b.which(450, 450) == -1


@pytest.mark.parametrize("east, north, size", [
    (2669650, 1204270, 2500), (2400000, 1204270, 3000), (1204270, 2669650, 3000),
])  # fmt: skip
def test_places_that_cannot_be_made(east, north, size):
    with pytest.raises(ValueError):
        library.asked(east, north, size)


def test_a_failed_build_keeps_what_was_there(tmp_path):
    folder = tmp_path / "a"
    folder.mkdir()
    (folder / "x").write_text("old")
    with pytest.raises(OSError, match="no internet"), library.replacing(folder) as part:
        part.mkdir()
        (part / "x").write_text("half")
        raise OSError("no internet")
    assert (folder / "x").read_text() == "old" and os.listdir(tmp_path) == ["a"]
    with library.replacing(folder) as part:
        part.mkdir()
        (part / "x").write_text("new")
    assert (folder / "x").read_text() == "new" and os.listdir(tmp_path) == ["a"]


def _job(ask):
    run = subprocess.run([sys.executable, "-m", "maploader.cli", "job"], input=json.dumps(ask),
                         capture_output=True, text=True, timeout=60)  # fmt: skip
    return run.returncode, [json.loads(v) for v in run.stdout.splitlines()]


def test_job_says_what_is_wrong(tmp_path):
    ask = {"do": "preview", "folder": str(tmp_path / "a"), "east": 1, "north": 2, "size": 3000}
    code, said = _job(ask)
    assert code == 1 and "Switzerland" in said[-1]["error"] and not os.listdir(tmp_path)


def test_a_stopped_job_leaves_nothing_behind(tmp_path):
    code = """
import sys, time
from maploader import cli, library
def slow(folder, progress, **_):
    with library.replacing(folder) as part:
        part.mkdir(); progress(0.5, "half"); time.sleep(60)
library.preview = slow
sys.argv = ["maploader", "job"]
cli.main()
"""
    run = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE, text=True)  # fmt: skip
    run.stdin.write(json.dumps({"do": "preview", "folder": str(tmp_path / "a")}) + "\n")
    run.stdin.flush()
    assert json.loads(run.stdout.readline())["text"] == "half"
    assert os.listdir(tmp_path)
    run.send_signal(signal.SIGTERM)
    assert run.wait(20) == 1 and not os.listdir(tmp_path)
