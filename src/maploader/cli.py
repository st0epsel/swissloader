"""maploader piece NAME --at EAST,NORTH   make a landscape of 3 x 3 km around this place
maploader show NAME                    look at it in the browser
maploader check NAME                   test whether its files are complete and valid
maploader fly COURSE                   fly along a course of courses/ in the browser
maploader places [NAME ...]            make and measure the test places (1 km² each)
maploader course COURSE                is it about as hard as the coast in AircraftSim?

Landscapes are in landscapes/, or in the folder MAPLOADER_OUT or --out."""

from __future__ import annotations

import argparse
import contextlib
import functools
import math
import os
import shutil
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOME = Path(__file__).parents[2]
COURSES = HOME / "courses"


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}

    def __init__(self, *args, data: Path, course: Path | None = None, **kwargs):
        self.data, self.course = data, course
        super().__init__(*args, directory=str(HOME / "viewer"), **kwargs)

    def translate_path(self, path):
        if path.split("?")[0] == "/course.json":
            return str(self.course or self.data / "no course")
        if path.startswith("/data/"):
            name = path[len("/data/") :].split("?")[0]
            return str(self.data / Path(name).name)  # a single folder, nothing above it
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


def sun(text: str) -> tuple[float, float, float]:
    """East, north, up from degrees clockwise from north and above the horizon."""
    turn, high = (math.radians(float(v)) for v in text.split(","))
    if not 0 < high <= math.pi / 2:
        raise ValueError(text)
    flat = math.cos(high)
    return flat * math.sin(turn), flat * math.cos(turn), math.sin(high)


@contextlib.contextmanager
def alone():
    """One build at a time: each needs up to 4 GB, and a computer without memory stands still."""
    try:
        import fcntl
    except ImportError:  # Windows
        yield
        return
    (HOME / ".cache").mkdir(exist_ok=True)
    with open(HOME / ".cache" / "build.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("waiting for another build to finish", flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def places(p, a):
    from . import places as those
    from .build import make as build
    from .format import check
    from .swisstopo import Store

    known = {v["name"]: v for v in those.load()}
    if wrong := [n for n in a.names if n not in known]:
        p.error(f"not in tests/places.json: {', '.join(wrong)}; there are {', '.join(known)}")
    store, rows = Store(HOME / ".cache"), []
    for name in a.names or known:
        folder = a.out.resolve() / "places" / name
        if a.replace or not folder.exists():
            part = folder.with_name(f".{name}.part")
            shutil.rmtree(part, ignore_errors=True)
            with alone():
                build(store, part, *known[name]["at"], title=known[name]["title"], area=those.SIZE)
            if bad := check(part):
                p.exit(1, f"{name} is not valid:\n" + "\n".join(bad) + "\n")
            shutil.rmtree(folder, ignore_errors=True)
            part.rename(folder)
        rows.append(those.told(name, those.measure(store, folder)))
    print(
        "",
        those.HEAD,
        *rows,
        f"Look at one: maploader --out {a.out / 'places'} show NAME",
        sep="\n",
    )


def main():
    p = argparse.ArgumentParser(prog="maploader", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("--out", type=Path, help="folder of the landscapes",
                   default=os.environ.get("MAPLOADER_OUT") or HOME / "landscapes")  # fmt: skip
    sub = p.add_subparsers(dest="what", required=True)
    make = sub.add_parser("piece", help="make a landscape")
    make.add_argument("name")
    make.add_argument("--at", default="2669650,1204270", help="the middle (LV95)")
    make.add_argument("--size", type=int, default=3000, choices=range(1000, 5001, 1000),
                      metavar="METRES", help="side of the area: 1000 to 5000")  # fmt: skip
    make.add_argument("--sun", type=sun, metavar="AZIMUTH,HEIGHT",
                      help="of the aerial photo [degrees]; if missing: from the photo")  # fmt: skip
    make.add_argument("--replace", action="store_true", help="overwrite an existing one")
    for what, text in (("show", "look at it in the browser"), ("fly", "fly along a course")):
        show = sub.add_parser(what, help=text)
        show.add_argument("name")
        show.add_argument("--port", type=int, default=8010)
        show.add_argument("--host", default="127.0.0.1", help="0.0.0.0: also from other computers")
    hard = sub.add_parser("course", help="how hard is a course?")
    hard.add_argument("name")
    test = sub.add_parser("check", help="test its files")
    test.add_argument("name")
    small = sub.add_parser("places", help="make and measure the test places in tests/places.json")
    small.add_argument("names", nargs="*", help="only these")
    small.add_argument("--replace", action="store_true", help="make those again that are there")
    a = p.parse_args()
    if a.what == "places":
        return places(p, a)
    if Path(a.name).name != a.name or a.name.startswith("."):
        p.error("the name can't be a path")
    file, track = None, None
    if a.what in ("fly", "course"):
        from .course import load

        file = COURSES / f"{a.name}.json"
        if not file.exists():
            p.error(f"there is no course {file}")
        track = load(file)
    folder = a.out.resolve() / (track["landscape"] if track else a.name)
    if a.what == "piece":
        from .build import make as build
        from .format import check
        from .swisstopo import Store

        if folder.exists() and not a.replace:
            p.error(f"{folder} exists already; use --replace to overwrite it")
        east, north = (float(v) for v in a.at.split(","))
        part = folder.with_name(f".{a.name}.part")
        shutil.rmtree(part, ignore_errors=True)
        light = {"sun": a.sun} if a.sun else {}
        store = Store(HOME / ".cache")
        with alone():
            info = build(store, part, east, north, title=a.name, area=float(a.size), **light)
        if bad := check(part):
            p.exit(1, "The result is not valid:\n" + "\n".join(bad) + "\n")
        if folder.exists():
            shutil.rmtree(folder)
        part.rename(folder)
        trees, clear = info["tables"]["trees"]["count"], info["course"]["clear"]
        print(f"{folder}: {trees} trees, the course keeps {clear} m clear")
        return
    if a.what == "check":
        from .format import check

        bad = check(folder)
        print("\n".join(bad) if bad else f"{folder} is valid")
        raise SystemExit(bool(bad))
    if not (folder / "landscape.json").exists():
        p.error(f"there is no landscape {folder}")
    if a.what == "course":
        from .course import Solid, measure, problems, told

        found = measure(track, Solid(folder))
        bad = problems(track, found)
        print(told(found), *(bad or ["about as hard as the coast"]), sep="\n")
        raise SystemExit(bool(bad))
    handler = functools.partial(Handler, data=folder, course=file)
    server = ThreadingHTTPServer((a.host, a.port), handler)
    print(f"http://localhost:{a.port}   (Ctrl + C ends it)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
