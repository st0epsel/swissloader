"""maploader piece NAME --at EAST,NORTH   make a landscape of 3 x 3 km around this place
maploader show NAME                    look at it in the browser
maploader check NAME                   test whether its files are complete and valid

Landscapes are in landscapes/, or in the folder MAPLOADER_OUT or --out."""

from __future__ import annotations

import argparse
import functools
import os
import shutil
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOME = Path(__file__).parents[2]


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}

    def __init__(self, *args, data: Path, **kwargs):
        self.data = data
        super().__init__(*args, directory=str(HOME / "viewer"), **kwargs)

    def translate_path(self, path):
        if path.startswith("/data/"):
            name = path[len("/data/") :].split("?")[0]
            return str(self.data / Path(name).name)  # a single folder, nothing above it
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser(prog="maploader", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("--out", type=Path, help="folder of the landscapes",
                   default=os.environ.get("MAPLOADER_OUT") or HOME / "landscapes")  # fmt: skip
    sub = p.add_subparsers(dest="what", required=True)
    make = sub.add_parser("piece", help="make a landscape")
    make.add_argument("name")
    make.add_argument("--at", default="2669650,1204270", help="the middle (LV95)")
    make.add_argument("--replace", action="store_true", help="overwrite an existing one")
    show = sub.add_parser("show", help="look at it in the browser")
    show.add_argument("name")
    show.add_argument("--port", type=int, default=8010)
    show.add_argument("--host", default="127.0.0.1", help="0.0.0.0: also from other computers")
    test = sub.add_parser("check", help="test its files")
    test.add_argument("name")
    a = p.parse_args()
    if Path(a.name).name != a.name or a.name.startswith("."):
        p.error("the name can't be a path")
    folder = a.out.resolve() / a.name
    if a.what == "piece":
        from .build import make as build
        from .format import check
        from .swisstopo import Store

        if folder.exists() and not a.replace:
            p.error(f"{folder} exists already; use --replace to overwrite it")
        east, north = (float(v) for v in a.at.split(","))
        part = folder.with_name(f".{a.name}.part")
        shutil.rmtree(part, ignore_errors=True)
        info = build(Store(HOME / ".cache"), part, east, north, title=a.name)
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
    server = ThreadingHTTPServer((a.host, a.port), functools.partial(Handler, data=folder))
    print(f"http://localhost:{a.port}   (Ctrl + C ends it)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
