"""The preview: its own page, and AircraftSim's renderer."""

import functools
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from maploader.cli import Handler, renderer


@pytest.fixture
def game(tmp_path):
    """A folder that looks like AircraftSim."""
    static = tmp_path / "game/src/aircraftsim/viz/static"
    for name, text in (("js/landscape/index.js", "draw"), ("vendor/three/three.module.js", "3")):
        (static / name).parent.mkdir(parents=True)
        (static / name).write_text(text)
    return tmp_path / "game"


def test_finds_the_renderer(game, tmp_path):
    assert renderer(game) == game / "src/aircraftsim/viz/static"
    assert renderer(tmp_path / "elsewhere") is None


def test_serves_page_renderer_and_landscape(game, tmp_path):
    data = tmp_path / "valley"
    data.mkdir()
    (data / "landscape.json").write_text("{}")
    (tmp_path / "secret").write_text("no")
    handler = functools.partial(Handler, data=data, game=renderer(game))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    get = lambda path: urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{path}").read()
    try:
        assert b"main.js" in get("/") and b"Landscape" in get("/main.js")
        assert get("/landscape/index.js") == b"draw"
        assert get("/vendor/three/three.module.js") == b"3"
        assert get("/data/landscape.json?x=1") == b"{}"
        for bad in ("/data/../secret", "/landscape/../../../secret", "/course.json"):
            with pytest.raises(urllib.error.HTTPError):
                get(bad)
    finally:
        server.shutdown()
        server.server_close()
