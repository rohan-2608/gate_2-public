"""run_gate2.py warns about flags its SOURCE ignores. Run with pytest or directly (needs cv2, like the rest)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_gate2  # noqa: E402


def args(source, **kw):
    base = dict(source=source, zoom=None, no_camera_setup=False, rotate=None, record=None, short_clip=False, start_sec=0.0)
    return argparse.Namespace(**{**base, **kw})


def test_camera_flags_on_a_file_are_called_out():
    f = __file__                                               # any existing file counts as a video file here
    w = run_gate2.unused_flag_warnings(args(f, rotate=270, record="x.mp4", zoom=2.0))
    assert len(w) == 3 and all("only applies to the fcb camera" in m for m in w)
    assert any("--rotate" in m for m in w) and any("--record" in m for m in w) and any("--zoom" in m for m in w)


def test_file_flags_on_the_camera_are_called_out():
    w = run_gate2.unused_flag_warnings(args("fcb", short_clip=True, start_sec=5.0))
    assert len(w) == 2 and all("only applies to a video file" in m for m in w)


def test_no_warnings_when_every_flag_fits():
    assert run_gate2.unused_flag_warnings(args("fcb", rotate=270, record="x.mp4", zoom=1.0, no_camera_setup=True)) == []
    assert run_gate2.unused_flag_warnings(args(__file__, short_clip=True, start_sec=3.0)) == []
    assert run_gate2.unused_flag_warnings(args("fcb")) == []                    # defaults warn about nothing


def test_a_stream_url_gets_both_kinds():
    w = run_gate2.unused_flag_warnings(args("rtsp://cam/stream", rotate=90, short_clip=True))
    assert len(w) == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
