"""camera_ctl against a fake serial link: every packet is checked against its row of the FCB-EV9520L
Technical Manual (H-292-100-11) Command List / Inquiry Command List.

Run with pytest, or directly: python tests/test_camera_ctl.py   (needs cv2 + numpy, like the rest)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import visca  # noqa: E402
from pipeline.camera_ctl import CameraControl, CameraError  # noqa: E402
from pipeline.visca_link import ViscaError  # noqa: E402


def h(s):
    return bytes.fromhex(s.replace(" ", ""))


class FakeLink:
    """Records commands; answers inquiries from a table {inquiry packet: reply payload}."""
    def __init__(self, replies=None, refuse=None):
        self.sent, self.replies, self.refuse = [], replies or {}, refuse

    def command(self, packet, **kw):
        if self.refuse == packet:
            raise ViscaError("command not executable")
        self.sent.append(packet)

    def inquiry(self, packet, **kw):
        if packet not in self.replies:
            raise TimeoutError("no answer")
        return self.replies[packet]


def test_packets_match_the_manual():
    assert visca.zoom_direct(0) == h("81 01 04 47 00 00 00 00 FF")
    assert visca.zoom_direct(0x4000) == h("81 01 04 47 04 00 00 00 FF")
    assert visca.focus_auto(True) == h("81 01 04 38 02 FF") and visca.focus_auto(False) == h("81 01 04 38 03 FF")
    assert visca.focus_direct(0x1000) == h("81 01 04 48 01 00 00 00 FF")
    assert visca.focus_one_push() == h("81 01 04 18 01 FF")
    assert visca.icr(visca.ICR_DAY) == h("81 01 04 01 03 FF") and visca.icr(visca.ICR_NIGHT) == h("81 01 04 01 02 FF")
    assert visca.auto_icr(True) == h("81 01 04 51 02 FF") and visca.auto_icr(False) == h("81 01 04 51 03 FF")
    assert visca.stabilizer(True) == h("81 01 04 34 02 FF") and visca.stabilizer(False) == h("81 01 04 34 03 FF")
    assert visca.ae_mode(visca.AE_MODES["auto"]) == h("81 01 04 39 00 FF")
    assert visca.ae_mode(visca.AE_MODES["shutter_priority"]) == h("81 01 04 39 0A FF")
    assert visca.shutter_direct(0x0D) == h("81 01 04 4A 00 00 00 0D FF")
    assert visca.shutter_direct(0x15) == h("81 01 04 4A 00 00 01 05 FF")
    assert visca.exp_comp_on(True) == h("81 01 04 3E 02 FF")
    assert visca.exp_comp_direct(9) == h("81 01 04 4E 00 00 00 09 FF")


def test_inquiries_match_the_manual():
    for got, want in ((visca.zoom_pos_inq(), "81 09 04 47 FF"), (visca.focus_mode_inq(), "81 09 04 38 FF"),
                      (visca.focus_pos_inq(), "81 09 04 48 FF"), (visca.icr_inq(), "81 09 04 01 FF"),
                      (visca.auto_icr_inq(), "81 09 04 51 FF"), (visca.stabilizer_inq(), "81 09 04 34 FF"),
                      (visca.ae_mode_inq(), "81 09 04 39 FF"), (visca.shutter_pos_inq(), "81 09 04 4A FF"),
                      (visca.iris_pos_inq(), "81 09 04 4B FF"), (visca.gain_pos_inq(), "81 09 04 4C FF"),
                      (visca.exp_comp_mode_inq(), "81 09 04 3E FF"), (visca.exp_comp_pos_inq(), "81 09 04 4E FF"),
                      (visca.version_inq(), "81 09 00 02 FF")):
        assert got == h(want), (got.hex(" "), want)


def test_value_tables_match_the_manual():
    S = visca.SHUTTER_SPEEDS                     # manual p.53: 15h = 1/10000 ... 00h = 1/1 (59.94 mode column)
    assert len(S) == 22 and S[0x15] == 10000 and S[0x00] == 1 and S[0x0D] == 500 and S[0x0B] == 250 and S[0x06] == 60
    assert visca.IRIS_F[0x11] == 1.6 and visca.IRIS_F[0x0E] == 2.8 and visca.IRIS_F[0x05] == 14.0
    assert visca.GAIN_DB[0] == 0 and visca.GAIN_DB[0x0F - 1] == 50.0 and visca.GAIN_DB[0x05 - 1] == 14.3
    assert abs(visca.position_to_ratio(0x37B0) - 12.6) < 0.1 and visca.ratio_to_position(1) == 0
    assert visca.ratio_to_position(30) == 0x4000 and visca.ratio_to_position(5) == 0x2A1D


def test_the_six_settings_send_the_right_packets():
    link = FakeLink(replies={visca.zoom_pos_inq(): h("50 00 00 00 00")})       # lens already at 1x
    cam = CameraControl(link=link)
    assert cam.zoom(1) == 1.0
    cam.focus("auto")
    cam.focus("manual", 20000)
    cam.focus("push")
    cam.daynight("day")
    cam.daynight("auto")
    cam.stabilizer(True)
    cam.brightness(2)
    cam.shutter(500)
    cam.shutter("auto")
    assert link.sent == [
        h("81 01 04 47 00 00 00 00 FF"),
        h("81 01 04 38 02 FF"),
        h("81 01 04 38 03 FF"), h("81 01 04 48 04 0E 02 00 FF"),   # 20000 = 0x4E20
        h("81 01 04 38 03 FF"), h("81 01 04 18 01 FF"),
        h("81 01 04 51 03 FF"), h("81 01 04 01 03 FF"),
        h("81 01 04 51 02 FF"),
        h("81 01 04 34 02 FF"),
        h("81 01 04 3E 02 FF"), h("81 01 04 4E 00 00 00 09 FF"),
        h("81 01 04 39 0A FF"), h("81 01 04 4A 00 00 00 0D FF"),
        h("81 01 04 39 00 FF"),
    ]


def test_bad_values_are_refused_before_anything_is_sent():
    link = FakeLink()
    cam = CameraControl(link=link)
    for bad in (lambda: cam.zoom(0.5), lambda: cam.zoom(31), lambda: cam.focus("sideways"),
                lambda: cam.daynight("dusk"), lambda: cam.brightness(8), lambda: cam.brightness(-8),
                lambda: cam.brightness(1.5), lambda: cam.setup({"white_balance": 1})):
        try:
            bad()
            assert False
        except ValueError:
            pass
    assert link.sent == []


def test_a_refusal_becomes_a_clear_error():
    cam = CameraControl(link=FakeLink(refuse=visca.focus_auto(True)))
    try:
        cam.focus("auto")
        assert False
    except CameraError as e:
        assert "refused" in str(e) and "not executable" in str(e)


def test_status_reads_plain_units_and_survives_silence():
    replies = {
        visca.version_inq(): h("50 00 20 07 11 01 02 02"),
        visca.zoom_pos_inq(): h("50 03 07 0B 00"),
        visca.focus_mode_inq(): h("50 03"), visca.focus_pos_inq(): h("50 00 0B 00 0C"),
        visca.icr_inq(): h("50 03"), visca.auto_icr_inq(): h("50 03"),
        visca.stabilizer_inq(): h("50 03"),
        visca.ae_mode_inq(): h("50 0A"), visca.shutter_pos_inq(): h("50 00 00 00 0D"),
        visca.iris_pos_inq(): h("50 00 00 00 0E"), visca.gain_pos_inq(): h("50 00 00 00 02"),
        visca.exp_comp_mode_inq(): h("50 02"), visca.exp_comp_pos_inq(): h("50 00 00 00 09"),
    }
    s = CameraControl(link=FakeLink(replies)).status()
    assert s["model"] == "FCB-EV9520L" and s["zoom"] == 12.6 and s["focus"] == "manual" and s["focus_position"] == 0xB0C
    assert s["daynight"] == "day" and s["stabilizer"] == "off" and s["exposure"] == "shutter_priority"
    assert s["shutter"] == "1/500" and s["iris"] == "F2.8" and s["gain_db"] == 3.6 and s["brightness"] == 2
    silent = CameraControl(link=FakeLink({})).status()                  # nothing answers: no crash, just None
    assert all(v is None for v in silent.values())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
