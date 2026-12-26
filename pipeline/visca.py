"""VISCA bytes for the Sony FCB-EV9520L: only what pipeline/camera_ctl.py uses. No I/O.

Every sequence is a row of the FCB-EV9520L Technical Manual (H-292-100-11), "Command List" /
"Inquiry Command List" (pp. 37-45); the values are from "VISCA Command Setting Values" (p. 53).
Not the ILME-FR7 "VISCA Command List": that is a different camera. Zoom, focus, ICR and stabilizer
are trimmed from ~/fcb_orin/fcb_base_driver/visca.py; the exposure ones are new.

In Sony's notation `8x` is the command header for camera address x (0x81 for address 1) and the
camera answers `y0` (0x90). A command is `8x 01 04 <what> <value> FF`, an inquiry `8x 09 04 <what> FF`.
"""

# --- Addressing ---------------------------------------------------------


def header(address: int = 1) -> int:
    if not 1 <= address <= 7:
        raise ValueError(f"VISCA address must be 1-7, got {address}")
    return 0x80 | address


def _cmd(address, *body) -> bytes:
    return bytes([header(address), 0x01, 0x04, *body, 0xFF])


def _inq(address, *body) -> bytes:
    return bytes([header(address), 0x09, *body, 0xFF])


def _nibbles(value: int, count: int) -> list:
    """(0x1234, 4) -> [1, 2, 3, 4]"""
    return [(value >> (4 * (count - 1 - i))) & 0x0F for i in range(count)]


def parse_nibbles(payload: bytes, count: int) -> int:
    """Value from the low nibbles of `count` data bytes after the 0x50 byte of a completion."""
    if len(payload) < count + 1:
        raise ValueError(f"reply too short: {payload.hex()}")
    value = 0
    for byte in payload[1:count + 1]:
        value = (value << 4) | (byte & 0x0F)
    return value


def parse_byte(payload: bytes) -> int:
    """The single data byte of a mode inquiry (`y0 50 02 FF` -> 2)."""
    if len(payload) < 2:
        raise ValueError(f"reply too short: {payload.hex()}")
    return payload[1]


# --- Zoom ---------------------------------------------------------------

ZOOM_WIDE_END, ZOOM_OPTICAL_TELE_END = 0x0000, 0x4000      # 1x .. 30x optical

#: Optical ratio -> position (manual: "Zoom Ratio and Zoom Position"). Very non-linear: 3x is
#: already 0x2063.
ZOOM_RATIO_TABLE = (
    (1, 0x0000), (2, 0x16A1), (3, 0x2063), (4, 0x2628), (5, 0x2A1D),
    (6, 0x2D13), (7, 0x2F6D), (8, 0x3161), (9, 0x330D), (10, 0x3486),
    (11, 0x35D7), (12, 0x3709), (13, 0x3820), (14, 0x3920), (15, 0x3A0A),
    (16, 0x3ADD), (17, 0x3B9C), (18, 0x3C46), (19, 0x3CDC), (20, 0x3D60),
    (21, 0x3DD4), (22, 0x3E39), (23, 0x3E90), (24, 0x3EDC), (25, 0x3F1E),
    (26, 0x3F57), (27, 0x3F8A), (28, 0x3FB6), (29, 0x3FDC), (30, 0x4000),
)


def _interp(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            return ys[i - 1] + (x - xs[i - 1]) / (xs[i] - xs[i - 1]) * (ys[i] - ys[i - 1])
    return ys[-1]


def ratio_to_position(ratio: float) -> int:
    return int(round(_interp(float(ratio), [r for r, _ in ZOOM_RATIO_TABLE], [p for _, p in ZOOM_RATIO_TABLE])))


def position_to_ratio(position: int) -> float:
    """Inverse of the table; positions past 0x4000 (digital zoom) read as 30."""
    return _interp(int(position), [p for _, p in ZOOM_RATIO_TABLE], [r for r, _ in ZOOM_RATIO_TABLE])


def zoom_direct(position: int, address: int = 1) -> bytes:
    """CAM_Zoom Direct: 8x 01 04 47 0p 0q 0r 0s FF"""
    return _cmd(address, 0x47, *_nibbles(max(ZOOM_WIDE_END, min(ZOOM_OPTICAL_TELE_END, int(position))), 4))


def zoom_pos_inq(address=1):
    return _inq(address, 0x04, 0x47)


# --- Focus --------------------------------------------------------------


def focus_auto(enabled: bool, address: int = 1) -> bytes:
    """CAM_Focus Auto / Manual: 8x 01 04 38 02 | 03 FF"""
    return _cmd(address, 0x38, 0x02 if enabled else 0x03)


def focus_direct(position: int, address: int = 1) -> bytes:
    """CAM_Focus Direct: 8x 01 04 48 0p 0q 0r 0s FF  (0x1000 far/infinity .. 0xF000 near)"""
    return _cmd(address, 0x48, *_nibbles(max(0x0000, min(0xFFFF, int(position))), 4))


def focus_one_push(address: int = 1) -> bytes:
    """CAM_Focus One Push Trigger: 8x 01 04 18 01 FF"""
    return _cmd(address, 0x18, 0x01)


def focus_mode_inq(address=1):
    return _inq(address, 0x04, 0x38)            # -> y0 50 02 (auto) | 03 (manual) FF


def focus_pos_inq(address=1):
    return _inq(address, 0x04, 0x48)


# --- Day / night (IR cut filter) and stabilizer --------------------------

#: Operator names -> CAM_ICR value. "ICR On" REMOVES the filter (night); the manual's naming is the
#: inverse of what people expect.
ICR_DAY, ICR_NIGHT, ICR_NIGHT_COLOR = 0x03, 0x02, 0x04
ICR_NAMES = {ICR_DAY: "day", ICR_NIGHT: "night", ICR_NIGHT_COLOR: "night_color"}


def icr(value: int, address: int = 1) -> bytes:
    """CAM_ICR: 8x 01 04 01 03 (day) | 02 (night) | 04 (night, colour) FF"""
    return _cmd(address, 0x01, value)


def auto_icr(enabled: bool, address: int = 1) -> bytes:
    """CAM_AutoICR: 8x 01 04 51 02 (on) | 03 (off) FF - switch day/night on scene brightness."""
    return _cmd(address, 0x51, 0x02 if enabled else 0x03)


def icr_inq(address=1):
    return _inq(address, 0x04, 0x01)


def auto_icr_inq(address=1):
    return _inq(address, 0x04, 0x51)            # -> 02 (on) | 04 (on, colour) | 03 (off)


def stabilizer(on: bool, address: int = 1) -> bytes:
    """CAM_Stabilizer: 8x 01 04 34 02 (on) | 03 (off) FF"""
    return _cmd(address, 0x34, 0x02 if on else 0x03)


def stabilizer_inq(address=1):
    return _inq(address, 0x04, 0x34)            # -> 02 on, 03 off, 00 hold


# --- Exposure -----------------------------------------------------------

AE_MODES = {"auto": 0x00, "manual": 0x03, "shutter_priority": 0x0A, "iris_priority": 0x0B}


def ae_mode(value: int, address: int = 1) -> bytes:
    """CAM_AE: 8x 01 04 39 00 (full auto) | 03 | 0A (shutter priority) | 0B FF"""
    return _cmd(address, 0x39, value)


def ae_mode_inq(address=1):
    return _inq(address, 0x04, 0x39)


#: Shutter position -> speed in 1/x s (59.94/29.97 mode column; the 50/25 mode differs a little).
SHUTTER_SPEEDS = (1, 2, 4, 8, 15, 30, 60, 90, 100, 125, 180, 250, 350, 500, 725,
                  1000, 1500, 2000, 3000, 4000, 6000, 10000)       # positions 0x00 .. 0x15


def shutter_direct(position: int, address: int = 1) -> bytes:
    """CAM_Shutter Direct: 8x 01 04 4A 00 00 0p 0q FF  (usable in Shutter Priority / Manual)"""
    if not 0 <= position < len(SHUTTER_SPEEDS):
        raise ValueError(f"shutter position must be 0..{len(SHUTTER_SPEEDS) - 1}")
    return _cmd(address, 0x4A, 0x00, 0x00, *_nibbles(position, 2))


def shutter_pos_inq(address=1):
    return _inq(address, 0x04, 0x4A)


#: Iris position -> F-number (0x00 is CLOSE; 0x05 .. 0x11 are F14 .. F1.6).
IRIS_F = {0x11: 1.6, 0x10: 2.0, 0x0F: 2.4, 0x0E: 2.8, 0x0D: 3.4, 0x0C: 4.0, 0x0B: 4.8,
          0x0A: 5.6, 0x09: 6.8, 0x08: 8.0, 0x07: 9.6, 0x06: 11.0, 0x05: 14.0}


def iris_pos_inq(address=1):
    return _inq(address, 0x04, 0x4B)


#: Gain position 0x01 .. 0x0F -> dB (high sensitivity off).
GAIN_DB = (0, 3.6, 7.1, 10.7, 14.3, 17.9, 21.4, 25.0, 28.6, 32.1, 35.7, 39.3, 42.9, 46.4, 50.0)


def gain_pos_inq(address=1):
    return _inq(address, 0x04, 0x4C)


def exp_comp_on(on: bool, address: int = 1) -> bytes:
    """CAM_ExpComp On/Off: 8x 01 04 3E 02 | 03 FF"""
    return _cmd(address, 0x3E, 0x02 if on else 0x03)


def exp_comp_direct(position: int, address: int = 1) -> bytes:
    """CAM_ExpComp Direct: 8x 01 04 4E 00 00 0p 0q FF  (0x00 = -7 steps .. 0x07 = 0 .. 0x0E = +7; 1.5 dB a step)"""
    if not 0 <= position <= 0x0E:
        raise ValueError("exposure compensation position must be 0..14")
    return _cmd(address, 0x4E, 0x00, 0x00, *_nibbles(position, 2))


def exp_comp_mode_inq(address=1):
    return _inq(address, 0x04, 0x3E)


def exp_comp_pos_inq(address=1):
    return _inq(address, 0x04, 0x4E)


# --- Identity -----------------------------------------------------------


def version_inq(address: int = 1) -> bytes:
    """CAM_VersionInq: 8x 09 00 02 FF -> y0 50 00 20 mn pq rs tu vw FF; model 0711 = FCB-EV9520L"""
    return _inq(address, 0x00, 0x02)


def parse_model(payload: bytes) -> int:
    return (payload[3] << 8) | payload[4]


MODEL_FCB_EV9520L = 0x0711

# --- Reply classification -------------------------------------------------

ACK, COMPLETION, ERROR, UNKNOWN = "ack", "completion", "error", "unknown"

ERROR_CODES = {0x01: "message length error", 0x02: "syntax error", 0x03: "command buffer full",
               0x04: "command cancelled", 0x05: "no socket", 0x41: "command not executable"}


def classify(frame: bytes) -> tuple:
    """(kind, payload) of a reply frame `y0 4z FF` ACK, `y0 5z [data] FF` completion, `y0 6z err FF` error."""
    if len(frame) < 3 or frame[-1] != 0xFF:
        return UNKNOWN, b""
    payload = frame[1:-1]
    if not payload:
        return UNKNOWN, b""
    kind = payload[0] & 0xF0
    return (ACK if kind == 0x40 else COMPLETION if kind == 0x50 else ERROR if kind == 0x60 else UNKNOWN), payload


def error_message(payload: bytes) -> str:
    code = payload[1] if len(payload) > 1 else None
    return ERROR_CODES.get(code, f"unknown error code {code!r}")
