"""
Clip loading + temporal filtering for the chest-motion detector.

Trimmed to what breathing_sota.py actually uses. The earlier version also held
ROI helpers, an EVM/flow/framediff analyser and a warp-based stabiliser; those
belonged to detectors that were measured and superseded (see the rejected-
approaches table in the results README) and have been removed. In particular
`stabilize_clip` is deliberately gone: it cancelled drone motion by resampling
every frame, and bilinear interpolation is a low-pass filter that erased the
sub-pixel signal we are trying to measure. breathing_sota moves the analysis
WINDOW by whole pixels instead, which loses no information.
"""
import os
import glob
import numpy as np
import cv2

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


# ----------------------------------------------------------------------- IO
def load_clip(path, max_frames=None, resize_width=None, fps=None, start_sec=0.0):
    """Load a video file OR a folder of frames.

    Returns gray[F,H,W] float32 in 0..1, color[F,H,W,3] uint8 (BGR), fps.
    For an image folder the fps is unknown, so it MUST be passed via `fps`.

    `start_sec` drops the opening seconds - a drone clip usually begins while
    the aircraft is still flying INTO position, and that approach is gross
    camera translation that would dominate any breathing-band measurement.
    """
    frames = []
    if os.path.isdir(path):
        files = sorted(f for f in glob.glob(os.path.join(path, "*"))
                       if f.lower().endswith(IMG_EXT))
        for f in files:
            im = cv2.imread(f)
            if im is not None:
                frames.append(im)
        src_fps = fps
    else:
        cap = cv2.VideoCapture(path)
        src_fps = fps or (cap.get(cv2.CAP_PROP_FPS) or None)
        while True:
            ok, im = cap.read()
            if not ok:
                break
            frames.append(im)
        cap.release()
    if not frames:
        raise SystemExit(f"no frames read from {path}")
    if not src_fps or src_fps <= 0:
        raise SystemExit("fps unknown - pass --fps for an image folder")
    if start_sec:
        skip = int(round(start_sec * src_fps))
        if skip >= len(frames):
            raise SystemExit(f"start_sec={start_sec} skips past the end "
                             f"({len(frames)} frames)")
        frames = frames[skip:]
    if max_frames:
        frames = frames[:max_frames]
    if resize_width and frames[0].shape[1] > resize_width:
        s = resize_width / frames[0].shape[1]
        frames = [cv2.resize(c, (resize_width, int(round(c.shape[0] * s))))
                  for c in frames]
    color = np.stack(frames)
    gray = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
                     for c in frames]).astype(np.float32) / 255.0
    return gray, color, float(src_fps)


# ---------------------------------------------------------------------- DSP
def temporal_bandpass_fft(data, fps, band):
    """Zero every temporal frequency outside `band`, along axis 0."""
    lo, hi = band
    F = data.shape[0]
    fft = np.fft.rfft(data, axis=0)
    fr = np.fft.rfftfreq(F, d=1.0 / fps)
    keep = (fr >= lo) & (fr <= hi)
    fft[~keep] = 0
    return np.fft.irfft(fft, n=F, axis=0)


def bandpass(sig, fps, band):
    """Butterworth band-pass (scipy); FFT brick-wall fallback if scipy is absent.

    The low cut-off matters more than it looks: residual camera drift piles
    energy just above DC, and admitting it destroys the separation between a
    breathing casualty and a corpse.
    """
    lo, hi = band
    hi = min(hi, 0.99 * fps / 2.0)                  # stay below Nyquist
    try:
        from scipy.signal import butter, filtfilt, detrend
        s = detrend(np.asarray(sig, float))
        b, a = butter(2, [lo / (fps / 2), hi / (fps / 2)], btype="band")
        return filtfilt(b, a, s)
    except Exception:
        s = np.asarray(sig, float)
        return temporal_bandpass_fft(s - s.mean(), fps, (lo, hi))
