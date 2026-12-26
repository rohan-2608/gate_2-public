"""Spoken prompt for the stand-up test.

DARPA requires all audio communication with casualties to be autonomous, so
the pipeline plays the prompt itself. When the pipeline runs on the base
station, `cmd` sends it to the rover's speaker instead, e.g.
    --speak-cmd "ssh rover espeak-ng {text}"
    --speak-cmd "ssh rover aplay /opt/prompts/stand_up.wav"
({text} is replaced by the shell-quoted prompt).
"""
import os
import shlex
import shutil
import signal
import subprocess
import threading
import time


class Prompt:
    """Plays `text` through a subprocess; wait() blocks until it has played.
    The pipeline keeps working while it plays (the VLM checks), so a thread
    notes the moment it ends - duration is right however late it is asked -
    and calls on_done() then (the mic starts: pipeline/audio.py)."""

    def __init__(self, text, cmd=None, mute=False, on_done=None):
        self.t0 = time.monotonic()
        self._end = None
        self.proc = self._thread = None
        self._on_done = on_done
        if mute:
            self._finished(self.t0)
            return
        if cmd:
            self.proc = subprocess.Popen(cmd.format(text=shlex.quote(text)), shell=True, start_new_session=True)
        else:
            tts = next((t for t in ("say", "espeak-ng", "espeak", "spd-say")
                        if shutil.which(t)), None)
            if tts is None:
                print("WARNING: no text-to-speech found (say / espeak-ng / espeak / spd-say); "
                      "the stand-up prompt was NOT played")
                self._finished(self.t0)
                return
            self.proc = subprocess.Popen([tts, text] + (["--wait"] if tts == "spd-say" else []),
                                         start_new_session=True)
        self._thread = threading.Thread(target=self._played, daemon=True)
        self._thread.start()

    def _played(self):
        self.proc.wait()
        self._finished(time.monotonic())

    def _finished(self, t):
        self._end = t
        if self._on_done is not None:
            self._on_done()

    def cancel(self):
        """Stop speaking now (the casualty is decided without the stand-up test)."""
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)      # the whole speak-cmd pipeline
            except OSError:
                pass

    def done(self):
        return self._end is not None

    def wait(self):
        if self._thread is not None:
            self._thread.join()

    @property
    def duration(self):
        """Seconds the prompt took to play (valid once done())."""
        return (self._end or time.monotonic()) - self.t0
