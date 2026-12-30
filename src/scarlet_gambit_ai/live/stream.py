"""Low-latency FFmpeg video/OBS stream frame reader (UDP/SRT/RTMP/RTSP/local file)."""

from __future__ import annotations

import contextlib
import os
import subprocess
import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Self

import numpy as np

STD_WIDTH = 1920
STD_HEIGHT = 1080
FRAME_BYTES = STD_WIDTH * STD_HEIGHT * 3


def is_live_url(source: str) -> bool:
    """Return True if source is a network stream URL rather than a local file."""
    lower = source.lower()
    return any(
        lower.startswith(prefix)
        for prefix in ("udp://", "srt://", "rtmp://", "rtsp://", "tcp://", "http://", "https://")
    )


@dataclass
class StreamStatus:
    connected: bool
    frames_received: int
    measured_fps: float
    seconds_since_last_frame: float | None
    elapsed_sec: float
    eof: bool
    exit_code: int | None
    last_error: str


class FrameStream:
    """Reads normalized 1920x1080 RGB24 frames from a video file or live OBS stream via FFmpeg.

    In live-stream mode:
    - A background stdout reader drains FFmpeg continuously so only the newest frame is kept.
    - A background stderr reader surfaces FFmpeg errors/warnings immediately.
    - `poll_frame()` yields heartbeats even before OBS connects so the UI always shows live status.
    """

    def __init__(
        self,
        source: str,
        fps: float = 2.0,
        realtime_file: bool = False,
    ) -> None:
        self.source = source
        self.fps = max(0.25, float(fps))
        self.live = is_live_url(source)
        self.realtime_file = realtime_file and not self.live
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_seq: int = 0
        self._last_frame_mono: float | None = None
        self._frame_times: deque[float] = deque(maxlen=20)
        self._stderr_tail: deque[str] = deque(maxlen=12)
        self._start_mono: float = 0.0
        self._stop_event = threading.Event()
        self._eof = False

    def _build_ffmpeg_cmd(self) -> list[str]:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "warning"]
        if self.live:
            cmd += [
                "-fflags",
                "nobuffer+discardcorrupt",
                "-flags",
                "low_delay",
                "-analyzeduration",
                "2000000",
                "-probesize",
                "2000000",
            ]
            if self.source.lower().startswith("rtsp://"):
                cmd += ["-rtsp_transport", "tcp"]
        elif self.realtime_file:
            cmd += ["-re"]

        src = self.source
        low = src.lower()
        if low.startswith("udp://") and "fifo_size=" not in low:
            sep = "&" if "?" in src else "?"
            src = f"{src}{sep}fifo_size=5000000&overrun_nonfatal=1"
        elif low.startswith("srt://0.0.0.0:") and "mode=" not in low:
            sep = "&" if "?" in src else "?"
            src = f"{src}{sep}mode=listener"
        elif low.startswith("tcp://0.0.0.0:") and "listen=" not in low:
            sep = "&" if "?" in src else "?"
            src = f"{src}{sep}listen=1"

        cmd += [
            "-i",
            src,
            "-vf",
            f"fps={self.fps:.3f},scale={STD_WIDTH}:{STD_HEIGHT}:flags=bilinear",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-an",
            "-sn",
            "pipe:1",
        ]
        return cmd

    def _read_exact(self, n: int) -> bytes | None:
        assert self._proc is not None and self._proc.stdout is not None
        chunks: list[bytes] = []
        remaining = n
        while remaining > 0:
            data = self._proc.stdout.read(remaining)
            if not data:
                return None
            chunks.append(data)
            remaining -= len(data)
        return b"".join(chunks)

    def _stderr_loop(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for raw_line in iter(self._proc.stderr.readline, b""):
            if self._stop_event.is_set():
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line:
                with self._lock:
                    self._stderr_tail.append(line)

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            raw = self._read_exact(FRAME_BYTES)
            if raw is None:
                self._eof = True
                break
            now = time.monotonic()
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((STD_HEIGHT, STD_WIDTH, 3)).copy()
            with self._lock:
                self._latest_frame = arr
                self._latest_seq += 1
                self._last_frame_mono = now
                self._frame_times.append(now)

    def start(self) -> None:
        if not self.live and not os.path.exists(self.source):
            raise FileNotFoundError(f"Video source not found: {self.source}")
        self._start_mono = time.monotonic()
        cmd = self._build_ffmpeg_cmd()
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=FRAME_BYTES * 2,
        )
        self._stderr_thread = threading.Thread(target=self._stderr_loop, daemon=True)
        self._stderr_thread.start()
        if self.live:
            self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._reader_thread.start()

    def status(self) -> StreamStatus:
        now = time.monotonic()
        exit_code = self._proc.poll() if self._proc is not None else None
        with self._lock:
            seq = self._latest_seq
            last_t = self._last_frame_mono
            if len(self._frame_times) >= 2:
                dt = self._frame_times[-1] - self._frame_times[0]
                fps = (len(self._frame_times) - 1) / dt if dt > 1e-3 else 0.0
            else:
                fps = 0.0
            last_err = self._stderr_tail[-1] if self._stderr_tail else ""
        since = (now - last_t) if last_t is not None else None
        return StreamStatus(
            connected=(seq > 0 and (since is None or since < 5.0)),
            frames_received=seq,
            measured_fps=fps,
            seconds_since_last_frame=since,
            elapsed_sec=now - self._start_mono,
            eof=self._eof or (exit_code is not None),
            exit_code=exit_code,
            last_error=last_err,
        )

    def close(self) -> None:
        self._stop_event.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except (OSError, subprocess.SubprocessError):
                with contextlib.suppress(OSError):
                    self._proc.kill()
            self._proc = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        """Yield `(frame_index, timestamp_sec, rgb_1920x1080)` tuples (blocking)."""
        for item in self.events(heartbeat_sec=0.5):
            if item is not None:
                yield item

    def events(self, heartbeat_sec: float = 0.5) -> Iterator[tuple[int, float, np.ndarray] | None]:
        """Yield `(frame_index, timestamp_sec, frame)` on each new frame, or `None` on heartbeat ticks
        when waiting for live stream frames so the caller can display real-time connection status."""
        if self._proc is None:
            self.start()
        t0 = time.monotonic()
        if not self.live:
            idx = 0
            while not self._stop_event.is_set():
                raw = self._read_exact(FRAME_BYTES)
                if raw is None:
                    break
                now = time.monotonic()
                arr = np.frombuffer(raw, dtype=np.uint8).reshape((STD_HEIGHT, STD_WIDTH, 3)).copy()
                with self._lock:
                    self._latest_seq = idx + 1
                    self._last_frame_mono = now
                    self._frame_times.append(now)
                yield idx, idx / self.fps, arr
                idx += 1
            return

        last_seq = 0
        last_hb = time.monotonic()
        while not self._stop_event.is_set():
            frame: np.ndarray | None = None
            seq = last_seq
            with self._lock:
                if self._latest_seq > last_seq and self._latest_frame is not None:
                    frame = self._latest_frame
                    seq = self._latest_seq
            if frame is not None:
                last_seq = seq
                last_hb = time.monotonic()
                yield seq, time.monotonic() - t0, frame
            else:
                st = self.status()
                if st.eof:
                    yield None
                    break
                now = time.monotonic()
                if now - last_hb >= heartbeat_sec:
                    last_hb = now
                    yield None
                time.sleep(0.03)
