"""Write pacing for the 04 object copy: a byte-rate cap, and a pause while this host's memory is
under pressure. The target's SeaweedFS sits on its own host's 01 NFS (loopback): a sustained write
stream there can wedge nfsd in memory reclaim, past any later pause. The pressure check reads this
host's /proc, so it guards the target only when the tool runs on the v0.4 host.
"""
from __future__ import annotations

import threading
import time

CHECK_EVERY = 64 << 20          # bytes read between two pressure checks inside one file
READ_PIECE = 8 << 20            # the most one paced read takes from the source at once
PART_SIZE = 16 << 20            # paced uploads go out in parts this size, as they are read
STALE_AFTER = 20.0              # seconds idle after which a held source GET is reopened by range


class PaceStop(RuntimeError):
    """The host stayed under pressure longer than the pause allows."""


def _psi_some_avg10(text: str) -> float | None:
    for line in text.splitlines():
        if line.startswith("some "):
            for part in line.split()[1:]:
                k, _, v = part.partition("=")
                if k == "avg10":
                    return float(v)
    return None


def _dirty_mb(text: str) -> float | None:
    kb, seen = 0, False
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in ("Dirty", "Writeback", "NFS_Unstable"):
            kb += int(rest.split()[0])
            seen = True
    return kb / 1024 if seen else None


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="ascii") as f:
            return f.read()
    except OSError:
        return None


class Pace:
    """Shared by every copy thread of one leg. Once it stops, every later call raises."""

    def __init__(self, mbps: float = 0.0, *, guard: bool = True, psi_limit: float = 10.0,
                 dirty_mb: float = 192.0, max_pause: float = 600.0, poll: float = 2.0, concurrency: int = 1,
                 clock=time.monotonic, sleep=time.sleep, reader=_read):
        self.concurrency = max(1, concurrency)
        self.rate = mbps * (1 << 20) if mbps > 0 else 0.0
        self.psi_limit, self.dirty_limit, self.max_pause, self.poll = psi_limit, dirty_mb, max_pause, poll
        self._clock, self._sleep, self._reader = clock, sleep, reader
        self._lock = threading.Lock()
        self._next = clock()                       # when the next byte may go, at `rate`
        self._since: float | None = None           # when the current pressure began, for all threads
        self._stopped: str | None = None
        self.pauses, self.paused_seconds = 0, 0.0
        psi, dirty = self._pressure()
        self.guard = guard and (psi is not None or dirty is not None)
        if not guard:
            self.guard_mode = "off"
        elif not self.guard:
            self.guard_mode = "off: no /proc/pressure/memory or /proc/meminfo here"
        elif psi is None:
            self.guard_mode = "dirty pages only: no /proc/pressure/memory here"
        else:
            self.guard_mode = "on"

    @property
    def piece(self) -> int:
        """Bytes per paced read: about 2 s of one thread's share of the cap, so a capped
        thread's sleep stays well under STALE_AFTER and the cap alone does not reopen the source."""
        if not self.rate:
            return READ_PIECE
        return max(64 << 10, min(READ_PIECE, int(self.rate * 2 / self.concurrency)))

    @property
    def active(self) -> bool:
        return bool(self.rate) or self.guard

    def _pressure(self) -> tuple[float | None, float | None]:
        return (_psi_some_avg10(self._reader("/proc/pressure/memory") or ""),
                _dirty_mb(self._reader("/proc/meminfo") or ""))

    def _over(self) -> tuple[float | None, float | None] | None:
        psi, dirty = self._pressure()
        if (psi is not None and psi >= self.psi_limit) or (dirty is not None and dirty >= self.dirty_limit):
            return psi, dirty
        return None

    @property
    def stopped(self) -> bool:
        return self._stopped is not None

    def _check_stopped(self) -> None:
        if self._stopped:
            raise PaceStop(self._stopped)

    def take(self, n: int) -> float:
        """Block until `n` more bytes fit the rate (shared by every copy thread); the seconds slept."""
        self._check_stopped()
        if not self.rate or n <= 0:
            return 0.0
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + n / self.rate
        if start > now:
            self._sleep(start - now)
            return start - now
        return 0.0

    def wait_clear(self) -> bool:
        """Block while the host is under pressure; PaceStop, for every thread, once one
        pressure spell has lasted `max_pause`. True when it waited."""
        self._check_stopped()
        if not self.guard:
            return False
        waited = False
        while True:
            over = self._over()
            now = self._clock()
            with self._lock:
                if over is None:
                    if self._since is not None:
                        self.paused_seconds += now - self._since
                        self._since = None
                    return waited
                if self._since is None:
                    self._since = now
                    self.pauses += 1
                elif now - self._since >= self.max_pause and not self._stopped:
                    psi, dirty = over
                    self._stopped = (f"memory pressure stayed high for {self.max_pause:.0f}s (psi some avg10 "
                                     f"{'n/a' if psi is None else f'{psi:.0f}%'}, dirty+writeback "
                                     f"{'n/a' if dirty is None else f'{dirty:.0f} MB'}): stopped before the "
                                     "target's NFS wedges; re-run once the host is idle")
            self._check_stopped()
            waited = True
            self._sleep(self.poll)

    def as_dict(self) -> dict:
        return {"mbps_cap": self.rate / (1 << 20) if self.rate else None, "guard": self.guard_mode,
                "pauses": self.pauses, "paused_seconds": round(self.paused_seconds, 1),
                "stopped": self._stopped}
