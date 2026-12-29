import pytest
from app.pace import Pace, PaceStop, _dirty_mb, _psi_some_avg10

PSI = "some avg10={} avg60=0.00 avg300=0.00 total=1\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=1\n"
MEM = "MemTotal: 16000000 kB\nDirty: {} kB\nWriteback: 0 kB\nNFS_Unstable: 0 kB\n"


class Host:
    """A fake /proc and clock: pressure readings are consumed one per check."""

    def __init__(self, readings):
        self.readings, self.t, self.slept = list(readings), 0.0, []

    def clock(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s

    def reader(self, path):
        if "pressure" in path:               # one reading per check: psi first, then meminfo
            self.cur = self.readings[0] if len(self.readings) == 1 else self.readings.pop(0)
            return PSI.format(self.cur[0])
        return MEM.format(self.cur[1] * 1024)


def test_parsers():
    assert _psi_some_avg10(PSI.format("12.50")) == 12.5
    assert _dirty_mb(MEM.format(2048)) == 2.0
    assert _psi_some_avg10("") is None and _dirty_mb("") is None


def test_rate_cap_spaces_bytes_across_calls():
    h = Host([(0, 0)])
    p = Pace(10, clock=h.clock, sleep=h.sleep, reader=h.reader)
    p.take(10 << 20)
    p.take(10 << 20)                      # 20 MB at 10 MB/s: the second waits ~1s
    assert sum(h.slept) == pytest.approx(1.0)


def test_no_cap_never_sleeps():
    h = Host([(0, 0)])
    Pace(0, clock=h.clock, sleep=h.sleep, reader=h.reader).take(1 << 30)
    assert h.slept == []


def test_pause_until_pressure_clears():
    h = Host([(0, 0), (40, 0), (40, 0), (2, 100)])     # first reading is the constructor's probe
    p = Pace(guard=True, poll=2, clock=h.clock, sleep=h.sleep, reader=h.reader)
    p.wait_clear()
    assert p.pauses == 1 and p.paused_seconds == pytest.approx(4.0)


def test_dirty_pages_alone_pause_too():
    h = Host([(0, 0), (0, 900), (0, 100)])
    p = Pace(guard=True, poll=2, clock=h.clock, sleep=h.sleep, reader=h.reader)
    p.wait_clear()
    assert p.pauses == 1


def test_pressure_that_lasts_stops_the_leg():
    h = Host([(0, 0), (80, 0)])
    p = Pace(guard=True, max_pause=10, poll=2, clock=h.clock, sleep=h.sleep, reader=h.reader)
    with pytest.raises(PaceStop, match="memory pressure"):
        p.wait_clear()


def test_guard_off_without_proc():
    p = Pace(guard=True, reader=lambda path: None)
    assert not p.guard and not p.active and p.as_dict()["guard"].startswith("off: no /proc")
    p.wait_clear()


def test_without_psi_the_dirty_pages_still_guard():
    h = Host([(0, 0), (0, 900), (0, 100)])
    def no_psi(path):
        if "pressure" in path:
            h.reader(path)                   # advance to the next reading
            return None
        return h.reader(path)

    p = Pace(guard=True, poll=2, clock=h.clock, sleep=h.sleep, reader=no_psi)
    assert p.guard and p.as_dict()["guard"].startswith("dirty pages only")
    p.wait_clear()
    assert p.pauses == 1


def test_one_stop_stops_every_later_call():
    h = Host([(0, 0), (80, 0)])
    p = Pace(5, guard=True, max_pause=10, poll=2, clock=h.clock, sleep=h.sleep, reader=h.reader)
    with pytest.raises(PaceStop):
        p.wait_clear()
    h.readings = [(0, 0)]                      # pressure gone: a sibling still must not copy
    with pytest.raises(PaceStop):
        p.wait_clear()
    with pytest.raises(PaceStop):
        p.take(1)
    assert p.as_dict()["stopped"]


def test_the_pause_timer_is_shared_across_calls():
    # each file's wait must not start its own 600 s: the spell is the leg's
    h = Host([(0, 0), (80, 0)])
    p = Pace(guard=True, max_pause=10, poll=2, clock=h.clock, sleep=h.sleep, reader=h.reader)
    with pytest.raises(PaceStop):
        p.wait_clear()
    assert h.t == pytest.approx(10.0)


def test_settings_read_the_knobs():
    from app import config
    s = config.load({"ROLLBACK_OBJECT_CONCURRENCY": "2", "ROLLBACK_OBJECT_MBPS": "50",
                     "ROLLBACK_PRESSURE_GUARD": "off"})
    assert (s.object_concurrency, s.object_mbps, s.pressure_guard) == (2, 50.0, False)
    assert config.load({}).pressure_guard is True
