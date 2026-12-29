"""Unit tests for the collapse guard and status sidecar in scripts/push_feed.py.

A pass that produces a small fraction of the previous pass's trips is almost
always an upstream hiccup, not reality. Publishing it empties every consumer's
timetable at once (they filter arrivals already in the past), while keeping the
previous blob costs only freshness — so the daemon skips the upload, reports,
and records the skip in feed/status.json.

Hermetic: the R2 client is a fake, inference is monkeypatched, and no network
or credentials are involved.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from google.transit import gtfs_realtime_pb2

for _k in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
    os.environ.setdefault(_k, "test")

# scripts/ isn't an importable package, so load push_feed.py by path.
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
_spec = importlib.util.spec_from_file_location(
    "push_feed", _ROOT / "scripts" / "push_feed.py"
)
push_feed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(push_feed)


def _make_tu_bytes(n_entities: int, timestamp: int = 1_786_000_000) -> bytes:
    """A minimal but valid TripUpdates protobuf with *n_entities* trips."""
    feed = gtfs_realtime_pb2.FeedMessage()
    feed.header.gtfs_realtime_version = "2.0"
    feed.header.timestamp = timestamp
    for i in range(n_entities):
        ent = feed.entity.add()
        ent.id = f"t{i}"
        ent.trip_update.trip.trip_id = f"{1000 + i}_1_1"
    return feed.SerializeToString()


class _FakeClient:
    """Records put_object calls by key."""

    def __init__(self):
        self.puts: list[dict] = []

    def put_object(self, **kwargs):
        self.puts.append(kwargs)

    def keys(self) -> list[str]:
        return [p["Key"] for p in self.puts]

    def body(self, key: str):
        for put in reversed(self.puts):
            if put["Key"] == key:
                return put["Body"]
        raise KeyError(key)


def _no_network(*args, **kwargs):
    raise ConnectionError("network is off in tests")


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    push_feed.__reset_cache()
    # No test may reach the live alerts API; those that need an answer stub it.
    monkeypatch.setattr(push_feed.requests, "get", _no_network)
    yield
    push_feed.__reset_cache()


def _run_push(monkeypatch, client, n_entities: int, stats: dict | None = None):
    """Drive _push_once with inference stubbed to emit *n_entities* trips."""
    monkeypatch.setattr(push_feed, "_get_vp_bytes", lambda: b"")

    def fake_inference(gtfs_data, model_data, trackers, vp_bytes, **kwargs):
        if kwargs.get("stats") is not None and stats:
            kwargs["stats"].update(stats)
        return _make_tu_bytes(n_entities), b"vp"

    monkeypatch.setattr(push_feed, "run_inference", fake_inference)
    push_feed._push_once(client, {}, {}, {})


# ── _should_publish ──────────────────────────────────────────────────────────

def test_first_push_of_a_run_always_publishes():
    # Nothing to compare against yet — a fresh process must not sit silent.
    assert push_feed._should_publish(None, 0) is True


def test_small_previous_count_disables_the_ratio():
    # Night service: 3 trips one pass, 1 the next is a normal fluctuation, not
    # a collapse, and the ratio would block it.
    assert push_feed._should_publish(3, 1) is True


def test_collapse_is_blocked():
    assert push_feed._should_publish(500, 20) is False


def test_growth_and_mild_shrink_publish():
    assert push_feed._should_publish(500, 600) is True
    assert push_feed._should_publish(500, 400) is True
    # Exactly at the ratio boundary still publishes.
    assert push_feed._should_publish(500, 150) is True


# ── _push_once ───────────────────────────────────────────────────────────────

def test_publishes_feed_and_status(monkeypatch):
    client = _FakeClient()
    _run_push(monkeypatch, client, 500, {"vehicles_in": 300, "vehicles_stale": 2})

    assert push_feed.FEED_KEY in client.keys()
    assert push_feed.VP_FEED_KEY in client.keys()

    status = json.loads(client.body(push_feed.STATUS_KEY))
    assert status["published"] is True
    assert status["entities"] == 500
    assert status["feed_timestamp"] == 1_786_000_000
    assert status["vehicles_in"] == 300
    assert status["vehicles_stale"] == 2


def test_collapsed_pass_keeps_the_previous_blob(monkeypatch):
    client = _FakeClient()
    _run_push(monkeypatch, client, 500)

    collapsed = _FakeClient()
    _run_push(monkeypatch, collapsed, 5, {"vehicles_in": 300, "vehicles_stale": 2})

    # Neither feed was overwritten — consumers keep the last good blob.
    assert push_feed.FEED_KEY not in collapsed.keys()
    assert push_feed.VP_FEED_KEY not in collapsed.keys()

    # …but the skip is visible rather than silent.
    status = json.loads(collapsed.body(push_feed.STATUS_KEY))
    assert status["published"] is False
    assert status["entities"] == 5
    assert "collapsed" in status["detail"]


def test_collapsed_pass_reports_a_warning(monkeypatch):
    events = []
    monkeypatch.setattr(push_feed, "_report", lambda level, attrs: events.append((level, attrs)))
    _run_push(monkeypatch, _FakeClient(), 500)
    _run_push(monkeypatch, _FakeClient(), 5, {"vehicles_in": 300, "vehicles_stale": 2})
    assert [(lvl, a["errorClass"]) for lvl, a in events] == [("warning", "FeedCollapse")]
    assert "collapsed" in events[0][1]["message"]


def test_recovery_publishes_again(monkeypatch):
    client = _FakeClient()
    _run_push(monkeypatch, client, 500)
    _run_push(monkeypatch, client, 5)  # blocked, so the baseline stays at 500

    recovered = _FakeClient()
    _run_push(monkeypatch, recovered, 480)
    assert push_feed.FEED_KEY in recovered.keys()


def test_status_is_rewritten_at_most_once_a_minute(monkeypatch):
    # One of three R2 writes per push, read by no code (/health uses the feed's
    # metadata); at ~10 s cadence a write per push was ~260k Class A ops/month.
    clock = [1000.0]
    monkeypatch.setattr(push_feed.time, "monotonic", lambda: clock[0])
    client = _FakeClient()
    for dt in (0, 10, 40):
        clock[0] += dt
        _run_push(monkeypatch, client, 500)
    assert client.keys().count(push_feed.STATUS_KEY) == 1
    clock[0] += 10
    _run_push(monkeypatch, client, 500)
    assert client.keys().count(push_feed.STATUS_KEY) == 2


def test_status_flips_are_written_at_once(monkeypatch):
    monkeypatch.setattr(push_feed.time, "monotonic", lambda: 1000.0)
    client = _FakeClient()
    _run_push(monkeypatch, client, 500)
    _run_push(monkeypatch, client, 5)    # blocked
    assert json.loads(client.body(push_feed.STATUS_KEY))["published"] is False
    _run_push(monkeypatch, client, 480)  # recovered
    assert json.loads(client.body(push_feed.STATUS_KEY))["published"] is True
    assert client.keys().count(push_feed.STATUS_KEY) == 3


def test_status_write_failure_does_not_break_the_push(monkeypatch):
    class _StatusFails(_FakeClient):
        def put_object(self, **kwargs):
            if kwargs["Key"] == push_feed.STATUS_KEY:
                raise RuntimeError("R2 down")
            super().put_object(**kwargs)

    client = _StatusFails()
    _run_push(monkeypatch, client, 500)
    assert push_feed.FEED_KEY in client.keys()


# ── _load_prev_entities ──────────────────────────────────────────────────────
#
# The guard's baseline used to die with the process, and this process is
# replaced every ~5.5 min. An upstream outage lasting longer than one cycle
# therefore beat the guard outright — the fresh process had no baseline and
# published the empty feed over the good one. These cover the seed that carries
# the baseline across the restart.

class _FakeHead(_FakeClient):
    """A fake R2 that answers HEAD on FEED_KEY with a stamped, aged object."""

    def __init__(self, metadata: dict | None = None, age_sec: float = 5.0, exc=None):
        super().__init__()
        self._metadata = metadata
        self._age_sec = age_sec
        self._exc = exc

    def head_object(self, **kwargs):
        assert kwargs["Key"] == push_feed.FEED_KEY
        if self._exc is not None:
            raise self._exc
        return {
            "LastModified": datetime.now(timezone.utc) - timedelta(seconds=self._age_sec),
            "Metadata": self._metadata,
        }


def test_seeds_the_baseline_from_the_served_feed():
    client = _FakeHead({"entities": "530", "commit": "abc1234"}, age_sec=20)
    assert push_feed._load_prev_entities(client) == 530


def test_stale_served_feed_does_not_seed():
    # Past the window the daemon itself was likely down (a runner gap) and real
    # service may have wound down since — a baseline from another part of the
    # day would block every publish instead of protecting one.
    client = _FakeHead(
        {"entities": "530"}, age_sec=push_feed.COLLAPSE_SEED_MAX_AGE_SEC + 1
    )
    assert push_feed._load_prev_entities(client) is None


def test_missing_or_unreadable_feed_starts_the_guard_cold():
    assert push_feed._load_prev_entities(_FakeHead(exc=RuntimeError("no such key"))) is None
    # Written by a daemon predating the metadata stamp.
    assert push_feed._load_prev_entities(_FakeHead({"commit": "abc1234"})) is None
    assert push_feed._load_prev_entities(_FakeHead(None)) is None
    assert push_feed._load_prev_entities(_FakeHead({"entities": "not-a-number"})) is None


def test_published_feed_carries_its_entity_count(monkeypatch):
    # The seed reads this back with a HEAD, so the stamp must be on the object.
    client = _FakeClient()
    _run_push(monkeypatch, client, 500)

    feed_put = next(p for p in client.puts if p["Key"] == push_feed.FEED_KEY)
    assert feed_put["Metadata"]["entities"] == "500"


def test_published_feed_carries_the_health_stats(monkeypatch):
    # The worker's /health reads these with a HEAD instead of decoding the body.
    client = _FakeClient()
    _run_push(monkeypatch, client, 3)

    meta = next(p for p in client.puts if p["Key"] == push_feed.FEED_KEY)["Metadata"]
    assert meta["feed_timestamp"] == "1786000000"
    assert meta["health_stop_id"] == push_feed.HEALTH_STOP_ID
    assert meta["health_stop_arrivals"] == "0"


def test_stop_arrivals_skips_no_data_updates():
    feed = gtfs_realtime_pb2.FeedMessage()
    feed.header.gtfs_realtime_version = "2.0"
    for i, (stop, rel) in enumerate([("4577", 0), ("4577", 0), ("4577", 2), ("1", 0)]):
        tu = feed.entity.add(id=f"t{i}").trip_update
        tu.trip.trip_id = f"{1000 + i}_1_1"
        stu = tu.stop_time_update.add()
        stu.stop_id = stop
        stu.schedule_relationship = rel

    assert push_feed._stop_arrivals(feed.SerializeToString(), "4577") == 2


def test_seeded_baseline_blocks_an_empty_first_push(monkeypatch):
    # The 2026-08-26 regression: upstream returned no vehicles for ~12 min, the
    # guard held for the first process's whole lifetime, then the restart
    # published the empty feed and /health went 503.
    push_feed._last_published_entities = push_feed._load_prev_entities(
        _FakeHead({"entities": "530"}, age_sec=230)
    )

    restarted = _FakeClient()
    _run_push(monkeypatch, restarted, 0, {"vehicles_in": 0, "vehicles_stale": 0})

    assert push_feed.FEED_KEY not in restarted.keys()
    status = json.loads(restarted.body(push_feed.STATUS_KEY))
    assert status["published"] is False
    assert "collapsed to 0 trips from 530" in status["detail"]


# ── GPS loss (air-raid jamming, operator outage) ──────────────────────────────

def test_gps_loss_publishes_the_collapsed_feed(monkeypatch):
    # 2026-12-27 13:50 UTC: 369 of 414 vehicles froze at once. Holding the old
    # blob would serve predictions made from those frozen positions.
    _run_push(monkeypatch, _FakeClient(), 500, {"vehicles_in": 414, "vehicles_stale": 13})
    client = _FakeClient()
    _run_push(monkeypatch, client, 5, {"vehicles_in": 414, "vehicles_stale": 369})

    feed = next(p for p in client.puts if p["Key"] == push_feed.FEED_KEY)
    assert feed["Metadata"]["gps_lost"] == "1"
    # Written at once, not after the once-a-minute throttle.
    status = json.loads(client.body(push_feed.STATUS_KEY))
    assert status["published"] is True
    assert status["gps_lost"] is True


@pytest.mark.parametrize("vehicles_in, vehicles_stale", [
    (522, 115),  # worst ordinary evening share, 2026-12-24 18:30 UTC
    (15, 15),    # a handful of parked night buses proves nothing
    (0, 0),
])
def test_ordinary_staleness_is_not_gps_loss(monkeypatch, vehicles_in, vehicles_stale):
    client = _FakeClient()
    _run_push(monkeypatch, client, 500,
              {"vehicles_in": vehicles_in, "vehicles_stale": vehicles_stale})
    assert json.loads(client.body(push_feed.STATUS_KEY))["gps_lost"] is False


# ── air-raid check ───────────────────────────────────────────────────────────

GPS_LOST = {"vehicles_in": 414, "vehicles_stale": 369}


def _stub_alert(monkeypatch, payload) -> list:
    """Answer the alerts API with *payload*; returns the list of calls made."""
    calls: list = []

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    def get(url, **kwargs):
        calls.append(url)
        return _Resp()

    monkeypatch.setattr(push_feed.requests, "get", get)
    return calls


def _alert_payload(on) -> dict:
    # The other region says the opposite, so reading the wrong one fails.
    return {"states": {"Львівська область": {"alertnow": on},
                       "Волинська область": {"alertnow": not on}}}


def _feed_metadata(client) -> dict:
    return next(p for p in client.puts if p["Key"] == push_feed.FEED_KEY)["Metadata"]


@pytest.mark.parametrize("on, stamp", [(True, "1"), (False, "0")])
def test_gps_loss_reports_the_alert_state(monkeypatch, on, stamp):
    _stub_alert(monkeypatch, _alert_payload(on))
    client = _FakeClient()
    _run_push(monkeypatch, client, 5, GPS_LOST)

    assert _feed_metadata(client)["air_raid"] == stamp
    assert json.loads(client.body(push_feed.STATUS_KEY))["air_raid"] is on


@pytest.mark.parametrize("payload", [None, {}, {"states": {}}, _alert_payload("false")])
def test_unusable_alert_answer_is_unknown_and_still_publishes(monkeypatch, payload):
    _stub_alert(monkeypatch, payload)
    client = _FakeClient()
    _run_push(monkeypatch, client, 5, GPS_LOST)

    assert "air_raid" not in _feed_metadata(client)
    status = json.loads(client.body(push_feed.STATUS_KEY))
    assert status["air_raid"] is None
    assert status["gps_lost"] is True


def test_alert_api_is_not_asked_while_gps_works(monkeypatch):
    calls = _stub_alert(monkeypatch, _alert_payload(True))
    client = _FakeClient()
    _run_push(monkeypatch, client, 500, {"vehicles_in": 414, "vehicles_stale": 13})

    assert calls == []
    assert json.loads(client.body(push_feed.STATUS_KEY))["air_raid"] is None


def test_small_stale_fleet_gets_the_alert_state_without_gps_loss(monkeypatch):
    # 2026-12-29 21:25 UTC: 18 of 19 vehicles frozen during an alert. Too few to
    # call GPS loss, but the feed was empty and air_raid said nothing.
    _stub_alert(monkeypatch, _alert_payload(True))
    client = _FakeClient()
    _run_push(monkeypatch, client, 0, {"vehicles_in": 19, "vehicles_stale": 18})

    status = json.loads(client.body(push_feed.STATUS_KEY))
    assert status["gps_lost"] is False
    assert status["air_raid"] is True
    assert _feed_metadata(client)["air_raid"] == "1"


def test_alert_api_is_not_asked_without_vehicles(monkeypatch):
    calls = _stub_alert(monkeypatch, _alert_payload(True))
    _run_push(monkeypatch, _FakeClient(), 0, {"vehicles_in": 0, "vehicles_stale": 0})
    assert calls == []


def test_failed_alert_check_is_not_retried_every_push(monkeypatch):
    calls = _stub_alert(monkeypatch, {})
    for _ in range(3):
        _run_push(monkeypatch, _FakeClient(), 5, GPS_LOST)
    assert len(calls) == 1


# ── parallel uploads ─────────────────────────────────────────────────────────

class _BarrierClient(_FakeClient):
    """Each put waits until all three are in flight at once.

    Uploads made one after another would never meet at the barrier, so its
    timeout turns a regression back to serial uploads into a test failure.
    """

    def __init__(self, fail_key: str | None = None):
        super().__init__()
        import threading

        self._barrier = threading.Barrier(3, timeout=5)
        self._fail_key = fail_key

    def put_object(self, **kwargs):
        self._barrier.wait()
        if kwargs["Key"] == self._fail_key:
            raise ConnectionError("R2 write failed")
        super().put_object(**kwargs)


def test_feeds_and_status_upload_concurrently(monkeypatch):
    client = _BarrierClient()
    _run_push(monkeypatch, client, 500)

    assert sorted(client.keys()) == sorted(
        [push_feed.FEED_KEY, push_feed.VP_FEED_KEY, push_feed.STATUS_KEY]
    )


def test_a_failed_feed_upload_fails_the_push(monkeypatch):
    client = _BarrierClient(fail_key=push_feed.VP_FEED_KEY)
    with pytest.raises(ConnectionError):
        _run_push(monkeypatch, client, 500)

    # The other uploads still completed, and the collapse guard did not adopt
    # a trip count the push never fully published.
    assert push_feed.FEED_KEY in client.keys()
    assert push_feed._last_published_entities is None
