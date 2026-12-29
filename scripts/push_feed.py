"""
GTFS-RT ETA push daemon.

Loads the compact GTFS data and model from R2 once at startup, then on each
iteration:
  1. Fetches live vehicle positions from the upstream GTFS-RT feed.
  2. Runs ETA inference (geometry + GBT tree traversal in native Python).
  3. Pushes the resulting TripUpdates protobuf to R2 as FEED_KEY.

The feeds are served straight off the R2 public custom domain, which edge-caches
them; the Cloudflare Worker (worker/worker.js) only redirects the legacy paths,
answers /health and drives the cron — no inference CPU anywhere in the request
path.

Usage:
    python scripts/push_feed.py              # push once and exit
    python scripts/push_feed.py --loop 10   # push every 10 seconds
    python scripts/push_feed.py --loop 20 --poll 2 --duration 330
                                            # push on each upstream change (at
                                            # least every 20 s) for 5.5 min — CI

Environment (read from .env):
    R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY
    R2_BUCKET       (default: gtfs-lviv)
    GTFS_KEY        (default: worker/gtfs_worker_data.pkl)
    MODEL_KEY       (default: worker/eta_pipeline.pkl)
    FEED_KEY        (default: feed/trip_updates.pb)
    STATUS_KEY      (default: feed/status.json)
    GTFS_RT_URL     upstream vehicle-position feed
    NEW_RELIC_LICENSE_KEY  optional — errors to New Relic (src/nr_events.py)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone

sys.path.insert(0, ".")

import boto3
import requests
from dotenv import load_dotenv
from google.protobuf.message import DecodeError
from google.transit import gtfs_realtime_pb2

from src.inference import run_inference
from src.nr_events import exception_attributes, record_event

load_dotenv()

R2_ACCOUNT_ID       = os.environ["R2_ACCOUNT_ID"]
R2_ACCESS_KEY_ID    = os.environ["R2_ACCESS_KEY_ID"]
R2_SECRET_ACCESS_KEY = os.environ["R2_SECRET_ACCESS_KEY"]
R2_BUCKET           = os.environ.get("R2_BUCKET",   "gtfs-lviv")
GTFS_KEY            = os.environ.get("GTFS_KEY",    "worker/gtfs_worker_data.pkl")
MODEL_KEY           = os.environ.get("MODEL_KEY",   "worker/eta_pipeline.pkl")
FEED_KEY            = os.environ.get("FEED_KEY",    "feed/trip_updates.pb")
VP_FEED_KEY         = os.environ.get("VP_FEED_KEY", "feed/vehicle_positions.pb")
# Cache-Control stamped on every feed object so Cloudflare's edge caches it when
# served via the R2 public custom domain (eta.lad.lviv.ua) — R2 honors the
# object's own header natively, no Cache Rule needed.
#   max-age=3                — fresh window.  Was 10, the whole republish
#                               period, so the edge alone could add up to 10 s
#                               on top of the feed's own age; with pushes now
#                               following upstream within seconds (--poll),
#                               that cache was the largest delay left.  3 s
#                               still collapses every consumer poll inside the
#                               window into one R2 read per edge location.
#   stale-while-revalidate=2 — serve the cached copy instantly for up to 2 s
#                               past expiry while Cloudflare refreshes from R2 in
#                               the background, so a refetch never costs a
#                               request latency; kept short because every
#                               second of it is a second of extra staleness.
#   stale-if-error=60        — if R2 ever 5xxs, keep serving the last good feed
#                               for up to 60 s instead of failing the request.
# (Async stale-while-revalidate is honored on Free/Pro/Business zones.)
FEED_CACHE_CONTROL  = os.environ.get(
    "FEED_CACHE_CONTROL", "public, max-age=3, stale-while-revalidate=2, stale-if-error=60"
)
VP_URL              = os.environ.get(
    "GTFS_RT_URL", "https://track.ua-gis.com/gtfs/lviv/vehicle_position"
)
REQUEST_TIMEOUT = 20

# Stale-on-error fallback for the upstream vehicle-position fetch (mirrors
# timetable-api's getVehiclesLocations). A brief upstream blip shouldn't cost us
# a whole inference cycle, so when a fetch fails after all retries we reuse the
# last feed we successfully decoded — but only while it's still recent, so we
# never publish ETAs computed off badly stale positions.
#
# 90 s rather than the consumer-side 3 min: what we publish are *predictions*
# derived from these positions, and a vehicle's position error grows with the
# age of the fix. A consumer serving a 3-min-old feed is showing arrivals it
# already computed; we would be inventing new ones from positions that moved
# minutes ago — and the two windows chain, since timetable-api caches our output
# on top of this.
#
# This daemon is a single long-lived process (`python scripts/push_feed.py
# --loop 10`), so a module-level cache lives for the whole run and is shared
# across iterations — exactly what we want. (The Cloudflare Worker in
# worker/worker.js can't rely on module state this way, since its isolates are
# ephemeral — but it only reads a pre-computed blob from R2; the upstream fetch
# that needs this fallback happens here, in the daemon.)
STALE_MAX_AGE_MS = 90 * 1000

# Last successfully fetched+decoded VP feed: {"vp_bytes": bytes, "at": int(ms)}.
_vp_cache: dict | None = None

# Small JSON sidecar published next to the feeds, so a consumer can check
# freshness and upstream health with one cheap GET instead of decoding 170 KB of
# protobuf just to read the header timestamp.
STATUS_KEY = os.environ.get("STATUS_KEY", "feed/status.json")

# The three per-push uploads (TripUpdates, VehiclePositions, status.json) go
# out together rather than one after another: each is a round trip from the
# GitHub runner to R2, and in series they took ~2.1 s of a ~5.3 s push.
# boto3 clients are thread-safe; the sessions that create them are not, but
# there is only the one client, made in the main thread.
_UPLOADS = ThreadPoolExecutor(max_workers=3, thread_name_prefix="r2-upload")

# Per-vehicle "stopped since" anchors, carried across daemon runs.
#
# This process is started fresh by every push-feed cron tick (`--loop 10
# --poll 2 --duration 330`, ~5.5 min) so its in-memory trackers die with it. That is fine for
# progress_speed, which only looks one push back, but not for stationary_sec:
# training measures it over a whole day's trajectory (values reach ~4 h), and a
# tracker that resets every 5.5 min could never report more than ~330 s. The
# model would then see a feature range at serving time that it never saw while
# training — precisely on the stopped vehicles the feature exists to catch.
#
# Only the anchors travel, not the whole tracker state: the off-route counters
# are a debounce over consecutive pushes and are meant to restart cold. Anchors
# are absolute timestamps, so a stale one stays correct — a vehicle that really
# has not moved keeps accumulating, and one that moved during a gap clears the
# anchor on its next push (see inference.stationary_seconds).
TRACKER_STATE_KEY = os.environ.get("TRACKER_STATE_KEY", "feed/tracker_state.json")

# Drop anchors older than this on load: past it the vehicle is far more likely
# to have finished its day than to still be sitting at the same stop, and a
# resurrected anchor would report a bogus multi-hour dwell.
TRACKER_STATE_MAX_AGE_SEC = 6 * 3600

# State of the live_v2 model's features (src/live_features.LiveState): the
# network link store and every vehicle's recent feed / position / crossing
# history. Its windows reach back up to 3 h (own previous lap), far beyond one
# ~5.5 min run, so like the anchors above it is carried across runs — as a
# gzipped pickle, since it holds a few thousand small tuples per minute of
# history. A run that cannot load it starts cold: the model then sees missing
# live values (its -1 sentinel) and falls back on the base features until the
# store refills.
LIVE_STATE_KEY = os.environ.get("LIVE_STATE_KEY", "feed/live_state.pkl.gz")
LIVE_STATE_MAX_AGE_SEC = 3 * 3600

# Publishing a collapsed feed is worse than publishing nothing: consumers filter
# out arrivals already in the past, so an empty feed empties every stop at once,
# while the previous blob keeps working for the couple of minutes its
# predictions stay in the future. When a pass produces far fewer trips than the
# one before it, keep the old blob and report — an upstream hiccup then costs
# freshness instead of the whole timetable.
COLLAPSE_MIN_PREV_ENTITIES = 20  # below this the ratio is noise (night service)
COLLAPSE_RATIO = 0.3

# GPS loss: most of the fleet stops sending fresh fixes at once, typically
# jamming during an air-raid alert. Over 2026-12-22..27 the stale share stayed
# under 25% in ordinary service and was 89-100% in outages. The previous blob is
# then built on frozen positions, so the collapse guard steps aside and consumers
# fall back to the timetable.
GPS_LOST_STALE_RATIO = 0.8
GPS_LOST_MIN_VEHICLES = 20  # below this the ratio is noise (night service)

# Air-raid state of the oblast, to tell likely jamming from an operator outage.
# Asked only while most vehicles are stale, and at most once per
# ALERT_CHECK_EVERY_SEC (the API's own max-age). Unlike gps_lost this has no
# minimum fleet size: late in the evening a handful of frozen vehicles leaves an
# empty feed too. Context only: it never decides gps_lost or a publish.
# Docs: https://wiki.ubilling.net.ua/doku.php?id=aerialalertsapi
ALERT_URL = os.environ.get("ALERT_URL", "https://ubilling.net.ua/aerialalerts/")
ALERT_REGION = "Львівська область"
ALERT_CHECK_EVERY_SEC = 60
ALERT_TIMEOUT = 2  # the push waits for the answer, so keep it short
# (monotonic time, answer) of the last check; failures are cached too, so a
# dead API delays one push a minute rather than every one.
_alert_cache: tuple[float, bool | None] | None = None

# The stop /health checks for predicted arrivals (stop code 60, the busiest in
# Lviv). Must match HEALTH_CHECK_STOP_ID in worker/worker.js; the worker only
# trusts the stamped count when the stamped id matches its own.
HEALTH_STOP_ID = os.environ.get("HEALTH_STOP_ID", "4577")

# How stale the served feed may be and still seed the collapse guard at startup
# (see _load_prev_entities). This bounds both sides of one tradeoff: a longer
# window protects a longer upstream outage, and is also the longest a wrongly
# held baseline can keep blocking publishes. Every restart re-seeds from the
# same unchanged blob, so a block persists until the blob ages past this window
# rather than clearing at the next restart.
COLLAPSE_SEED_MAX_AGE_SEC = 900

# Entity count of the last feed actually published, for the collapse guard.
# Seeded from the served feed at startup, because this process is replaced every
# ~5.5 min and a None baseline publishes anything (see _should_publish).
_last_published_entities: int | None = None

# status.json is small (timetable-api reads `gps_lost` from it; /health uses the
# feed's own metadata), yet was one of three R2 writes per push. Rewrite it at most this
# often, except when one of the flags below changes, so a blocked pass shows at once.
STATUS_EVERY_SEC = 60
# (monotonic time, (published, gps_lost, air_raid)) of the last status.json written.
_last_status: tuple[float, tuple[bool, bool, bool | None]] | None = None

def _git_commit() -> str:
    """Short commit of the inference code producing this feed.

    GitHub Actions exposes GITHUB_SHA; local runs fall back to git. Stamped on
    the R2 feed object so the worker's /health can report which revision the
    live predictions came from.
    """
    commit = os.environ.get("GITHUB_SHA", "")
    if not commit:
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip()
        except Exception:  # noqa: BLE001 — version stamp must never break a push
            commit = ""
    return commit[:7] or "unknown"


FEED_COMMIT = _git_commit()


def __reset_cache() -> None:
    """Test seam: drop the cached last-good VP feed so cases stay isolated."""
    global _vp_cache, _last_published_entities, _last_status, _alert_cache
    _vp_cache = None
    _alert_cache = None
    _last_published_entities = None
    _last_status = None


# Tags every New Relic event, so the daemon stays distinguishable from the
# worker (gtfs-eta-worker) in an account shared with other services.
NR_SERVICE = "gtfs-eta-daemon"


def _report(level: str, attributes: dict) -> None:
    """One GtfsEtaDaemonError event to New Relic (no-op without a licence key)."""
    record_event("GtfsEtaDaemonError", {"level": level, **attributes},
                 service=NR_SERVICE, commit=FEED_COMMIT)


def _make_client():
    return boto3.client(
        "s3",
        endpoint_url=f"https://{R2_ACCOUNT_ID}.r2.cloudflarestorage.com",
        aws_access_key_id=R2_ACCESS_KEY_ID,
        aws_secret_access_key=R2_SECRET_ACCESS_KEY,
        region_name="auto",
    )


def _load_resources(client) -> tuple[dict, dict]:
    print(f"Loading GTFS data from R2:{GTFS_KEY}…", flush=True)
    gtfs_data = pickle.loads(
        client.get_object(Bucket=R2_BUCKET, Key=GTFS_KEY)["Body"].read()
    )
    print(f"Loading model from R2:{MODEL_KEY}…", flush=True)
    model_data = pickle.loads(
        client.get_object(Bucket=R2_BUCKET, Key=MODEL_KEY)["Body"].read()
    )
    n_trips  = len(gtfs_data.get("trip_index", {}))
    n_routes = len(gtfs_data.get("route_trips", {}))
    n_trees  = len(model_data.get("trees", []))
    print(f"Ready — {n_trips} trips, {n_routes} routes, {n_trees} trees.", flush=True)
    return gtfs_data, model_data


def _fetch_vp_bytes() -> bytes:
    """Fetch + validate the upstream vehicle-position feed, with backoff.

    Retries transient HTTP and protobuf-decode errors up to 5 times, then
    re-raises the last error. Returns the raw protobuf bytes on success.
    """
    last_exc: Exception | None = None
    for attempt in range(5):
        try:
            resp = requests.get(VP_URL, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            trial = gtfs_realtime_pb2.FeedMessage()
            trial.ParseFromString(resp.content)
            return resp.content
        except (requests.exceptions.RequestException, DecodeError) as exc:
            last_exc = exc
            if attempt == 4:
                break
            time.sleep(0.2 * (2 ** attempt))
            print(f"[warn] VP fetch attempt {attempt + 1} failed: {exc}, retrying…", flush=True)
    assert last_exc is not None  # the loop always sets it before breaking
    raise last_exc


def _get_vp_bytes() -> bytes:
    """Return fresh VP bytes, or the last-good feed during a brief outage.

    On success, caches the bytes with a millisecond timestamp. If the fetch
    fails after all retries, serves the cached feed when it's within
    STALE_MAX_AGE_MS (logging the age); otherwise — older than the window, or
    nothing ever cached — re-raises the original error.
    """
    global _vp_cache
    try:
        vp_bytes = _fetch_vp_bytes()
        _vp_cache = {"vp_bytes": vp_bytes, "at": int(time.time() * 1000)}
        return vp_bytes
    except (requests.exceptions.RequestException, DecodeError) as exc:
        if _vp_cache is not None:
            age_ms = int(time.time() * 1000) - _vp_cache["at"]
            if age_ms <= STALE_MAX_AGE_MS:
                print(
                    f"[warn] VP fetch failed, serving cached feed "
                    f"({round(age_ms / 1000)}s old): {exc}",
                    flush=True,
                )
                return _vp_cache["vp_bytes"]
        raise


def _vp_fingerprint(vp_bytes: bytes) -> bytes:
    """Digest of the feed's vehicle entities, ignoring its header.

    Tells a new upstream snapshot from a repeat of the one already pushed. The
    header is left out because its timestamp alone may move without any vehicle
    moving, which would turn every poll into a push.
    """
    feed = gtfs_realtime_pb2.FeedMessage()
    feed.ParseFromString(vp_bytes)
    # Entity by entity: header is a required field, so the message itself
    # cannot be serialised without it.
    digest = hashlib.sha1()
    for entity in feed.entity:
        digest.update(entity.SerializeToString(deterministic=True))
    return digest.digest()


def _feed_stats(pb_bytes: bytes) -> tuple[int, int]:
    """(header timestamp, entity count) of a serialized FeedMessage."""
    feed = gtfs_realtime_pb2.FeedMessage()
    feed.ParseFromString(pb_bytes)
    return int(feed.header.timestamp), len(feed.entity)


def _stop_arrivals(pb_bytes: bytes, stop_id: str) -> int:
    """How many stop_time_updates predict an arrival at *stop_id*.

    The worker's /health used to work this out itself by walking the whole
    ~200 KB feed in JS, which ran past Cloudflare's free-plan CPU limit at the
    daily peak (100+ killed checks a day). Counted here instead and stamped on
    the blob as metadata, so /health needs only an R2 HEAD. NO_DATA (2) marks
    the stops past the prediction horizon, so it is not an arrival.
    """
    feed = gtfs_realtime_pb2.FeedMessage()
    feed.ParseFromString(pb_bytes)
    return sum(
        1
        for ent in feed.entity
        for stu in ent.trip_update.stop_time_update
        if stu.stop_id == stop_id and stu.schedule_relationship != 2
    )


def _should_publish(prev_entities: int | None, new_entities: int) -> bool:
    """Whether a pass producing *new_entities* trips is safe to publish.

    Blocks only a *collapse* — a fraction of what the previous pass produced —
    and only once the previous pass was big enough for the ratio to mean
    anything. The first push of a run has nothing to compare against and always
    publishes; so does any pass that grows the feed.
    """
    if prev_entities is None or prev_entities < COLLAPSE_MIN_PREV_ENTITIES:
        return True
    return new_entities >= prev_entities * COLLAPSE_RATIO


def _mostly_stale(vehicles_in: int, vehicles_stale: int) -> bool:
    """Whether most of the vehicles seen, however few, have no fresh position."""
    return vehicles_in > 0 and vehicles_stale >= vehicles_in * GPS_LOST_STALE_RATIO


def _gps_lost(vehicles_in: int, vehicles_stale: int) -> bool:
    """Whether the fleet as a whole has stopped reporting fresh positions."""
    return (vehicles_in >= GPS_LOST_MIN_VEHICLES
            and _mostly_stale(vehicles_in, vehicles_stale))


def _air_raid() -> bool | None:
    """Whether an air-raid alert is on in ALERT_REGION; None when unknown.

    Never raises: the answer only explains stale positions, so a failed check must
    not cost the push.
    """
    global _alert_cache
    now = time.monotonic()
    if _alert_cache is not None and now - _alert_cache[0] < ALERT_CHECK_EVERY_SEC:
        return _alert_cache[1]
    alert: bool | None = None
    try:
        resp = requests.get(ALERT_URL, timeout=ALERT_TIMEOUT)
        resp.raise_for_status()
        value = resp.json()["states"][ALERT_REGION]["alertnow"]
        if not isinstance(value, bool):
            raise ValueError(f"unexpected alertnow {value!r}")
        alert = value
    except Exception as exc:  # noqa: BLE001 — unknown is an acceptable outcome
        print(f"[warn] air-raid check failed: {exc!r}", flush=True)
    _alert_cache = (now, alert)
    return alert


def _load_prev_entities(client) -> int | None:
    """Seed the collapse guard with the entity count of the feed being served.

    _should_publish only blocks a collapse when it knows what the previous pass
    produced, and that baseline lived in process memory — but this process is
    replaced every ~5.5 min (`--duration 330`). An upstream outage
    outlasting one cycle therefore beat the guard entirely: the fresh process
    started with no baseline and published the empty feed straight over the good
    one, which is how /health went 503 on 2026-08-26 while the guard had held
    correctly for the preceding four minutes.

    The served blob is the right baseline because it is exactly what a publish
    would overwrite, and its `entities` metadata is written only on a real
    publish — unlike status.json, which also records blocked passes and would
    seed 0 after the first one.

    Ignores a blob older than COLLAPSE_SEED_MAX_AGE_SEC: past that the daemon
    itself was likely down (a runner gap), real service may legitimately have
    wound down since, and a baseline from another part of the day would block
    every publish instead of protecting one. Never raises — an unreadable or
    unstamped object just means the guard starts cold, the previous behaviour.
    """
    try:
        head = client.head_object(Bucket=R2_BUCKET, Key=FEED_KEY)
    except Exception as exc:  # noqa: BLE001 — a cold guard is an acceptable outcome
        print(f"[warn] no collapse baseline carried over: {exc!r}", flush=True)
        return None

    last_modified = head.get("LastModified")
    if last_modified is None:
        return None
    age = (datetime.now(timezone.utc) - last_modified).total_seconds()
    if age > COLLAPSE_SEED_MAX_AGE_SEC:
        print(
            f"[warn] served feed is {round(age)}s old — starting the collapse "
            f"guard cold rather than trusting a stale baseline",
            flush=True,
        )
        return None

    raw = (head.get("Metadata") or {}).get("entities")
    if raw is None:
        return None
    try:
        entities = int(raw)
    except ValueError:
        print(f"[warn] unusable entities metadata {raw!r} on the served feed", flush=True)
        return None

    print(
        f"Collapse guard seeded with {entities} trips from the served feed "
        f"({round(age)}s old).",
        flush=True,
    )
    return entities


def _put_status(client, payload: dict) -> None:
    """Publish the JSON sidecar describing the currently served feed.

    Never raises: the status object is diagnostic, and failing to write it must
    not cost us the feed push it describes.
    """
    global _last_status
    now = time.monotonic()
    state = (payload["published"], payload["gps_lost"], payload["air_raid"])
    if (_last_status is not None and _last_status[1] == state
            and now - _last_status[0] < STATUS_EVERY_SEC):
        return
    try:
        client.put_object(
            Bucket=R2_BUCKET,
            Key=STATUS_KEY,
            Body=json.dumps(payload).encode(),
            ContentType="application/json",
            CacheControl=FEED_CACHE_CONTROL,
        )
        _last_status = (now, state)
    except Exception as exc:  # noqa: BLE001 — diagnostics must not break the push
        print(f"[warn] status.json write failed: {exc!r}", flush=True)


def _load_tracker_state(client) -> dict:
    """Seed trackers with the previous run's stationary anchors.

    Never raises: a missing, unreadable or malformed object just means the
    daemon starts cold, which is the pre-existing behaviour (stationary_sec
    then reads 0 — "moving" — until each vehicle is seen twice).
    """
    try:
        raw = client.get_object(Bucket=R2_BUCKET, Key=TRACKER_STATE_KEY)["Body"].read()
        stored = json.loads(raw)
    except Exception as exc:  # noqa: BLE001 — cold start is an acceptable outcome
        print(f"[warn] no tracker state carried over: {exc!r}", flush=True)
        return {}

    now = time.time()
    trackers: dict = {}

    def _entries(field: str):
        for vid, entry in (stored.get(field) or {}).items():
            try:
                yield vid, (float(entry[0]), float(entry[1]), str(entry[2]))
            except (TypeError, ValueError, IndexError):
                continue

    for vid, anchor in _entries("still"):
        if now - anchor[0] <= TRACKER_STATE_MAX_AGE_SEC:
            trackers.setdefault(
                vid, {"status": "on_route", "off": 0, "on": 0}
            )["still"] = anchor

    # Last projection too, so progress_speed has a previous position on the very
    # first push. Without it every restart published one feed with SPEED_UNKNOWN
    # for every vehicle — the model falling back to route×hour priors for ~3% of
    # served feeds, at a restart every ~5.5 min. Nothing needs to guard staleness
    # here: progress_speed already rejects gaps over _SPEED_MAX_GAP_SEC, so a pos
    # left by a run that died long ago degrades to UNKNOWN exactly as before.
    n_pos = 0
    for vid, pos in _entries("pos"):
        trackers.setdefault(vid, {"status": "on_route", "off": 0, "on": 0})["pos"] = pos
        n_pos += 1

    print(f"[info] carried over {len(trackers)} vehicles "
          f"({n_pos} with a previous position)", flush=True)
    return trackers


def _save_tracker_state(client, trackers: dict) -> None:
    """Persist stationary anchors for the next run. Never raises — losing them
    costs accuracy on stopped vehicles, not the feed."""
    try:
        def _field(name: str) -> dict:
            return {
                vid: [state[name][0], state[name][1], state[name][2]]
                for vid, state in trackers.items()
                if isinstance(state.get(name), tuple)
            }

        client.put_object(
            Bucket=R2_BUCKET,
            Key=TRACKER_STATE_KEY,
            Body=json.dumps({"still": _field("still"), "pos": _field("pos")}).encode(),
            ContentType="application/json",
            CacheControl="no-store",
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] could not persist tracker state: {exc!r}", flush=True)


def _make_live_state(model_data: dict, gtfs_data: dict):
    """The live_v2 model's LiveState, seeded with its static tables."""
    from src.live_features import LiveState, LiveTables, geom_from_worker_data
    live = LiveState(LiveTables.from_dict(model_data.get("live_tables")))
    live.geom = geom_from_worker_data(gtfs_data)
    return live


def _load_live_state(client, live) -> None:
    """Restore the previous run's live state into *live*. Never raises."""
    try:
        raw = client.get_object(Bucket=R2_BUCKET, Key=LIVE_STATE_KEY)["Body"].read()
        blob = pickle.loads(gzip.decompress(raw))
        age = time.time() - float(blob.get("saved_at", 0))
        if age > LIVE_STATE_MAX_AGE_SEC:
            print(f"[warn] live state is {round(age)}s old — starting cold", flush=True)
            return
        live.load(blob.get("state"), live.geom)
        live.prune(time.time())
        print(f"[info] live state carried over ({round(age)}s old): "
              f"{len(live.links)} links, {len(live.veh)} vehicles", flush=True)
    except Exception as exc:  # noqa: BLE001 — cold start is an acceptable outcome
        print(f"[warn] no live state carried over: {exc!r}", flush=True)


def _save_live_state(client, live) -> None:
    """Persist *live* for the next run. Never raises — losing it costs accuracy, not the feed."""
    try:
        now = time.time()
        live.prune(now)
        body = gzip.compress(pickle.dumps({"saved_at": now, "state": live.dump()}, protocol=4),
                             compresslevel=5)
        client.put_object(
            Bucket=R2_BUCKET,
            Key=LIVE_STATE_KEY,
            Body=body,
            ContentType="application/octet-stream",
            CacheControl="no-store",
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] could not persist live state: {exc!r}", flush=True)


def _push_once(client, gtfs_data: dict, model_data: dict, trackers: dict, live=None,
               vp_bytes: bytes | None = None) -> None:
    """One inference pass and publish; fetches the upstream feed unless given one."""
    global _last_published_entities

    t0 = time.monotonic()
    if vp_bytes is None:
        vp_bytes = _get_vp_bytes()
    t_fetched = time.monotonic()

    stats: dict = {}
    tu_result, vp_result = run_inference(
        gtfs_data, model_data, trackers, vp_bytes,
        with_vehicle_positions=True, stats=stats, live=live,
    )
    t_inferred = time.monotonic()

    feed_ts, entities = _feed_stats(tu_result)
    upstream = {
        "vehicles_in": int(stats.get("vehicles_in", 0)),
        "vehicles_stale": int(stats.get("vehicles_stale", 0)),
        "feed_skew_sec": int(stats.get("feed_skew_sec", 0)),
    }
    gps_lost = _gps_lost(upstream["vehicles_in"], upstream["vehicles_stale"])
    upstream["gps_lost"] = gps_lost
    # None = not checked (positions are fresh) or the check failed.
    air_raid = (_air_raid()
                if _mostly_stale(upstream["vehicles_in"], upstream["vehicles_stale"])
                else None)
    upstream["air_raid"] = air_raid

    if not gps_lost and not _should_publish(_last_published_entities, entities):
        msg = (
            f"feed collapsed to {entities} trips from {_last_published_entities} "
            f"({upstream['vehicles_stale']}/{upstream['vehicles_in']} vehicles "
            f"stale upstream) — keeping the previous blob"
        )
        print(f"[warn] {msg}", flush=True)
        _report("warning", {"errorClass": "FeedCollapse", "message": msg})
        _put_status(client, {
            "feed_timestamp": feed_ts,
            "entities": entities,
            "commit": FEED_COMMIT,
            "published": False,
            "detail": msg,
            **upstream,
        })
        return

    tu_upload = _UPLOADS.submit(
        client.put_object,
        Bucket=R2_BUCKET,
        Key=FEED_KEY,
        Body=tu_result,
        ContentType="application/x-protobuf",
        CacheControl=FEED_CACHE_CONTROL,
        # Beyond the producing revision, carry what this pass saw upstream: an
        # empty feed on its own can't tell "upstream stopped reporting fresh
        # positions" from "our inference broke", and /health has nothing else
        # to go on. R2 metadata values must be strings.
        Metadata={
            "commit": FEED_COMMIT,
            # Read back by _load_prev_entities at the next process start: the
            # collapse guard needs the served feed's trip count to survive the
            # ~5.5 min restart, and a HEAD on this key is the cheapest way to
            # get it (no 200 KB body, no protobuf decode).
            "entities": str(entities),
            # Read by the worker's /health in place of decoding this body.
            "feed_timestamp": str(feed_ts),
            "health_stop_id": HEALTH_STOP_ID,
            "health_stop_arrivals": str(_stop_arrivals(tu_result, HEALTH_STOP_ID)),
            "vehicles_in": str(stats.get("vehicles_in", 0)),
            "vehicles_stale": str(stats.get("vehicles_stale", 0)),
            "feed_skew_sec": str(stats.get("feed_skew_sec", 0)),
            "gps_lost": str(int(gps_lost)),
            # Left out when unknown, so /health reports null rather than "no alert".
            **({} if air_raid is None else {"air_raid": str(int(air_raid))}),
        },
    )
    # Cleaned VehiclePositions feed (corrected trip match, next stop, congestion)
    # derived from the same inference pass — served at /vehicle_positions.
    vp_upload = _UPLOADS.submit(
        client.put_object,
        Bucket=R2_BUCKET,
        Key=VP_FEED_KEY,
        Body=vp_result,
        ContentType="application/x-protobuf",
        CacheControl=FEED_CACHE_CONTROL,
        Metadata={"commit": FEED_COMMIT},
    )
    # Written alongside the feeds, so it says "published" before they have
    # landed. If one of them then fails, the push raises below and the next
    # push (at most --loop seconds later) rewrites the status; _put_status
    # itself never raises.
    status_upload = _UPLOADS.submit(_put_status, client, {
        "feed_timestamp": feed_ts,
        "entities": entities,
        "commit": FEED_COMMIT,
        "published": True,
        **upstream,
    })
    # Wait for all three before reporting either feed's failure, so no upload
    # is still running when the next push starts writing the same keys.
    wait((tu_upload, vp_upload, status_upload))
    for upload in (tu_upload, vp_upload):
        if upload.exception() is not None:
            raise upload.exception()
    _last_published_entities = entities
    t_done = time.monotonic()
    print(
        f"Pushed {len(tu_result):,} B → R2:{FEED_KEY}, "
        f"{len(vp_result):,} B → R2:{VP_FEED_KEY}  ({(t_done - t0) * 1000:.0f} ms: "
        f"fetch {(t_fetched - t0) * 1000:.0f}, infer {(t_inferred - t_fetched) * 1000:.0f}, "
        f"upload {(t_done - t_inferred) * 1000:.0f})",
        flush=True,
    )


def _run_loop(push, checkpoint, *, loop: float, poll: float | None = None,
              count: int | None = None, duration: float | None = None,
              fetch=None, fingerprint=None, clock=time.monotonic,
              sleep=time.sleep) -> tuple[int, int]:
    """Push repeatedly until ``count`` pushes or ``duration`` seconds; returns
    ``(pushes, failed)``.

    Without ``poll``: one push every ``loop`` seconds, drift-free (the interval
    covers fetch+inference+upload).

    With ``poll``: the upstream feed is re-read every ``poll`` seconds between
    pushes and a push starts as soon as its vehicles change. A fixed 10 s loop
    ran out of step with upstream's own ~10 s refresh, so a new snapshot sat
    for 0-10 s (5 s on average) before we even fetched it. A push still happens
    every ``loop`` seconds without a change, so the header timestamp keeps
    moving (worker /health reads it) and a failing upstream still goes through
    _push_once's stale fallback and error reporting as before. Keep ``loop``
    well above upstream's refresh period: a heartbeat push that starts just
    before an upstream change holds that change back for a whole push.

    A single failed push (inference bug, transient R2 error) is reported to
    New Relic but must not kill the daemon — the next cycle usually recovers,
    keeping the feed fresh.
    """
    fetch = fetch or _get_vp_bytes
    fingerprint = fingerprint or _vp_fingerprint
    start = clock()
    n = failed = 0
    last_fp: bytes | None = None
    last_push = float("-inf")

    while True:
        if count and n >= count:
            break
        if duration and clock() - start >= duration:
            break

        vp_bytes = None
        fp = None
        if poll:
            try:
                vp_bytes = fetch()
                fp = fingerprint(vp_bytes)
            except Exception as exc:  # noqa: BLE001 — the heartbeat push reports it
                print(f"[warn] upstream poll failed: {exc!r}", flush=True)
                vp_bytes = None
            changed = fp is not None and fp != last_fp
            if not changed and clock() - last_push < loop:
                sleep(poll)
                continue

        iter_start = clock()
        try:
            push(vp_bytes)
        except Exception as exc:  # noqa: BLE001 — daemon must stay alive
            _report("error", exception_attributes(exc))
            print(f"[error] push iteration failed: {exc!r}", flush=True)
            failed += 1
        n += 1
        last_push = iter_start
        if fp is not None:
            last_fp = fp
        checkpoint(n)

        if not poll and not (count and n >= count):
            sleep(max(0.0, loop - (clock() - iter_start)))
    return n, failed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Push pre-computed GTFS-RT TripUpdates to R2."
    )
    parser.add_argument(
        "--loop", metavar="SECONDS", type=float, default=None,
        help="Re-push every SECONDS seconds (omit to run once and exit)",
    )
    parser.add_argument(
        "--count", metavar="N", type=int, default=None,
        help="Stop after N pushes (use with --loop to cap a CI job)",
    )
    parser.add_argument(
        "--poll", metavar="SECONDS", type=float, default=None,
        help="With --loop: poll upstream every SECONDS and push as soon as it "
             "changes; --loop then only bounds the gap between pushes",
    )
    parser.add_argument(
        "--duration", metavar="SECONDS", type=float, default=None,
        help="Stop after SECONDS of looping (use with --loop to cap a CI job)",
    )
    args = parser.parse_args()

    client = _make_client()
    gtfs_data, model_data = _load_resources(client)
    trackers: dict = _load_tracker_state(client)
    live = _make_live_state(model_data, gtfs_data)
    _load_live_state(client, live)

    # Carry the collapse guard's baseline across the restart, so an upstream
    # outage cannot slip an empty feed through on this process's first pass.
    global _last_published_entities
    _last_published_entities = _load_prev_entities(client)

    if args.loop:
        run_start = time.monotonic()
        if args.poll:
            print(f"Polling upstream every {args.poll:g}s, pushing on change "
                  f"(at least every {args.loop:g}s) — Ctrl-C to stop.", flush=True)
        else:
            print(f"Looping every {args.loop:.0f}s — Ctrl-C to stop.", flush=True)

        def push(vp_bytes: bytes | None) -> None:
            _push_once(client, gtfs_data, model_data, trackers, live, vp_bytes)

        def checkpoint(n: int) -> None:
            # Checkpoint periodically as well as at exit: this job is killed
            # outright if it overruns its timeout, and anchors lost that way
            # would restart every stopped vehicle's dwell clock at zero. The
            # live state is checkpointed twice as often: the next run boots
            # while this one still publishes and loads whatever was saved
            # last, so the checkpoint's age is a gap in its history.
            if n % 10 == 0:
                _save_tracker_state(client, trackers)
            if n % 5 == 0:
                _save_live_state(client, live)

        n, failed = _run_loop(
            push, checkpoint, loop=args.loop, poll=args.poll,
            count=args.count, duration=args.duration,
        )
        _save_tracker_state(client, trackers)
        _save_live_state(client, live)
        # One per run: the record that the daemon ran at all, and the only
        # event a healthy run sends — its acceptance proves the key works.
        if record_event("GtfsEtaDaemonRun", {
            "pushes": n, "failedPushes": failed,
            "durationSec": round(time.monotonic() - run_start, 1),
        }, service=NR_SERVICE, commit=FEED_COMMIT):
            print(f"[newrelic] GtfsEtaDaemonRun accepted ({n} pushes, {failed} failed)", flush=True)
    else:
        # One-shot mode: report, then re-raise so the exit code reflects failure.
        try:
            _push_once(client, gtfs_data, model_data, trackers, live)
        except Exception as exc:  # noqa: BLE001
            _report("error", exception_attributes(exc))
            raise
        _save_tracker_state(client, trackers)
        _save_live_state(client, live)


if __name__ == "__main__":
    main()
