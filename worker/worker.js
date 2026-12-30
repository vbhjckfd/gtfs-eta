/**
 * Cloudflare Worker — GTFS-RT TripUpdates passthrough.
 *
 * fetch: the feeds now live on the R2 public custom domain (eta.lad.lviv.ua),
 *   which Cloudflare edge-caches natively — so this worker no longer proxies
 *   them (that was one R2 read + worker invocation per poll).  The legacy paths
 *   stay as cheap 301 redirects for any consumer not yet migrated:
 *   GET /                  — docs page (worker/index.html) for browsers
 *                            (Accept: text/html) and link-preview bots; 301 → <R2_PUBLIC_BASE>/
 *                            trip_updates.pb for everyone else
 *   GET /vehicle_positions — 301 → <R2_PUBLIC_BASE>/vehicle_positions.pb
 *   GET /health  — returns JSON 200/503.  Always requires a fresh feed header
 *                  timestamp (< MAX_FEED_AGE_SEC); additionally, during working
 *                  hours, requires stop 60 to have predicted arrivals.  Overnight
 *                  0 arrivals is healthy (transit isn't running), so the arrivals
 *                  check is gated on working hours to avoid false alarms.
 *                  Fleet-wide GPS loss is `gps_lost`: 200 while an air-raid
 *                  alert is confirmed, else 503.
 *                  Cached for 5 s by Workers Caching (HEALTH_CACHE_CONTROL).
 *
 * scheduled: fires every 5 minutes (wrangler.toml [triggers]) and dispatches
 *   the GitHub Actions push-feed workflow via the GitHub API.  The workflow runs
 *   for ~4 minutes pushing a fresh feed to R2 every 10 s — Cloudflare's cron is
 *   far more reliable than GitHub's own scheduled triggers on low-activity repos.
 *   The same cron dispatches refresh-gtfs.yml when the operator's static zip is
 *   newer than our export of it (see GTFS_STATIC_URL).
 *
 * FeedWatchdog (Durable Object): between those 5-minute crons an alarm checks
 *   every WATCHDOG_INTERVAL_SEC that the feed blob is still being rewritten and
 *   re-dispatches push-feed.yml as soon as it goes stale, instead of leaving a
 *   dead run's gap open until the next cron.  See the class for details.
 *
 * This worker was originally a Python Worker (worker.py, git history).  Pyodide
 * isolates intermittently entered a poisoned state where every request died in
 * ~2 ms before handler code ran ("code had hung and would never generate a
 * response", aggregated as scriptThrewException) — unfixable from Python, hence
 * the JS rewrite.  The /health protobuf inspection needs only the feed header
 * timestamp and per-stop stop_time_update counts, so instead of a protobuf
 * dependency we walk the wire format by hand (see parseFeedStats).
 *
 * Required secret (set via `wrangler secret put GITHUB_TOKEN`):
 *   GITHUB_TOKEN — a GitHub PAT with the `workflow` scope.
 *
 * Optional secret (set via `wrangler secret put NEW_RELIC_LICENSE_KEY`):
 *   NEW_RELIC_LICENSE_KEY — enables telemetry and error reporting to New Relic
 *   (no SDK; see newrelic.js).  Errors are GtfsEtaWorkerError events tagged
 *   service=gtfs-eta-worker.
 */

import { DurableObject } from "cloudflare:workers";
import { cronPoint, healthPoint, watchdogPoint } from "./analytics.js";
import { recordEvent } from "./newrelic.js";
import DOCS_HTML from "./index.html";

const FEED_KEY = "feed/trip_updates.pb";

// Public R2 custom domain the feeds are served from (edge-cached). The fetch
// handler 301-redirects the worker's legacy feed paths here; archival and
// /health still read the blob directly via the R2 binding, not this URL.
const R2_PUBLIC_BASE = "https://eta.lad.lviv.ua/feed";

// Static GTFS freshness.  refresh-gtfs.yml re-exports the compact static the
// push daemon predicts against (worker/gtfs_worker_data.pkl) on a daily GitHub
// cron — which GitHub may start hours late (2026-11-02: due 02:00, ran 09:07).
// When the operator republishes static in between, every trip it renamed is
// matched against our old copy and published with a trip_id the new static no
// longer has (validator E003: Google drops those updates outright).  So the
// 5-minute cron HEADs the upstream zip too and dispatches the refresh as soon
// as it is newer than our export.  A fresh push-feed run loads the new export
// within one cron period, so the window shrinks from hours to minutes.
const GTFS_STATIC_URL = "https://track.ua-gis.com/gtfs/lviv/static.zip";
const GTFS_KEY = "worker/gtfs_worker_data.pkl";
// One refresh run takes ~2 min.  The cooldown keeps a failing export, or an
// upstream that bumps Last-Modified without changing anything, from being
// re-dispatched every cron.
const REFRESH_COOLDOWN_SEC = 1800;

// Prefix under which the served feed is archived for offline quality scoring.
// On every cron fire we copy the *currently served* blob to
// predictions/YYYY-MM-DD/<feedTsISO>.pb so score-quality.yml can later join it
// against the actual arrivals derived from raw/ vehicle positions and measure
// how good the live predictions really were.  These are immutable, small, and
// expired by an R2 lifecycle rule (see docs/collector_rules.md).
const PREDICTIONS_PREFIX = "predictions/";

// /health is layered:
//   1. The feed must be *fresh* — the push pipeline (Cloudflare cron → GitHub
//      Actions → R2) republishes every ~10 s, 24/7.  A stale header timestamp
//      means the pipeline stalled.
//   2. During working hours, stop 60 (busiest in Lviv) must also have at least
//      one predicted arrival — the real end-to-end signal that inference is
//      producing predictions, not just that the pipeline is pushing.
// Overnight, Lviv transit isn't running, so 0 arrivals is correct and healthy;
// the arrivals check is therefore gated on working hours.
//
// Freshness is tiered rather than a single 10-minute cutoff, which was 60x the
// republish cadence and reported `ok` on feeds whose every prediction had
// already expired — the gap that hid a recurring ~75 s publish stall.
//   age <= 60 s   ok       normal: republished every ~10 s, plus edge cache
//   60-180 s      aging    a stalled or slow push cycle; still usable, since
//                          predictions run minutes ahead.  HTTP 200 on purpose:
//                          this is a signal to look, not a page.
//   > 180 s       stale    consumers are now filtering out most arrivals as
//                          already past — treat as down.
const FEED_AGING_SEC = 60;
const MAX_FEED_AGE_SEC = 180;

// Stop sign-code 60 (Захисників України) → internal GTFS stop_id 4577.
const HEALTH_CHECK_STOP_ID = "4577";

// Working-hours window for the arrivals check, expressed in UTC so we need no
// tzdata/DST logic in the worker.  Lviv is UTC+3 (summer) / UTC+2 (winter), so
// 05:00–18:00 UTC is ~07:00–21:00 local in *both* states — unambiguously inside
// the service day, when the city's busiest stop always has active trips.  The
// edges fall back to the freshness-only check, avoiding false alarms.
const WORKING_HOURS_UTC_START = 5;
const WORKING_HOURS_UTC_END = 18; // exclusive

// FeedWatchdog cadence (all overridable via [vars]).
//   interval  30 s — 2,880 alarms/day; each setAlarm() is one row write, well
//                    inside the Free plan's 100k/day.
//   stale     90 s — the feed is rewritten every ~10 s, and overlapping runs
//                    keep it that way across run boundaries.  90 s sits between
//                    /health's `aging` (60 s) and `stale` (180 s), so a dead run
//                    is replaced before consumers see a stale feed.
//   cooldown 180 s — a dispatched run needs ~45 s to boot plus queue time; do
//                    not stack dispatches on one that is still coming up.  The
//                    workflow's guard job also skips a duplicate, so the cooldown
//                    only saves runner time, it is not what keeps runs single.
const WATCHDOG_INTERVAL_SEC = 30;
const WATCHDOG_STALE_SEC = 90;
const WATCHDOG_COOLDOWN_SEC = 180;

const textDecoder = new TextDecoder();

/** Cursor over a protobuf wire-format byte range. */
class Reader {
  constructor(buf, pos = 0, end = buf.length) {
    this.buf = buf;
    this.pos = pos;
    this.end = end;
  }

  done() {
    return this.pos >= this.end;
  }

  varint() {
    let result = 0;
    let shift = 0;
    for (;;) {
      if (this.pos >= this.end) throw new Error("truncated varint");
      const b = this.buf[this.pos++];
      // Drop bits above 2^53 — fields we read (timestamps, lengths, keys)
      // never legitimately exceed Number.MAX_SAFE_INTEGER.
      if (shift < 53) result += (b & 0x7f) * 2 ** shift;
      if ((b & 0x80) === 0) return result;
      shift += 7;
    }
  }

  /** Returns [fieldNumber, wireType]. */
  key() {
    const k = this.varint();
    return [Math.floor(k / 8), k & 7];
  }

  /** Reader over a length-delimited submessage, advancing past it. */
  sub() {
    const len = this.varint();
    const start = this.pos;
    this.pos += len;
    if (this.pos > this.end) throw new Error("truncated submessage");
    return new Reader(this.buf, start, this.pos);
  }

  string() {
    const len = this.varint();
    const start = this.pos;
    this.pos += len;
    if (this.pos > this.end) throw new Error("truncated string");
    return textDecoder.decode(this.buf.subarray(start, this.pos));
  }

  skip(wireType) {
    if (wireType === 0) this.varint();
    else if (wireType === 1) this.pos += 8;
    else if (wireType === 2) {
      // NB: not `this.pos += this.varint()` — `+=` reads the old `this.pos`
      // before varint() advances it, silently losing the length-prefix bytes.
      const len = this.varint();
      this.pos += len;
    } else if (wireType === 5) this.pos += 4;
    else throw new Error(`unsupported wire type ${wireType}`);
    if (this.pos > this.end) throw new Error("truncated field");
  }
}

/**
 * Extract what /health needs from a serialized gtfs_realtime.FeedMessage:
 * the header timestamp, the entity count, and how many stop_time_updates
 * predict an arrival at targetStopId.  Field numbers from gtfs-realtime.proto:
 *   FeedMessage:    header = 1, entity = 2 (repeated)
 *   FeedHeader:     timestamp = 3
 *   FeedEntity:     trip_update = 3
 *   TripUpdate:     stop_time_update = 2 (repeated)
 *   StopTimeUpdate: stop_id = 4, schedule_relationship = 5
 *
 * A stop_time_update with schedule_relationship = NO_DATA (2) is the sentinel
 * that fences off the stops past our prediction horizon — the explicit absence
 * of a prediction.  Counting one as an arrival would let /health report a
 * healthy busiest stop on a feed that predicts nothing for it.
 */
export function parseFeedStats(buf, targetStopId) {
  let timestamp = 0;
  let entities = 0;
  let arrivals = 0;

  const msg = new Reader(buf);
  while (!msg.done()) {
    const [field, wireType] = msg.key();
    if (field === 1 && wireType === 2) {
      const header = msg.sub();
      while (!header.done()) {
        const [hField, hWire] = header.key();
        if (hField === 3 && hWire === 0) timestamp = header.varint();
        else header.skip(hWire);
      }
    } else if (field === 2 && wireType === 2) {
      entities += 1;
      const entity = msg.sub();
      while (!entity.done()) {
        const [eField, eWire] = entity.key();
        if (eField === 3 && eWire === 2) {
          const tripUpdate = entity.sub();
          while (!tripUpdate.done()) {
            const [tField, tWire] = tripUpdate.key();
            if (tField === 2 && tWire === 2) {
              const stu = tripUpdate.sub();
              let matches = false;
              let noData = false;
              while (!stu.done()) {
                const [sField, sWire] = stu.key();
                if (sField === 4 && sWire === 2) {
                  matches = stu.string() === targetStopId;
                } else if (sField === 5 && sWire === 0) {
                  noData = stu.varint() === 2; // NO_DATA
                } else stu.skip(sWire);
              }
              if (matches && !noData) arrivals += 1;
            } else tripUpdate.skip(tWire);
          }
        } else entity.skip(eWire);
      }
    } else msg.skip(wireType);
  }

  return { timestamp, entities, arrivals };
}

/**
 * Read just the FeedHeader timestamp, skipping the entities entirely.
 *
 * archiveFeed only needs the header timestamp to build its key, but used to
 * take it from parseFeedStats — which walks every entity, trip update and
 * stop_time_update and UTF-8-decodes every stop id on the way.  That walk
 * scales with the feed, so once the morning peak pushed it past Cloudflare's
 * CPU limit the 5-minute cron died *before* dispatchWorkflow, stalling the
 * publish pipeline with no error reported: the isolate is killed outright, so
 * the handler's own error reporting never runs.
 *
 * Field 1 is the header and protobuf writers emit fields in order, so this
 * normally returns after ~10 bytes.  A feed with the header elsewhere still
 * only costs one non-recursive skip per preceding field.
 */
export function parseFeedTimestamp(buf) {
  const msg = new Reader(buf);
  while (!msg.done()) {
    const [field, wireType] = msg.key();
    if (field === 1 && wireType === 2) {
      const header = msg.sub();
      while (!header.done()) {
        const [hField, hWire] = header.key();
        if (hField === 3 && hWire === 0) return header.varint();
        header.skip(hWire);
      }
      return 0;
    }
    msg.skip(wireType);
  }
  return 0;
}

/**
 * One GtfsEtaWorkerError event to New Relic.  Never throws (see recordEvent).
 *
 *   SELECT * FROM GtfsEtaWorkerError SINCE 1 day ago
 */
async function reportException(env, exc, where) {
  await recordEvent(env, "GtfsEtaWorkerError", {
    level: "error",
    where,
    errorClass: exc?.name ?? "Error",
    message: String(exc?.message ?? exc).slice(0, 4000),
    // NRDB rejects string attributes over 4 KB; keep the innermost frames.
    stack: (exc?.stack ?? "").slice(0, 4000),
  });
}

async function reportMessage(env, message, where, level = "error") {
  await recordEvent(env, "GtfsEtaWorkerError", {
    level,
    where,
    message: String(message).slice(0, 4000),
  });
}

/**
 * Archive the currently served feed for later quality scoring.
 *
 * Copies the live FEED_KEY blob to predictions/YYYY-MM-DD/<feedTsISO>.pb,
 * keyed and dated by the feed's *own* header timestamp (not wall-clock), so a
 * stalled pipeline re-archives to the same idempotent key instead of spamming
 * duplicates.  The producing revision is preserved as customMetadata.commit so
 * scoring can attribute errors to the model version that made them.
 *
 * Sampling every 5 min (the cron cadence) is deliberate: as a vehicle nears a
 * stop we naturally collect predictions at decreasing horizons, which is
 * exactly what horizon-stratified error needs.  Never throws — archival must
 * not break the feed-push dispatch that shares this cron.
 */
async function archiveFeed(env) {
  const prefix = env.PREDICTIONS_PREFIX ?? PREDICTIONS_PREFIX;
  const obj = await env.R2.get(env.FEED_KEY ?? FEED_KEY);
  if (obj === null) {
    console.warn("[archive] no feed in R2 to archive");
    return;
  }

  const data = new Uint8Array(await obj.arrayBuffer());
  const timestamp = parseFeedTimestamp(data);
  if (timestamp === 0) {
    console.warn("[archive] feed has no header timestamp — skipping");
    return;
  }

  // ISO basic-ish form, e.g. 2026-06-15T12:34:56Z; date folder is the UTC day.
  const iso = new Date(timestamp * 1000).toISOString().replace(/\.\d{3}Z$/, "Z");
  const date = iso.slice(0, 10);
  const key = `${prefix}${date}/${iso}.pb`;

  await env.R2.put(key, data, {
    httpMetadata: { contentType: "application/x-protobuf" },
    customMetadata: {
      commit: obj.customMetadata?.commit ?? "unknown",
      feed_timestamp: String(timestamp),
    },
  });
}

/**
 * Whether the upstream static zip was published after our export of it.
 * *lastModified* is the upstream HTTP header (string, may be null); *uploaded*
 * the export blob's R2 upload time (Date, or null when it is missing — which
 * counts as stale).  An unparseable or absent header never triggers a refresh:
 * without a timestamp there is nothing to compare, and the daily cron still
 * runs.
 */
export function staticIsNewer(lastModified, uploaded) {
  const published = Date.parse(lastModified ?? "");
  if (!Number.isFinite(published)) return false;
  if (!uploaded) return true;
  return published > uploaded.getTime();
}

/**
 * Dispatch refresh-gtfs.yml when the upstream static is newer than our export
 * (see GTFS_STATIC_URL).  Returns what it did, for the cron event:
 * "fresh", "cooldown", "dispatched" or "dispatch_failed".  Throws on R2 or
 * network errors — the caller isolates it from the rest of the cron.
 */
async function refreshStaticIfStale(env, watchdog) {
  const upstream = await fetch(env.GTFS_STATIC_URL ?? GTFS_STATIC_URL, {
    method: "HEAD",
    signal: AbortSignal.timeout(5000),
  });
  if (!upstream.ok) return "fresh";
  const exported = await env.R2.head(env.GTFS_KEY ?? GTFS_KEY);
  const lastModified = upstream.headers.get("last-modified");
  if (!staticIsNewer(lastModified, exported?.uploaded ?? null)) return "fresh";

  const cooldownMs = numVar(env, "REFRESH_COOLDOWN_SEC", REFRESH_COOLDOWN_SEC) * 1000;
  if (!(await watchdog.claimRefresh(Date.now(), cooldownMs))) return "cooldown";
  const workflow = env.REFRESH_WORKFLOW ?? "refresh-gtfs.yml";
  const dispatched = await dispatchWorkflow(env, workflow);
  console.warn(
    `[scheduled] static ${lastModified} newer than export ` +
    `${exported?.uploaded?.toISOString() ?? "missing"} — ${workflow} ` +
    (dispatched ? "dispatched" : "dispatch failed"),
  );
  return dispatched ? "dispatched" : "dispatch_failed";
}

/**
 * Trigger a GitHub Actions workflow via the REST dispatch API.  Used by the
 * cron handler for both push-feed.yml (every 5 min) and score-quality.yml
 * (daily).  A failed dispatch is reported to New Relic — it stalls whichever
 * pipeline it drives — but never throws back into the cron handler.
 */
async function dispatchWorkflow(env, workflow) {
  const repo = env.GITHUB_REPO ?? "vbhjckfd/gtfs-eta";
  const ref = env.GITHUB_REF ?? "main";
  const token = env.GITHUB_TOKEN ?? "";

  const url =
    `https://api.github.com/repos/${repo}/actions/workflows/${workflow}/dispatches`;
  let resp;
  try {
    resp = await fetch(url, {
      method: "POST",
      headers: {
        "authorization": `Bearer ${token}`,
        "accept": "application/vnd.github+json",
        "content-type": "application/json",
        "user-agent": "gtfs-eta-worker",
        "x-github-api-version": "2022-11-28",
      },
      body: JSON.stringify({ ref }),
    });
  } catch (exc) {
    console.error(`[scheduled] dispatch of ${workflow} raised: ${exc}`);
    await reportException(env, exc, `scheduled.dispatch:${workflow}`);
    return false;
  }

  if (resp.status !== 204 && resp.status !== 200) {
    const text = await resp.text();
    const msg = `GitHub dispatch of ${workflow} failed: HTTP ${resp.status} — ${text}`;
    console.error(`[scheduled] ${msg}`);
    await reportMessage(env, msg, `scheduled.dispatch:${workflow}`);
    return false;
  }
  return true;
}

// /health is cached for this long by Workers Caching ([cache] in wrangler.toml).
// A hit never runs the worker — no R2 read, no New Relic / Analytics Engine
// event — so any number of monitors polling /health cost one real check per
// window per data center.  5 s is well under the feed's 10 s republish cadence
// and its 60 s `aging` threshold, so a cached verdict is never misleadingly old.
// 503s carry it too: an explicit max-age makes them cacheable, and a stale
// verdict should not be re-checked more often than a healthy one.
//
// must-revalidate + stale-if-error=0: once an entry expires it must never be
// served again.  Without them Cloudflare treated the worker's own 503 as an
// origin error and kept serving the last cached 200 (cf-cache-status: STALE)
// — on 2026-11-12 /health said `aging, 144 s` for 1.7 h while the feed was
// down, hiding the outage from every monitor and from lad.lviv.ua.
const HEALTH_CACHE_CONTROL =
  "public, max-age=5, must-revalidate, stale-while-revalidate=0, stale-if-error=0";

function jsonResponse(payload, status) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "content-type": "application/json",
      "cache-control": HEALTH_CACHE_CONTROL,
    },
  });
}

/**
 * Read a numeric R2 customMetadata field, or null when the key is absent or
 * not a number.  R2 metadata is always strings; a feed written before the
 * daemon started stamping these carries none of them.
 */
function numMeta(obj, key) {
  const raw = obj.customMetadata?.[key];
  if (raw === undefined) return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

/**
 * The /health numbers as stamped on the blob by the push daemon, or null when
 * any is missing (an older daemon) or the stamped stop is not ours.
 */
export function stampedFeedStats(obj) {
  if (obj.customMetadata?.health_stop_id !== HEALTH_CHECK_STOP_ID) return null;
  const timestamp = numMeta(obj, "feed_timestamp");
  const entities = numMeta(obj, "entities");
  const arrivals = numMeta(obj, "health_stop_arrivals");
  if (timestamp === null || entities === null || arrivals === null) return null;
  return { timestamp, entities, arrivals };
}

/** Lviv curfew, 00:00–05:00 local time. Same hours as the site's serviceHours.js. */
function isCurfew(nowSec) {
  const hour = new Date(nowSec * 1000).toLocaleString("en-GB", {
    timeZone: "Europe/Kyiv", hour: "2-digit", hourCycle: "h23",
  });
  return Number(hour) < 5;
}

async function handleHealth(env) {
  // worker_commit: this worker's revision (injected by `make deploy`).
  // feed_commit: revision of the push daemon that produced the feed blob
  // (stamped as R2 object metadata) — the one that matters for predictions.
  const versions = { worker_commit: env.GIT_COMMIT ?? null, feed_commit: null };

  // A HEAD first: the push daemon stamps the header timestamp, entity count
  // and the health stop's arrival count on the blob, so a feed it wrote needs
  // no body read at all. Decoding the ~200 KB feed here ran past the free
  // plan's CPU limit at the daily peak (Cloudflare reported 100+ killed checks
  // a day); the decode stays only as a fallback for a blob without the stamp.
  const key = env.FEED_KEY ?? FEED_KEY;
  const obj = await env.R2.head(key);
  if (obj === null) {
    return jsonResponse({ status: "error", detail: "feed not in R2", ...versions }, 503);
  }
  versions.feed_commit = obj.customMetadata?.commit ?? null;

  // What the producing inference pass saw upstream (see push_feed._push_once).
  // Absent on feeds written by an older daemon — then the upstream verdict just
  // stays unknown and /health falls back to its previous wording.
  const upstream = {
    vehicles_in: numMeta(obj, "vehicles_in"),
    vehicles_stale: numMeta(obj, "vehicles_stale"),
    feed_skew_sec: numMeta(obj, "feed_skew_sec"),
    gps_lost: numMeta(obj, "gps_lost") === 1,
    // Air-raid alert in Lviv oblast; asked only while most
    // vehicles are stale, else null.
    air_raid: { 0: false, 1: true }[numMeta(obj, "air_raid")] ?? null,
  };

  let stats = stampedFeedStats(obj);
  if (stats === null) {
    const body = await env.R2.get(key);
    if (body === null) {
      return jsonResponse({ status: "error", detail: "feed not in R2", ...versions }, 503);
    }
    stats = parseFeedStats(new Uint8Array(await body.arrayBuffer()), HEALTH_CHECK_STOP_ID);
  }
  const { timestamp, entities, arrivals } = stats;

  const now = Math.floor(Date.now() / 1000);
  const age = now - timestamp;

  if (timestamp === 0 || age > MAX_FEED_AGE_SEC) {
    return jsonResponse({
      status: "stale",
      feed_timestamp: timestamp,
      age_sec: age,
      max_age_sec: MAX_FEED_AGE_SEC,
      entities,
      detail: "feed not fresh — push pipeline may be stalled",
      ...versions,
    }, 503);
  }

  const hour = new Date(now * 1000).getUTCHours();
  const workingHours = hour >= WORKING_HOURS_UTC_START && hour < WORKING_HOURS_UTC_END;

  // The fleet stopped sending fresh positions (jamming in an air-raid alert, an
  // operator outage). Its own status, so consumers can tell riders why, and an
  // alert doesn't send anyone reading this project's code. Decided by the push
  // daemon (push_feed._gps_lost). Not a fault during curfew: nothing runs then.
  // The daemon never calls it for under 20 vehicles, but air_raid is only set
  // when most of them are stale, so an alert explains an empty busiest stop too.
  // HTTP 200 in a confirmed alert: nothing here is broken, so nobody is paged.
  if ((upstream.gps_lost && !isCurfew(now)) ||
      (upstream.air_raid && workingHours && arrivals === 0)) {
    const alertNote = upstream.air_raid === null
      ? "air-raid alert state unknown"
      : upstream.air_raid
        ? "air-raid alert is on in Lviv oblast, likely jamming"
        : "no air-raid alert in Lviv oblast";
    return jsonResponse({
      status: "gps_lost",
      feed_timestamp: timestamp,
      age_sec: age,
      entities,
      arrivals,
      ...upstream,
      gps_lost: true,
      detail: `${upstream.vehicles_stale}/${upstream.vehicles_in} vehicles have no ` +
        `fresh GPS position; ${alertNote}; inference is healthy`,
      ...versions,
    }, upstream.air_raid ? 200 : 503);
  }

  // During working hours the busiest stop must have predicted arrivals;
  // outside them, 0 arrivals is expected (transit isn't running).
  if (workingHours && arrivals === 0) {
    return jsonResponse({
      status: "degraded",
      feed_timestamp: timestamp,
      age_sec: age,
      entities,
      stop_code: 60,
      stop_id: HEALTH_CHECK_STOP_ID,
      arrivals: 0,
      ...upstream,
      detail: "no predicted arrivals for stop 60 during working hours — inference may be stalled",
      ...versions,
    }, 503);
  }

  // Fresh enough to serve, but the pipeline is not republishing at its normal
  // cadence — surfaced as its own status (and mirrored to New Relic) so a
  // stalling push cycle is visible before it crosses into `stale`.
  const aging = age > FEED_AGING_SEC;

  return jsonResponse({
    status: aging ? "aging" : "ok",
    feed_timestamp: timestamp,
    age_sec: age,
    aging_after_sec: FEED_AGING_SEC,
    max_age_sec: MAX_FEED_AGE_SEC,
    entities,
    stop_code: 60,
    stop_id: HEALTH_CHECK_STOP_ID,
    arrivals,
    working_hours: workingHours,
    ...(aging
      ? { detail: "feed older than the ~10 s republish cadence — push cycle may be stalling" }
      : {}),
    ...upstream,
    ...versions,
  }, 200);
}

/**
 * Mirror a /health verdict into Analytics Engine and New Relic.  Reads a
 * clone of the response rather than threading a reporter through
 * handleHealth's four exit points, so the health logic itself stays untouched.  Every field here is already public
 * in the /health body.
 */
async function reportHealth(env, response) {
  let body = {};
  try {
    body = await response.json();
  } catch {
    return;
  }
  healthPoint(env, response.status, body);
  await recordEvent(env, "GtfsEtaWorkerHealth", {
    status: body.status ?? "unknown",
    httpStatus: response.status,
    feedTimestamp: body.feed_timestamp ?? null,
    ageSec: body.age_sec ?? null,
    entities: body.entities ?? null,
    arrivals: body.arrivals ?? null,
    workingHours: body.working_hours ?? null,
    vehiclesIn: body.vehicles_in ?? null,
    vehiclesStale: body.vehicles_stale ?? null,
    feedSkewSec: body.feed_skew_sec ?? null,
    feedCommit: body.feed_commit ?? null,
  });
}

/**
 * Number from a [vars] string, falling back to the default when unset or bad.
 */
function numVar(env, name, fallback) {
  const n = Number(env[name]);
  return env[name] !== undefined && Number.isFinite(n) && n > 0 ? n : fallback;
}

/**
 * Feed watchdog — a single Durable Object (idFromName("feed")) whose alarm
 * re-fires every WATCHDOG_INTERVAL_SEC.
 *
 * The 5-minute cron is the pipeline's heartbeat, but on its own a push-feed
 * run that dies mid-cycle (runner lost, job never acquired, crash) leaves the
 * feed frozen until the next cron — up to 5 minutes, long past the point where
 * consumers drop every arrival as already past.  The alarm closes that gap:
 * it HEADs the feed blob (no body read — the R2 upload time is exactly "when
 * did a push last land") and, when it is older than WATCHDOG_STALE_SEC,
 * dispatches push-feed.yml right away.
 *
 * Arming: the cron handler calls cronTick() every 5 minutes, which re-arms the
 * alarm if it is not scheduled — so the chain starts by itself after a deploy
 * and recovers if it is ever lost.  The cron's own dispatch is recorded there
 * too, so the watchdog does not stack a second dispatch on top of it.
 *
 * Kill switch: set WATCHDOG_DISABLED = "true" in [vars]; the next alarm then
 * does not re-arm and cronTick() stops arming it.
 *
 * Free-plan cost: 2,880 alarm invocations and row writes a day, one R2 HEAD
 * (Class B) per alarm, and storage of a single key.
 */
export class FeedWatchdog extends DurableObject {
  /** Called by the 5-minute cron.  Records its dispatch and keeps the alarm armed. */
  async cronTick(dispatchedAtMs) {
    if (dispatchedAtMs) await this.ctx.storage.put("lastDispatchMs", dispatchedAtMs);
    if (this.env.WATCHDOG_DISABLED === "true") {
      await this.ctx.storage.deleteAlarm();
      return false;
    }
    if ((await this.ctx.storage.getAlarm()) === null) {
      await this.#arm();
      return true;
    }
    return false;
  }

  /**
   * Single-flight guard for the static refresh dispatch: true (and recorded)
   * when none was claimed within *cooldownMs*.  Lives here because this object
   * is the only durable state the worker has.
   */
  async claimRefresh(nowMs, cooldownMs) {
    const last = (await this.ctx.storage.get("lastRefreshMs")) ?? 0;
    if (nowMs - last < cooldownMs) return false;
    await this.ctx.storage.put("lastRefreshMs", nowMs);
    return true;
  }

  async #arm() {
    const intervalSec = numVar(this.env, "WATCHDOG_INTERVAL_SEC", WATCHDOG_INTERVAL_SEC);
    await this.ctx.storage.setAlarm(Date.now() + intervalSec * 1000);
  }

  async alarm() {
    const env = this.env;
    if (env.WATCHDOG_DISABLED === "true") return;
    // Re-arm before doing anything that can fail, so a throw below (R2 or
    // GitHub hiccup) costs one check, not the whole chain.
    await this.#arm();

    let action = "ok";
    let ageSec = null;
    let dispatched = false;
    try {
      const obj = await env.R2.head(env.FEED_KEY ?? FEED_KEY);
      const now = Date.now();
      ageSec = obj === null ? null : Math.round((now - obj.uploaded.getTime()) / 1000);

      const staleSec = numVar(env, "WATCHDOG_STALE_SEC", WATCHDOG_STALE_SEC);
      if (ageSec === null || ageSec > staleSec) {
        const cooldownSec = numVar(env, "WATCHDOG_COOLDOWN_SEC", WATCHDOG_COOLDOWN_SEC);
        const last = (await this.ctx.storage.get("lastDispatchMs")) ?? 0;
        if (now - last < cooldownSec * 1000) {
          action = "cooldown";
        } else {
          // Recorded before the dispatch so a failing GitHub API is retried at
          // the cooldown cadence, not hammered every interval.
          await this.ctx.storage.put("lastDispatchMs", now);
          const workflow = env.GITHUB_WORKFLOW ?? "push-feed.yml";
          dispatched = await dispatchWorkflow(env, workflow);
          action = dispatched ? "dispatched" : "dispatch_failed";
          console.warn(`[watchdog] feed ${ageSec ?? "missing"}s old — ${action}`);
        }
      }
    } catch (exc) {
      action = "error";
      console.error(`[watchdog] check raised: ${exc}`);
      await reportException(env, exc, "watchdog.alarm");
    }
    watchdogPoint(env, { action, ageSec, dispatched });
  }
}

// Link-preview crawlers mostly send Accept: */*, which would otherwise get the
// protobuf redirect and an empty share card.  Feed clients never match these.
const PREVIEW_BOT_RE =
  /facebookexternalhit|facebot|twitterbot|telegrambot|slackbot|discordbot|linkedinbot|whatsapp|viber|skypeuripreview|applebot|googlebot|bingbot|yandex|duckduckbot|redditbot|pinterest|vkshare|embedly|iframely|opengraph|mastodon|bluesky|cardyb|metainspector|preview/i;

export default {
  async fetch(request, env, ctx) {
    try {
      const path = new URL(request.url).pathname.replace(/\/+$/, "");
      if (path.endsWith("/health")) {
        const response = await handleHealth(env);
        // Reported off the critical path; the redirect branch below is not
        // instrumented on purpose — it is edge-cacheable and carries no signal.
        ctx.waitUntil(reportHealth(env, response.clone()));
        return response;
      }

      // A browser opening the root gets the docs page; feed clients (protobuf
      // libraries send */* or no Accept) keep the legacy redirect below. Both
      // root answers are kept out of the shared edge cache: it keys by path
      // and ignores Vary, so a cached copy of either would reach the wrong
      // client.
      const wantsHtml =
        (request.headers.get("accept") ?? "").includes("text/html") ||
        PREVIEW_BOT_RE.test(request.headers.get("user-agent") ?? "");
      if (path === "" && wantsHtml) {
        return new Response(DOCS_HTML, {
          headers: {
            "content-type": "text/html; charset=utf-8",
            "cache-control": "private, max-age=300",
            vary: "Accept",
          },
        });
      }

      // The feeds are served (and edge-cached) from the R2 public custom domain;
      // this worker no longer proxies them. Redirect the legacy paths there so
      // any unmigrated consumer keeps working — a 301 is cacheable and reads no
      // R2, unlike the old per-request stream. "/" maps to TripUpdates.
      const base = env.R2_PUBLIC_BASE ?? R2_PUBLIC_BASE;
      const target = path.endsWith("/vehicle_positions")
        ? `${base}/vehicle_positions.pb`
        : `${base}/trip_updates.pb`;
      if (path !== "") return Response.redirect(target, 301);
      return new Response(null, {
        status: 301,
        headers: { location: target, "cache-control": "no-store", vary: "Accept" },
      });
    } catch (exc) {
      console.error(`[fetch] unhandled error: ${exc}\n${exc?.stack ?? ""}`);
      ctx.waitUntil(reportException(env, exc, "fetch"));
      return new Response(`Internal error: ${exc}`, { status: 500 });
    }
  },

  async scheduled(event, env, ctx) {
    // Two cron schedules share this handler (wrangler.toml [triggers]):
    //   */5 * * * *  — archive the served feed, then dispatch push-feed.yml
    //   15 2 * * *   — dispatch score-quality.yml for the day that just closed
    // event.cron is the exact expression that fired, so we branch on it.
    const started = Date.now();
    const scoreCron = env.SCORE_CRON ?? "15 2 * * *";
    if (event.cron === scoreCron) {
      const workflow = env.SCORE_WORKFLOW ?? "score-quality.yml";
      const dispatched = await dispatchWorkflow(env, workflow);
      const attrs = {
        cron: event.cron,
        workflow,
        dispatched,
        archived: null,
        durationMs: Date.now() - started,
      };
      cronPoint(env, attrs);
      await recordEvent(env, "GtfsEtaWorkerCron", attrs);
      return;
    }

    // Dispatch first, archive second — the order matters for failure, not for
    // speed.  A try/catch only isolates the archive from *thrown* errors; when
    // the isolate is killed outright (CPU limit) nothing downstream runs at
    // all, so with the archive first an over-budget cron silently skipped the
    // dispatch and stalled publishing for hours.  Kicking the refresh first
    // makes the critical path survive any archive-side blowup.
    //
    // This still samples the feed consumers saw over the last cycle: dispatch
    // only *queues* the workflow, and the runner needs tens of seconds to boot
    // before it pushes anything, so the blob is unchanged milliseconds later.
    // Should it ever race, archiveFeed keys by the feed's own header timestamp,
    // so the sample lands under the instant it actually represents.
    const workflow = env.GITHUB_WORKFLOW ?? "push-feed.yml";
    const dispatched = await dispatchWorkflow(env, workflow);

    // Keep the watchdog armed and tell it about this dispatch.  After the
    // dispatch for the same reason as the archive: nothing may delay that.
    const stub = env.WATCHDOG.get(env.WATCHDOG.idFromName("feed"));
    try {
      await stub.cronTick(dispatched ? Date.now() : 0);
    } catch (exc) {
      console.error(`[scheduled] watchdog tick raised: ${exc}`);
      await reportException(env, exc, "scheduled.watchdog");
    }

    let gtfsRefresh = "error";
    try {
      gtfsRefresh = await refreshStaticIfStale(env, stub);
    } catch (exc) {
      console.error(`[scheduled] static freshness check raised: ${exc}`);
      await reportException(env, exc, "scheduled.gtfs_refresh");
    }

    let archived = true;
    try {
      await archiveFeed(env);
    } catch (exc) {
      archived = false;
      console.error(`[scheduled] feed archive raised: ${exc}`);
      await reportException(env, exc, "scheduled.archive");
    }

    // Awaited rather than waitUntil'd: nothing is waiting on a cron run, and
    // this is the only record that the 5-minute pipeline actually fired.
    const attrs = {
      cron: event.cron,
      workflow,
      dispatched,
      archived,
      gtfsRefresh,
      durationMs: Date.now() - started,
    };
    cronPoint(env, attrs);
    await recordEvent(env, "GtfsEtaWorkerCron", attrs);
  },
};
