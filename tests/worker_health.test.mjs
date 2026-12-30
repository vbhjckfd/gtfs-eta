// /health verdicts, through the worker's public fetch handler.
// Run: make test-worker (Node 22.15+, for module.registerHooks).
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

// The two imports only wrangler can resolve.
registerHooks({
  resolve(specifier, context, next) {
    if (specifier === "cloudflare:workers") {
      return { url: "data:text/javascript,export class DurableObject {}", shortCircuit: true };
    }
    if (specifier.endsWith(".html")) {
      return { url: "data:text/javascript,export default ''", shortCircuit: true };
    }
    return next(specifier, context);
  },
});
const { default: worker } = await import("../worker/worker.js");

const NOON = Date.parse("2026-12-30T10:00:00Z"); // 12:00 in Lviv
const LOST = { vehicles_in: 500, vehicles_stale: 480, gps_lost: 1, health_stop_arrivals: 0 };

async function health(t, metadata, { now = NOON, ageSec = 5 } = {}) {
  t.mock.timers.enable({ apis: ["Date"], now });
  const stamped = {
    feed_timestamp: now / 1000 - ageSec,
    entities: 0,
    health_stop_id: "4577",
    feed_skew_sec: 0,
    ...metadata,
  };
  // R2 metadata values are always strings.
  const customMetadata = Object.fromEntries(
    Object.entries(stamped).map(([k, v]) => [k, String(v)]),
  );
  const env = { R2: { head: async () => ({ customMetadata }) } };
  const response = await worker.fetch(
    new Request("https://worker.test/health"), env, { waitUntil() {} },
  );
  return { http: response.status, body: await response.json() };
}

test("GPS loss during a confirmed air-raid alert is reported with 200", async (t) => {
  const { http, body } = await health(t, { ...LOST, air_raid: 1 });
  assert.equal(http, 200);
  assert.equal(body.status, "gps_lost");
});

test("a small stale fleet with no arrivals during an alert is GPS loss too", async (t) => {
  // Under 20 vehicles the daemon never sets gps_lost itself.
  const { http, body } = await health(t, {
    ...LOST, vehicles_in: 19, vehicles_stale: 18, gps_lost: 0, air_raid: 1,
  });
  assert.equal(http, 200);
  assert.equal(body.status, "gps_lost");
  assert.equal(body.gps_lost, true);
});

for (const [name, metadata, options, status] of [
  ["GPS loss without an alert", { ...LOST, air_raid: 0 }, {}, "gps_lost"],
  ["GPS loss with the alert state unknown", LOST, {}, "gps_lost"],
  ["a stale feed, even during an alert", { ...LOST, air_raid: 1 }, { ageSec: 181 }, "stale"],
  ["no arrivals with fresh positions", { ...LOST, vehicles_stale: 10, gps_lost: 0 }, {}, "degraded"],
]) {
  test(`${name} is 503`, async (t) => {
    const { http, body } = await health(t, metadata, options);
    assert.equal(http, 503);
    assert.equal(body.status, status);
  });
}

test("a silent fleet during curfew is ok", async (t) => {
  const now = Date.parse("2026-12-30T00:00:00Z"); // 02:00 in Lviv
  const { http, body } = await health(t, { ...LOST, air_raid: 1 }, { now });
  assert.equal(http, 200);
  assert.equal(body.status, "ok");
});
