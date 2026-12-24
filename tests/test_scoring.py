"""Hermetic unit tests for src/scoring.py.

No R2, no GTFS: we build a TripUpdates protobuf in memory, parse it back, and
drive the join/aggregation with synthetic actuals so the residual maths is
pinned down exactly.
"""

from __future__ import annotations

import os

# scoring imports src.snapshots, which reads R2 creds at import time.
for _k in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
    os.environ.setdefault(_k, "test")

import pandas as pd  # noqa: E402
from google.transit import gtfs_realtime_pb2  # noqa: E402

from src import scoring  # noqa: E402


def _make_feed(feed_ts: int, entities: list[dict]) -> bytes:
    """entities: [{vehicle_id, trip_id, route_id, stops: [(stop_id, seq, arr_ts)]}]"""
    feed = gtfs_realtime_pb2.FeedMessage()
    feed.header.gtfs_realtime_version = "2.0"
    feed.header.timestamp = feed_ts
    for e in entities:
        ent = feed.entity.add()
        ent.id = e["vehicle_id"]
        tu = ent.trip_update
        tu.trip.trip_id = e["trip_id"]
        if e.get("route_id"):
            tu.trip.route_id = e["route_id"]
        tu.vehicle.id = e["vehicle_id"]
        for stop_id, seq, arr in e["stops"]:
            stu = tu.stop_time_update.add()
            stu.stop_id = stop_id
            stu.stop_sequence = seq
            stu.arrival.time = arr
            stu.departure.time = arr
    return feed.SerializeToString()


def test_parse_prediction_feed_extracts_rows_and_stops_ahead():
    data = _make_feed(
        1000,
        [{
            "vehicle_id": "v1", "trip_id": "t1", "route_id": "32",
            "stops": [("100", 5, 1120), ("101", 6, 1300)],
        }],
    )
    rows = scoring._parse_prediction_feed(data)
    assert len(rows) == 2
    assert rows[0] == {
        "feed_ts": 1000, "vehicle_id": "v1", "trip_id": "t1", "route_id": "32",
        "stop_id": "100", "stop_sequence": 5, "stops_ahead": 1,
        "predicted_arrival": 1120,
    }
    # stops_ahead is the position within the vehicle's update list.
    assert rows[1]["stops_ahead"] == 2


def test_parse_prediction_feed_ignores_garbage():
    assert scoring._parse_prediction_feed(b"\xff\xff not a feed") == []


def _predictions_df(rows):
    return pd.DataFrame(rows)


def test_join_computes_signed_error_and_lead():
    # Predicted arrival 1120, actual 1100 → 20 s late; lead = 1120-1010 = 110.
    preds = _predictions_df([{
        "feed_ts": 1010, "vehicle_id": "v1", "trip_id": "t1", "route_id": "32",
        "stop_id": "100", "stop_sequence": 5, "stops_ahead": 1,
        "predicted_arrival": 1120,
    }])
    actuals = pd.DataFrame([{
        "vehicle_id": "v1", "trip_id": "t1", "route_id": "32",
        "stop_id": "100", "stop_sequence": 5, "actual_arrival_ts": 1100,
    }])
    joined = scoring.join_predictions_actuals(preds, actuals)
    assert len(joined) == 1
    r = joined.iloc[0]
    assert r["error_sec"] == 20
    assert r["abs_error_sec"] == 20
    assert r["lead_sec"] == 110
    assert r["lead_bucket"] == "0-2m"  # 110 s lands in [0,120)


def test_lead_bucket_boundaries_are_left_closed():
    # lead_sec exactly 120 should fall into the 2-5m bucket (bins right=False).
    preds = _predictions_df([{
        "feed_ts": 1000, "vehicle_id": "v1", "trip_id": "t1", "route_id": "32",
        "stop_id": "100", "stop_sequence": 5, "stops_ahead": 1,
        "predicted_arrival": 1121,  # lead 121
    }])
    actuals = pd.DataFrame([{
        "vehicle_id": "v1", "trip_id": "t1", "route_id": "32",
        "stop_id": "100", "stop_sequence": 5, "actual_arrival_ts": 1121,
    }])
    joined = scoring.join_predictions_actuals(preds, actuals)
    assert joined.iloc[0]["lead_bucket"] == "2-5m"


def test_join_drops_past_and_implausible():
    preds = _predictions_df([
        # lead <= 0 → dropped (rider never saw a future ETA)
        {"feed_ts": 2000, "vehicle_id": "v1", "trip_id": "t1", "route_id": "1",
         "stop_id": "1", "stop_sequence": 1, "stops_ahead": 1, "predicted_arrival": 1900},
        # implausible residual → dropped (bad join, not bad model)
        {"feed_ts": 1000, "vehicle_id": "v2", "trip_id": "t2", "route_id": "1",
         "stop_id": "2", "stop_sequence": 1, "stops_ahead": 1, "predicted_arrival": 1500},
    ])
    actuals = pd.DataFrame([
        {"vehicle_id": "v1", "trip_id": "t1", "route_id": "1", "stop_id": "1",
         "stop_sequence": 1, "actual_arrival_ts": 1850},
        {"vehicle_id": "v2", "trip_id": "t2", "route_id": "1", "stop_id": "2",
         "stop_sequence": 1, "actual_arrival_ts": 1500 + scoring.MAX_PLAUSIBLE_ERROR_SEC + 10},
    ])
    joined = scoring.join_predictions_actuals(preds, actuals)
    assert joined.empty


def test_join_drops_crossings_before_the_prediction():
    # A later run's prediction joined to the earlier run's crossing of the same
    # (vehicle, trip, stop, seq) -- live matcher reused the trip_id. The
    # residual is well under MAX_PLAUSIBLE_ERROR_SEC, so only this filter
    # catches it.
    preds = _predictions_df([
        {"feed_ts": 10_000, "vehicle_id": "v1", "trip_id": "t1", "route_id": "1",
         "stop_id": "1", "stop_sequence": 1, "stops_ahead": 1, "predicted_arrival": 10_120},
        # crossing inside the tolerance (snapshot granularity) → kept
        {"feed_ts": 10_000, "vehicle_id": "v2", "trip_id": "t2", "route_id": "1",
         "stop_id": "2", "stop_sequence": 1, "stops_ahead": 1, "predicted_arrival": 10_030},
    ])
    actuals = pd.DataFrame([
        {"vehicle_id": "v1", "trip_id": "t1", "route_id": "1", "stop_id": "1",
         "stop_sequence": 1, "actual_arrival_ts": 10_000 - 1_500},
        {"vehicle_id": "v2", "trip_id": "t2", "route_id": "1", "stop_id": "2",
         "stop_sequence": 1,
         "actual_arrival_ts": 10_000 - scoring.PAST_CROSSING_TOLERANCE_SEC},
    ])
    joined = scoring.join_predictions_actuals(preds, actuals)
    assert list(joined["vehicle_id"]) == ["v2"]
    assert joined.attrs["n_past_crossing_dropped"] == 1

    report = scoring.score_report(joined, actuals, "2026-09-16")
    assert report["past_crossing_dropped"] == {
        "n": 1, "frac": 0.5, "tolerance_sec": scoring.PAST_CROSSING_TOLERANCE_SEC,
    }


def test_join_pairs_each_run_with_its_own_crossing():
    # Same vehicle, same trip_id, two runs: the key recurs once per run in the
    # actuals. A prediction made during run 2 must pair with run 2's crossing,
    # not be thrown away against run 1's.
    preds = _predictions_df([
        {"feed_ts": 1_000, "vehicle_id": "v1", "trip_id": "t1", "route_id": "1",
         "stop_id": "1", "stop_sequence": 1, "stops_ahead": 1, "predicted_arrival": 1_100},
        {"feed_ts": 6_000, "vehicle_id": "v1", "trip_id": "t1", "route_id": "1",
         "stop_id": "1", "stop_sequence": 1, "stops_ahead": 1, "predicted_arrival": 6_120},
    ])
    actuals = pd.DataFrame([
        {"vehicle_id": "v1", "trip_id": "t1", "route_id": "1", "stop_id": "1",
         "stop_sequence": 1, "actual_arrival_ts": 1_090},   # run 1
        {"vehicle_id": "v1", "trip_id": "t1", "route_id": "1", "stop_id": "1",
         "stop_sequence": 1, "actual_arrival_ts": 6_100},   # run 2
    ])
    joined = scoring.join_predictions_actuals(preds, actuals)
    assert sorted(joined["error_sec"].tolist()) == [10, 20]
    assert joined.attrs["n_past_crossing_dropped"] == 0

    report = scoring.score_report(joined, actuals, "2026-09-16")
    assert report["n_actual_arrivals"] == 2
    assert report["coverage_frac"] == 1.0


def test_join_scores_arrival_labeled_with_another_trip():
    # Live and batch put the same physical run under different trip_ids. The
    # rider still got an ETA for this vehicle at this stop, so it is scored.
    preds = _predictions_df([
        {"feed_ts": 1_000, "vehicle_id": "v1", "trip_id": "live", "route_id": "1",
         "stop_id": "1", "stop_sequence": 5, "stops_ahead": 1, "predicted_arrival": 1_130},
    ])
    actuals = pd.DataFrame([
        {"vehicle_id": "v1", "trip_id": "batch", "route_id": "1", "stop_id": "1",
         "stop_sequence": 5, "actual_arrival_ts": 1_100},
    ])
    joined = scoring.join_predictions_actuals(preds, actuals)
    assert joined["error_sec"].tolist() == [30]

    report = scoring.score_report(joined, actuals, "2026-12-23", predictions=preds)
    assert report["coverage_frac"] == 1.0


def test_score_report_metrics_and_coverage():
    # Two stops actually arrived; only one was predicted → coverage 0.5.
    preds = _predictions_df([
        {"feed_ts": 1000, "vehicle_id": "v1", "trip_id": "t1", "route_id": "32",
         "stop_id": "100", "stop_sequence": 5, "stops_ahead": 1, "predicted_arrival": 1130},
    ])
    actuals = pd.DataFrame([
        {"vehicle_id": "v1", "trip_id": "t1", "route_id": "32", "stop_id": "100",
         "stop_sequence": 5, "actual_arrival_ts": 1100},  # predicted 30s late
        {"vehicle_id": "v1", "trip_id": "t1", "route_id": "32", "stop_id": "101",
         "stop_sequence": 6, "actual_arrival_ts": 1300},  # never predicted
    ])
    joined = scoring.join_predictions_actuals(preds, actuals)
    report = scoring.score_report(joined, actuals, "2026-06-15")
    assert report["status"] == "ok"
    assert report["coverage_frac"] == 0.5
    assert report["overall"]["bias_sec"] == 30.0
    assert report["overall"]["mae_sec"] == 30.0
    assert report["n_actual_arrivals"] == 2


def test_score_report_empty_join():
    report = scoring.score_report(pd.DataFrame(), pd.DataFrame(), "2026-06-15")
    assert report["status"] == "no_matches"


def test_coverage_gap_cause_tagging():
    # Served feed: v1 predicts its trip t1; v2 is served but only under t2-alt
    # (a trip-inference disagreement) and never for stop 200; v3 never appears in the feed at all.
    preds = _predictions_df([
        {"feed_ts": 1000, "vehicle_id": "v1", "trip_id": "t1", "route_id": "32",
         "stop_id": "100", "stop_sequence": 5, "stops_ahead": 1, "predicted_arrival": 1130},
        {"feed_ts": 1000, "vehicle_id": "v2", "trip_id": "t2-alt", "route_id": "32",
         "stop_id": "199", "stop_sequence": 5, "stops_ahead": 1, "predicted_arrival": 1130},
    ])
    actuals = pd.DataFrame([
        # covered
        {"vehicle_id": "v1", "trip_id": "t1", "route_id": "32", "stop_id": "100",
         "stop_sequence": 5, "actual_arrival_ts": 1100},
        # served vehicle+trip but this stop was never in the served window → stop_missing
        {"vehicle_id": "v1", "trip_id": "t1", "route_id": "32", "stop_id": "101",
         "stop_sequence": 6, "actual_arrival_ts": 1300},
        # vehicle served, but actuals matched it to t2 (live said t2-alt) → trip_mismatch
        {"vehicle_id": "v2", "trip_id": "t2", "route_id": "32", "stop_id": "200",
         "stop_sequence": 5, "actual_arrival_ts": 1300},
        # vehicle never appeared in the served feed → vehicle_absent
        {"vehicle_id": "v3", "trip_id": "t3", "route_id": "88", "stop_id": "300",
         "stop_sequence": 5, "actual_arrival_ts": 1300},
    ])
    joined = scoring.join_predictions_actuals(preds, actuals)
    report = scoring.score_report(joined, actuals, "2026-06-15", predictions=preds)
    assert report["coverage_gap"]["by_cause"] == {
        "stop_missing": 1, "trip_mismatch": 1, "vehicle_absent": 1
    }
    by_route = report["coverage_gap"]["by_route"]
    assert by_route["88"]["uncovered_by_cause"] == {"vehicle_absent": 1}
    assert by_route["32"]["uncovered_by_cause"] == {
        "stop_missing": 1, "trip_mismatch": 1
    }


def test_coverage_gap_no_causes_without_predictions():
    # Backward-compatible: omit the served feed → no cause keys, as before.
    preds = _predictions_df([
        {"feed_ts": 1000, "vehicle_id": "v1", "trip_id": "t1", "route_id": "32",
         "stop_id": "100", "stop_sequence": 5, "stops_ahead": 1, "predicted_arrival": 1130},
    ])
    actuals = pd.DataFrame([
        {"vehicle_id": "v1", "trip_id": "t1", "route_id": "32", "stop_id": "100",
         "stop_sequence": 5, "actual_arrival_ts": 1100},
    ])
    joined = scoring.join_predictions_actuals(preds, actuals)
    report = scoring.score_report(joined, actuals, "2026-06-15")
    assert "by_cause" not in report["coverage_gap"]
    assert all("uncovered_by_cause" not in g
               for g in report["coverage_gap"]["by_route"].values())


def test_physical_stop_coverage_survives_an_empty_join():
    # The only prediction is filtered out (its lead is not positive), but the
    # stop did get an ETA — the report must not be a bare no_matches.
    preds = _predictions_df([
        {"feed_ts": 1000, "vehicle_id": "v1", "trip_id": "t1", "route_id": "32",
         "stop_id": "100", "stop_sequence": 5, "stops_ahead": 1, "predicted_arrival": 1000},
    ])
    actuals = pd.DataFrame([
        {"vehicle_id": "v1", "trip_id": "t1", "route_id": "32", "stop_id": "100",
         "stop_sequence": 5, "actual_arrival_ts": 1100},
    ])
    joined = scoring.join_predictions_actuals(preds, actuals)
    assert joined.empty

    report = scoring.score_report(joined, actuals, "2026-06-15", predictions=preds)
    assert report["status"] == "no_matches"
    assert report["relaxed_coverage"] == {
        "coverage_frac": 1.0, "n_covered": 1, "n_actual": 1,
    }


def test_physical_stop_coverage_excludes_out_of_window_predictions():
    # A prediction for the same vehicle+stop but a different crossing (>1h away)
    # must NOT credit-cover this arrival.
    preds = _predictions_df([
        {"feed_ts": 1000, "vehicle_id": "v1", "trip_id": "A", "route_id": "9",
         "stop_id": "1", "stop_sequence": 3, "stops_ahead": 1, "predicted_arrival": 1100},
    ])
    actuals = pd.DataFrame([
        {"vehicle_id": "v1", "trip_id": "A", "route_id": "9", "stop_id": "1",
         "stop_sequence": 3, "actual_arrival_ts": 1090},  # covered (Δ10s)
        {"vehicle_id": "v1", "trip_id": "B", "route_id": "9", "stop_id": "1",
         "stop_sequence": 3, "actual_arrival_ts": 1100 + scoring.MAX_PLAUSIBLE_ERROR_SEC + 50},
    ])
    rc = scoring.physical_stop_coverage(preds, actuals)
    assert rc == {"coverage_frac": 0.5, "n_covered": 1, "n_actual": 2}


def test_aggregate_stops_ahead_mae_n_weighted_pool():
    # mae_sec is a per-day mean of |error|, so pooling across days must weight by
    # n: day1 (100s, n=100) + day2 (200s, n=300) → (100*100 + 200*300)/400 = 175.
    reports = [
        {"by_stops_ahead": {"1": {"n": 100, "mae_sec": 100.0}}},
        {"by_stops_ahead": {"1": {"n": 300, "mae_sec": 200.0}}},
    ]
    table = scoring._aggregate_stops_ahead_mae(reports, min_n=200)
    assert table == {1: 175}


def test_aggregate_stops_ahead_mae_drops_low_support_and_enforces_monotone():
    reports = [{
        "by_stops_ahead": {
            "1": {"n": 500, "mae_sec": 180.0},
            "2": {"n": 500, "mae_sec": 160.0},   # dips below h1 → lifted to 180
            "3": {"n": 50,  "mae_sec": 999.0},   # under min_n → dropped
            "4": {"n": 500, "mae_sec": 300.0},
        }
    }]
    table = scoring._aggregate_stops_ahead_mae(reports, min_n=200)
    assert table == {1: 180, 2: 180, 4: 300}   # non-decreasing, low-n horizon gone


def test_aggregate_stops_ahead_mae_empty_when_no_support():
    assert scoring._aggregate_stops_ahead_mae([], min_n=200) == {}
    assert scoring._aggregate_stops_ahead_mae(
        [{"by_stops_ahead": {"1": {"n": 10, "mae_sec": 50.0}}}], min_n=200
    ) == {}


def test_to_epoch_seconds_is_resolution_independent():
    # 2026-06-15T12:25:46Z = 1781526346 epoch seconds. pandas 3.0 builds
    # datetime64 at microsecond resolution; the conversion must still land in
    # seconds (the //1e9 bug returned this 1000x low and zeroed every join).
    expected = 1781526346
    for unit in ("s", "ms", "us", "ns"):
        ts = pd.Series(pd.to_datetime([expected], unit="s", utc=True)).astype(f"datetime64[{unit}, UTC]")
        out = scoring._to_epoch_seconds(ts)
        assert int(out.iloc[0]) == expected, f"unit={unit} → {out.iloc[0]}"


# ── Bias-correction accumulation ────────────────────────────────────────────

class TestWeekendBiasWindow:
    """The weekday/weekend residual must never widen past its `since` floor.

    It feeds an accumulating correction that takes precedence over the flat
    table in serving, so re-pooling days already folded in pushes the served
    correction further out on every export.
    """

    def test_since_restriction_is_not_widened_when_empty(self, monkeypatch):
        import src.scoring as sc

        calls = []

        def fake_reports(days, client=None, since=None):
            calls.append(since)
            return [] if since else [{"date": "2026-08-05", "by_stops_ahead_weekend": {
                "weekday": {"1": {"n": 5000, "bias_sec": 12.0}}}}]

        monkeypatch.setattr(sc, "_recent_quality_reports", fake_reports)
        table, dates = sc.live_bias_by_horizon_weekend(days=14, since="2026-08-19")

        assert calls == ["2026-08-19"]          # asked once, never re-asked unrestricted
        assert not any(table.values())
        assert dates == []

    def test_unrestricted_call_still_pools(self, monkeypatch):
        import src.scoring as sc

        monkeypatch.setattr(sc, "_recent_quality_reports", lambda days, client=None, since=None: [
            {"date": "2026-08-05",
             "by_stops_ahead_weekend": {"weekday": {"1": {"n": 5000, "bias_sec": 12.0}}}}
        ])
        table, dates = sc.live_bias_by_horizon_weekend(days=14)
        assert table["weekday"] == {1: 12}
        assert dates == ["2026-08-05"]


class TestBiasAccumulation:
    """The correction must build on itself, not restart from the residual.

    A report's bias is what survived the correction that was live while it was
    measured, so assigning it back as the new correction converges on removing
    only half the error (T <- R with R = B - T settles at T = B/2).
    """

    def _mod(self):
        import importlib.util, os, sys
        from pathlib import Path
        for k in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
            os.environ.setdefault(k, "test")
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root))
        spec = importlib.util.spec_from_file_location(
            "export_worker_data", root / "scripts" / "export_worker_data.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_residual_is_added_to_the_live_table(self):
        acc = self._mod()._accumulate_bias
        # The real 2026-08-13 numbers: +18 live, +34 still measured on top.
        # Half a step, so the table moves toward +52 without landing past it.
        assert acc({1: 18, 2: 14}, {1: 34.2, 2: 31.3})[1] == 35
        assert acc({1: 18}, {1: 34.2}, gain=1.0)[1] == 52

    def test_missing_horizon_starts_from_zero(self):
        acc = self._mod()._accumulate_bias
        assert acc({1: 18}, {2: 30.0}) == {2: 15}
        assert acc(None, {1: 34.2}) == {1: 17}

    def test_damped_accumulation_does_not_ring(self):
        """Under measurement lag a full step oscillates forever; half a step decays.

        A day's residual reaches the exporter only after that day has been
        served and scored, so the correction being folded in is always relative
        to an older table, not the one now live. With ``T <- T + R`` that lag
        puts the loop's poles exactly on the unit circle — it swings around B
        without ever losing amplitude, which is what live bias did over
        2026-08-15..18: -21.7, +1.7, -26.6, -23.9.
        """
        acc = self._mod()._accumulate_bias
        B = 52.0

        def run(gain, steps=9, lag=1):
            table, seen = {}, []
            history = [0]
            for _ in range(steps):
                residual = B - history[max(0, len(history) - 1 - lag)]
                seen.append(residual)
                table = acc(table, {1: residual}, gain=gain)
                history.append(table[1])
            return seen

        full = run(1.0)
        assert max(map(abs, full[-3:])) >= max(map(abs, full[:3]))   # never decays

        damped = run(0.5)
        assert max(map(abs, damped[-3:])) < 0.5 * max(map(abs, damped[:3]))

    def test_accumulation_converges_where_replacement_stalls(self):
        """Simulated loop against a constant raw bias B."""
        acc = self._mod()._accumulate_bias
        B = 52.0

        replace_T = 0.0
        for _ in range(30):
            replace_T = B - replace_T          # the old behaviour: T <- R
        assert abs(B - replace_T) > 20         # stuck removing about half

        table: dict = {}
        for _ in range(30):
            residual = {1: B - table.get(1, 0)}
            table = acc(table, residual)
        assert abs(B - table[1]) <= 1          # closed, damping only slows it

    def test_new_trees_start_without_the_old_models_correction(self):
        start = self._mod()._starting_bias
        live = {
            "bias_by_horizon": {10: -127},
            "bias_calibrated_through": "2026-09-17",
            "bias_by_horizon_weekend": {"weekday": {10: -101}},
        }
        assert start(live, new_trees=True) == (None, None, None)
        assert start(live, new_trees=False) == (
            {10: -127}, "2026-09-17", {"weekday": {10: -101}},
        )

    def test_fingerprint_tracks_the_trees_only(self):
        fp = self._mod()._model_fingerprint
        import numpy as np
        a = {"baseline": 1.0, "flat": {"value": np.array([1.0, 2.0])}}
        b = {"baseline": 1.0, "flat": {"value": np.array([1.0, 3.0])}}
        assert fp(a) == fp(dict(a, bias_by_horizon={1: 84}))   # bands are not the model
        assert fp(a) != fp(b)

    def test_weekend_merge_keeps_what_a_thin_bucket_already_accumulated(self):
        merge = self._mod()._merge_weekend_bias
        flat = {1: 10, 2: 10}
        live = {1: 40, 2: 38}

        # Bucket measured this round: moves by half the residual, off the live value.
        assert merge(flat, live, {1: 12.0})[1] == 46

        # Bucket with no residual at all keeps its accumulation, not the flat table.
        assert merge(flat, live, {}) == live
        assert merge(flat, None, {}) == flat

        # Horizons the split has no support for still fall back to the flat table.
        assert merge({3: 7}, live, {})[3] == 7

    def test_day_after(self):
        day_after = self._mod()._day_after
        assert day_after("2026-08-13") == "2026-08-14"
        assert day_after("2026-08-31") == "2026-09-01"
        # A missing or corrupt stamp must reopen the window, not freeze it.
        assert day_after(None) is None
        assert day_after("not-a-date") is None
