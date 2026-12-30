.PHONY: install pipeline pipeline-date train learn export deploy r2-lifecycle share-assets r2-cors og \
        sanity validate-off-route \
        check-gtfs check-snapshots \
        push-feed serve-feed test-worker smoke score route-mae review-quality diagnose \
        measure-dwell help

# Days processed concurrently by `make pipeline` / `make learn`.
# Each worker peaks at ~3-5 GB on current (July+) days — 4 workers pushed a
# 16 GB machine ~12 GB into swap (measured 2026-09-18) — so keep ≤ 3 there.
PARALLEL ?= 3

# Long-running targets hold off idle sleep for as long as they run: a laptop
# that dozed on battery froze a training-data regeneration for 75 min
# (2026-09-18). macOS only; elsewhere this is empty and the commands run as-is.
# Closing the lid still sleeps the machine on battery.
KEEP_AWAKE := $(shell command -v caffeinate >/dev/null 2>&1 && echo caffeinate -i)

# ── Setup ──────────────────────────────────────────────────────────────────

install:
	pip install -e ".[dev]"

# ── Data pipeline ──────────────────────────────────────────────────────────

# Days labeled by `make pipeline`: the live_v2 trainer uses the latest 21,
# plus the 14 before them for its historical tables.
LABEL_DAYS ?= 36
# Share of snapshots kept as training rows (the trainer samples below it anyway).
KEEP_PCT ?= 10

## Label the last LABEL_DAYS days (training rows + live side tables; skips done days)
pipeline:
	$(KEEP_AWAKE) python scripts/run_pipeline.py --all --parallel $(PARALLEL) \
		--keep-pct $(KEEP_PCT) --since $$(python -c "import datetime as d;print(d.date.today()-d.timedelta(days=$(LABEL_DAYS)))")

## Run the pipeline for a single date: make pipeline-date DATE=2026-06-01
pipeline-date:
	$(KEEP_AWAKE) python scripts/run_pipeline.py --date $(DATE)

# ── Model ──────────────────────────────────────────────────────────────────

## Train the live_v2 model (src/train_live.py) on the latest 21 labeled days
train:
	$(KEEP_AWAKE) python -m src.train_live --parallel $(PARALLEL)

## Full learning cycle: regenerate training data (parallel) + train the model
learn: pipeline train

## Measure real per-route-type stop dwell from the labelled parquets.
## Writes models/dwell.joblib, which `make export` bakes into the served feed
## as the gap between each stop's arrival and departure. Static — rerun only
## after a large batch of new training days.
measure-dwell:
	$(KEEP_AWAKE) python scripts/measure_dwell.py --days 14 --out models/dwell.joblib

# ── Cloudflare Worker ──────────────────────────────────────────────────────

## Serialise GTFS + model and upload both to R2
export:
	python scripts/export_worker_data.py

## Deploy the Cloudflare Worker (requires Node >=22)
deploy:
	cd worker && bash -c 'source ~/.nvm/nvm.sh && nvm use 24 && \
		npx wrangler deploy --var GIT_COMMIT:$$(git rev-parse --short HEAD)'

## Apply the bucket's R2 lifecycle rules (docs/collector_rules.md §5). Needs a
## wrangler login with R2 admin rights — the .env S3 token cannot set lifecycle
## config. Idempotent: a prefix that already has a rule is left alone.
r2-lifecycle:
	cd worker && bash -c 'source ~/.nvm/nvm.sh && nvm use 24 && \
		if npx wrangler r2 bucket lifecycle list gtfs-lviv | grep -q "predictions/"; then \
			echo "predictions/ rule already present"; \
		else \
			npx wrangler r2 bucket lifecycle add gtfs-lviv delete-old-predictions predictions/ \
				--expire-days 14 --force; \
		fi && npx wrangler r2 bucket lifecycle list gtfs-lviv'

## Render worker/og.png, the docs page's share image (Pillow via uv).
## Then make share-assets, and bump ?v= on og.png in worker/index.html.
og:
	uv run scripts/og.py

## Upload the docs page's share image and icons (worker/*.png, favicon.svg)
## to R2 under feed/ — the only public path besides / that the WAF lets through.
share-assets:
	cd worker && bash -c 'source ~/.nvm/nvm.sh && nvm use 24 && \
		for f in og.png favicon-32.png apple-touch-icon.png favicon.svg; do \
			case $$f in *.svg) t=image/svg+xml;; *) t=image/png;; esac; \
			npx wrangler r2 object put gtfs-lviv/feed/$$f --file $$f --content-type $$t \
				--cache-control "public, max-age=86400" --remote; \
		done'

## Public read CORS on the bucket, so browsers (share-card checkers, web
## apps) can load feed/* from other origins. Overwrites the bucket's CORS config.
r2-cors:
	cd worker && bash -c 'source ~/.nvm/nvm.sh && nvm use 24 && \
		printf "%s" "{\"rules\":[{\"allowed\":{\"origins\":[\"*\"],\"methods\":[\"GET\",\"HEAD\"]},\"maxAgeSeconds\":86400}]}" > /tmp/gtfs-lviv-cors.json && \
		npx wrangler r2 bucket cors set gtfs-lviv --file /tmp/gtfs-lviv-cors.json --force && \
		npx wrangler r2 bucket cors list gtfs-lviv'

## Export then deploy in one step
release: export deploy

# ── Validation & checks ────────────────────────────────────────────────────

## Push one TripUpdates snapshot to R2 (requires exported data in R2)
push-feed:
	python scripts/push_feed.py

## Push to R2 continuously every 10 s (keeps the live feed fresh)
serve-feed:
	$(KEEP_AWAKE) python scripts/push_feed.py --loop 10

## Unit-test the worker's /health verdicts (no network)
test-worker:
	bash -c 'source ~/.nvm/nvm.sh && nvm use 24 && node --test tests/worker_health.test.mjs'

## Smoke-test the live worker as a drop-in TripUpdates feed.
## Override target with SMOKE_URL=... (e.g. a preview deploy or local dev).
smoke:
	pytest tests/test_smoke.py -v

## Score live ETA quality for a day: make score DATE=2026-06-15 [OUT=report.json]
score:
	$(KEEP_AWAKE) python -m src.scoring --date $(or $(DATE),$(shell date -u +%F)) $(if $(OUT),--out $(OUT),)

## Score a day and print its per-route MAE digest (default: the day that just closed)
route-mae:
	$(KEEP_AWAKE) python scripts/route_mae.py $(if $(DATE),--date $(DATE),) --no-publish --no-issue

## Gather a day's quality report + issue notes for review (default: yesterday)
review-quality:
	python scripts/review_quality.py $(if $(DATE),--date $(DATE),)

## On-demand AI diagnosis of a scored day, posted to the issue (needs .[ai])
diagnose:
	python scripts/diagnose.py $(if $(DATE),--date $(DATE),)

## Sanity-check R2 collection health
sanity:
	python scripts/sanity_check.py

## Validate off-route detection on a real day's data
validate-off-route:
	python scripts/validate_off_route.py

## Test GTFS static loading
check-gtfs:
	python scripts/step1_load_gtfs.py

## Test snapshot reading from R2
check-snapshots:
	python scripts/step2_verify_snapshots.py

# ── Help ───────────────────────────────────────────────────────────────────

help:
	@echo ""
	@echo "  install              Install Python dependencies"
	@echo ""
	@echo "  pipeline             Run pipeline for all days (incremental, PARALLEL=$(PARALLEL))"
	@echo "  pipeline-date DATE=  Run pipeline for a single date"
	@echo "  train                Train the live_v2 model (latest 21 days)"
	@echo "  learn                pipeline + train in one step"
	@echo ""
	@echo "  export               Upload GTFS + model to R2"
	@echo "  deploy               Deploy Cloudflare Worker"
	@echo "  release              export + deploy"
	@echo "  r2-lifecycle         Apply R2 lifecycle rules (predictions/ 14 d)"
	@echo "  og                   Render worker/og.png (then share-assets + bump ?v=)"
	@echo "  share-assets         Upload og.png + icons to R2 feed/"
	@echo ""
	@echo "  push-feed            Push one TripUpdates snapshot to R2"
	@echo "  serve-feed           Push to R2 every 10 s (live feed daemon)"
	@echo "  test-worker          Unit-test the worker's /health verdicts"
	@echo "  smoke                Smoke-test the live worker feed"
	@echo "  score DATE=          Score live ETA quality for a day (default: today)"
	@echo "  route-mae DATE=      Print a day's per-route MAE digest (default: the day that just closed)"
	@echo "  review-quality DATE= Gather a day's report + issue notes for review (default: yesterday)"
	@echo "  diagnose DATE=       On-demand AI diagnosis posted to the issue (default: yesterday)"
	@echo "  sanity               Check R2 collection health"
	@echo "  validate-off-route   Validate off-route detection"
	@echo "  check-gtfs           Test GTFS static loading"
	@echo "  check-snapshots      Test R2 snapshot reading"
	@echo ""
