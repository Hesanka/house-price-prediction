-- Run once in the Neon SQL editor.
CREATE TABLE IF NOT EXISTS predictions (
  request_id      text PRIMARY KEY,
  created_at      timestamptz NOT NULL DEFAULT now(),
  model_version   text NOT NULL,
  source          text NOT NULL DEFAULT 'api',
  predicted_price double precision NOT NULL CHECK (predicted_price > 0),
  latency_ms      double precision NOT NULL CHECK (latency_ms >= 0),
  location_known  boolean NOT NULL DEFAULT true,
  features        jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
  request_id   text PRIMARY KEY REFERENCES predictions(request_id),
  actual_price double precision NOT NULL CHECK (actual_price > 0),
  created_at   timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS requests (
  event_id      text PRIMARY KEY,
  created_at    timestamptz NOT NULL DEFAULT now(),
  model_version text NOT NULL,
  path          text NOT NULL,
  source        text NOT NULL DEFAULT 'api',
  status        integer NOT NULL CHECK (status BETWEEN 100 AND 599),
  latency_ms    double precision NOT NULL CHECK (latency_ms >= 0)
);
CREATE TABLE IF NOT EXISTS snapshots (
  id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  created_at    timestamptz NOT NULL DEFAULT now(),
  kind          text NOT NULL CHECK (kind IN ('release', 'monitor')),
  model_version text NOT NULL,
  payload       jsonb NOT NULL
);
CREATE INDEX IF NOT EXISTS predictions_time ON predictions(created_at);
CREATE INDEX IF NOT EXISTS requests_time ON requests(created_at);
CREATE INDEX IF NOT EXISTS snapshots_lookup ON snapshots(kind, model_version, created_at DESC);
