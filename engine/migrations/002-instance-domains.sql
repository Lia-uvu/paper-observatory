PRAGMA foreign_keys = OFF;

CREATE TABLE domains (
    domain_id        TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    description      TEXT NOT NULL DEFAULT '',
    config_path      TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

CREATE TABLE domain_items (
    domain_id        TEXT NOT NULL REFERENCES domains(domain_id) ON DELETE CASCADE,
    item_id          TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    status           TEXT NOT NULL DEFAULT 'candidate'
                     CHECK (status IN ('candidate', 'included', 'excluded')),
    first_seen_at    TEXT NOT NULL,
    last_seen_at     TEXT NOT NULL,
    PRIMARY KEY (domain_id, item_id)
);

CREATE INDEX domain_items_status_idx ON domain_items(domain_id, status);
CREATE INDEX domain_items_first_seen_idx ON domain_items(domain_id, first_seen_at);

CREATE TABLE domain_queries (
    domain_id        TEXT NOT NULL REFERENCES domains(domain_id) ON DELETE CASCADE,
    query_id         TEXT NOT NULL,
    search_query     TEXT NOT NULL,
    tags_json        TEXT NOT NULL DEFAULT '[]',
    enabled          INTEGER NOT NULL DEFAULT 1,
    updated_at       TEXT NOT NULL,
    PRIMARY KEY (domain_id, query_id)
);

CREATE TABLE domain_item_matches (
    domain_id        TEXT NOT NULL,
    item_id          TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    query_id         TEXT NOT NULL,
    first_matched_at TEXT NOT NULL,
    last_matched_at  TEXT NOT NULL,
    PRIMARY KEY (domain_id, item_id, query_id),
    FOREIGN KEY (domain_id, query_id)
        REFERENCES domain_queries(domain_id, query_id) ON DELETE CASCADE
);

CREATE TABLE domain_item_tags (
    domain_id        TEXT NOT NULL REFERENCES domains(domain_id) ON DELETE CASCADE,
    item_id          TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    namespace        TEXT NOT NULL,
    tag              TEXT NOT NULL,
    source           TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    PRIMARY KEY (domain_id, item_id, namespace, tag, source)
);

CREATE INDEX domain_item_tags_lookup_idx
    ON domain_item_tags(domain_id, namespace, tag);

-- The v1 database represented exactly one model-welfare project. Seed that
-- domain only when migrating real v1 state; a fresh database remains empty
-- until the CLI syncs its configured domains.
INSERT INTO domains(domain_id, name, description, config_path, created_at, updated_at)
SELECT 'model-welfare', 'Model Welfare',
       'Migrated from the v1 model-welfare project',
       'domains/model-welfare/domain.toml',
       COALESCE((SELECT MIN(first_seen_at) FROM items), strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
       strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
WHERE EXISTS (SELECT 1 FROM items)
   OR EXISTS (SELECT 1 FROM query_defs)
   OR EXISTS (SELECT 1 FROM fetch_runs)
   OR EXISTS (SELECT 1 FROM weekly_reports);

INSERT INTO domain_items(domain_id, item_id, status, first_seen_at, last_seen_at)
SELECT 'model-welfare', item_id, status, first_seen_at, last_seen_at
FROM items
WHERE EXISTS (SELECT 1 FROM domains WHERE domain_id = 'model-welfare');

INSERT INTO domain_queries(domain_id, query_id, search_query, tags_json, enabled, updated_at)
SELECT 'model-welfare', query_id, search_query, tags_json, enabled, updated_at
FROM query_defs;

INSERT INTO domain_item_matches(
    domain_id, item_id, query_id, first_matched_at, last_matched_at
)
SELECT 'model-welfare', item_id, query_id, first_matched_at, last_matched_at
FROM item_matches;

INSERT INTO domain_item_tags(domain_id, item_id, namespace, tag, source, created_at)
SELECT 'model-welfare', item_id, namespace, tag, source, created_at
FROM item_tags
WHERE namespace IN ('query', 'topic');

DELETE FROM item_tags WHERE namespace IN ('query', 'topic');

DROP INDEX fetch_runs_waterline_idx;
ALTER TABLE fetch_run_queries RENAME TO legacy_fetch_run_queries;
ALTER TABLE fetch_runs RENAME TO legacy_fetch_runs;
ALTER TABLE weekly_reports RENAME TO legacy_weekly_reports;

CREATE TABLE fetch_runs (
    run_id           TEXT PRIMARY KEY,
    domain_id        TEXT NOT NULL REFERENCES domains(domain_id) ON DELETE CASCADE,
    source           TEXT NOT NULL,
    started_at       TEXT NOT NULL,
    finished_at      TEXT,
    status           TEXT NOT NULL CHECK (status IN ('running', 'success', 'partial', 'error')),
    since_at         TEXT NOT NULL,
    until_at         TEXT NOT NULL,
    query_count      INTEGER NOT NULL DEFAULT 0,
    fetched_count    INTEGER NOT NULL DEFAULT 0,
    inserted_count   INTEGER NOT NULL DEFAULT 0,
    updated_count    INTEGER NOT NULL DEFAULT 0,
    error            TEXT NOT NULL DEFAULT ''
);

CREATE INDEX fetch_runs_waterline_idx
    ON fetch_runs(domain_id, source, status, until_at);

INSERT INTO fetch_runs
SELECT run_id, 'model-welfare', source, started_at, finished_at, status,
       since_at, until_at, query_count, fetched_count, inserted_count,
       updated_count, error
FROM legacy_fetch_runs;

CREATE TABLE fetch_run_queries (
    run_id           TEXT NOT NULL REFERENCES fetch_runs(run_id) ON DELETE CASCADE,
    query_id         TEXT NOT NULL,
    request_url      TEXT NOT NULL,
    total_results    INTEGER,
    returned_count   INTEGER NOT NULL DEFAULT 0,
    status           TEXT NOT NULL CHECK (status IN ('success', 'error')),
    error            TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, query_id)
);

INSERT INTO fetch_run_queries
SELECT run_id, query_id, request_url, total_results, returned_count, status, error
FROM legacy_fetch_run_queries;

CREATE TABLE weekly_reports (
    report_id        TEXT PRIMARY KEY,
    domain_id        TEXT NOT NULL REFERENCES domains(domain_id) ON DELETE CASCADE,
    since_at         TEXT NOT NULL,
    until_at         TEXT NOT NULL,
    body             TEXT NOT NULL,
    created_at       TEXT NOT NULL
);

INSERT INTO weekly_reports
SELECT report_id, 'model-welfare', since_at, until_at, body, created_at
FROM legacy_weekly_reports;

DROP TABLE legacy_fetch_run_queries;
DROP TABLE legacy_fetch_runs;
DROP TABLE legacy_weekly_reports;
DROP TABLE item_matches;
DROP TABLE query_defs;

PRAGMA user_version = 2;
PRAGMA foreign_keys = ON;
