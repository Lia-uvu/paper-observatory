PRAGMA foreign_keys = ON;

CREATE TABLE items (
    item_id          TEXT PRIMARY KEY,
    source           TEXT NOT NULL,
    external_id      TEXT NOT NULL,
    kind             TEXT NOT NULL,
    headline         TEXT NOT NULL,
    content          TEXT NOT NULL,
    canonical_url    TEXT NOT NULL,
    published_at     TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    first_seen_at    TEXT NOT NULL,
    last_seen_at     TEXT NOT NULL,
    current_version  TEXT NOT NULL DEFAULT '',
    status           TEXT NOT NULL DEFAULT 'candidate'
                     CHECK (status IN ('candidate', 'included', 'excluded')),
    metadata_json    TEXT NOT NULL DEFAULT '{}',
    UNIQUE (source, external_id)
);

CREATE INDEX items_published_idx ON items(published_at);
CREATE INDEX items_first_seen_idx ON items(first_seen_at);
CREATE INDEX items_status_idx ON items(status);

CREATE TABLE item_versions (
    item_id          TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    version          TEXT NOT NULL,
    headline         TEXT NOT NULL,
    content          TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    fetched_at       TEXT NOT NULL,
    content_hash     TEXT NOT NULL,
    metadata_json    TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (item_id, version)
);

CREATE TABLE item_authors (
    item_id          TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    author_order     INTEGER NOT NULL,
    name             TEXT NOT NULL,
    affiliation      TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (item_id, author_order)
);

CREATE TABLE item_tags (
    item_id          TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    namespace        TEXT NOT NULL,
    tag              TEXT NOT NULL,
    source           TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    PRIMARY KEY (item_id, namespace, tag, source)
);

CREATE INDEX item_tags_lookup_idx ON item_tags(namespace, tag);

CREATE TABLE query_defs (
    query_id         TEXT PRIMARY KEY,
    search_query     TEXT NOT NULL,
    tags_json        TEXT NOT NULL DEFAULT '[]',
    enabled          INTEGER NOT NULL DEFAULT 1,
    updated_at       TEXT NOT NULL
);

CREATE TABLE item_matches (
    item_id          TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    query_id         TEXT NOT NULL REFERENCES query_defs(query_id),
    first_matched_at TEXT NOT NULL,
    last_matched_at  TEXT NOT NULL,
    PRIMARY KEY (item_id, query_id)
);

CREATE TABLE fetch_runs (
    run_id           TEXT PRIMARY KEY,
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

CREATE INDEX fetch_runs_waterline_idx ON fetch_runs(source, status, until_at);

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

CREATE TABLE weekly_reports (
    report_id        TEXT PRIMARY KEY,
    since_at         TEXT NOT NULL,
    until_at         TEXT NOT NULL,
    body             TEXT NOT NULL,
    created_at       TEXT NOT NULL
);

CREATE VIRTUAL TABLE items_fts USING fts5(
    item_id UNINDEXED,
    headline,
    content,
    tokenize = 'unicode61'
);

PRAGMA user_version = 1;

