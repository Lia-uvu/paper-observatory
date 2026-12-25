PRAGMA foreign_keys = OFF;

CREATE TABLE item_embeddings (
    item_id       TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    model         TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    vector_json   TEXT NOT NULL,
    embedded_at   TEXT NOT NULL,
    PRIMARY KEY (item_id, model)
);

CREATE TABLE domain_clusters (
    domain_id         TEXT NOT NULL REFERENCES domains(domain_id) ON DELETE CASCADE,
    cluster_id        TEXT NOT NULL,
    parent_cluster_id TEXT,
    level             INTEGER NOT NULL,
    summary           TEXT NOT NULL DEFAULT '',
    built_at          TEXT NOT NULL,
    PRIMARY KEY (domain_id, cluster_id),
    FOREIGN KEY (domain_id, parent_cluster_id)
        REFERENCES domain_clusters(domain_id, cluster_id) ON DELETE CASCADE
);

CREATE INDEX domain_clusters_parent_idx
    ON domain_clusters(domain_id, parent_cluster_id);

CREATE TABLE domain_cluster_members (
    domain_id   TEXT NOT NULL,
    cluster_id  TEXT NOT NULL,
    item_id     TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    role        TEXT NOT NULL DEFAULT 'primary'
                CHECK (role IN ('primary', 'secondary')),
    PRIMARY KEY (domain_id, cluster_id, item_id),
    FOREIGN KEY (domain_id, cluster_id)
        REFERENCES domain_clusters(domain_id, cluster_id) ON DELETE CASCADE
);

CREATE INDEX domain_cluster_members_item_idx
    ON domain_cluster_members(domain_id, item_id);

CREATE TABLE tree_snapshots (
    domain_id         TEXT NOT NULL REFERENCES domains(domain_id) ON DELETE CASCADE,
    snapshot_at       TEXT NOT NULL,
    cluster_id        TEXT NOT NULL,
    parent_cluster_id TEXT,
    level             INTEGER NOT NULL,
    summary           TEXT NOT NULL DEFAULT '',
    built_at          TEXT NOT NULL,
    PRIMARY KEY (domain_id, snapshot_at, cluster_id),
    FOREIGN KEY (domain_id, snapshot_at, parent_cluster_id)
        REFERENCES tree_snapshots(domain_id, snapshot_at, cluster_id) ON DELETE CASCADE
);

CREATE INDEX tree_snapshots_parent_idx
    ON tree_snapshots(domain_id, snapshot_at, parent_cluster_id);

CREATE TABLE tree_snapshot_members (
    domain_id   TEXT NOT NULL,
    snapshot_at TEXT NOT NULL,
    cluster_id  TEXT NOT NULL,
    item_id     TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    role        TEXT NOT NULL DEFAULT 'primary'
                CHECK (role IN ('primary', 'secondary')),
    PRIMARY KEY (domain_id, snapshot_at, cluster_id, item_id),
    FOREIGN KEY (domain_id, snapshot_at, cluster_id)
        REFERENCES tree_snapshots(domain_id, snapshot_at, cluster_id) ON DELETE CASCADE
);

CREATE INDEX tree_snapshot_members_item_idx
    ON tree_snapshot_members(domain_id, snapshot_at, item_id);

CREATE TABLE curation_runs (
    run_id          TEXT PRIMARY KEY,
    domain_id       TEXT NOT NULL REFERENCES domains(domain_id) ON DELETE CASCADE,
    snapshot_at     TEXT NOT NULL,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    status          TEXT NOT NULL
                    CHECK (status IN ('running', 'success', 'error')),
    model           TEXT NOT NULL,
    prompt          TEXT NOT NULL,
    stdout          TEXT NOT NULL DEFAULT '',
    stderr          TEXT NOT NULL DEFAULT '',
    submission_json TEXT NOT NULL DEFAULT '',
    error           TEXT NOT NULL DEFAULT ''
);

CREATE INDEX curation_runs_domain_idx
    ON curation_runs(domain_id, snapshot_at, started_at);

PRAGMA user_version = 3;
PRAGMA foreign_keys = ON;
