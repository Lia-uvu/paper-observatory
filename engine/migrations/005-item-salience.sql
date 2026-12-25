PRAGMA foreign_keys = OFF;

CREATE TABLE item_salience (
    domain_id        TEXT NOT NULL,
    snapshot_at      TEXT NOT NULL,
    item_id          TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    role             TEXT NOT NULL,
    landmark_score   REAL NOT NULL DEFAULT 0.0,
    challenger_score REAL NOT NULL DEFAULT 0.0,
    taste_score      REAL,
    is_fresh         INTEGER NOT NULL DEFAULT 0,
    features_json    TEXT NOT NULL DEFAULT '{}',
    scored_at        TEXT NOT NULL,
    PRIMARY KEY (domain_id, snapshot_at, item_id),
    FOREIGN KEY (domain_id) REFERENCES domains(domain_id) ON DELETE CASCADE
);

CREATE INDEX item_salience_lookup_idx
    ON item_salience(domain_id, snapshot_at, role, landmark_score DESC, challenger_score DESC);

PRAGMA user_version = 5;
PRAGMA foreign_keys = ON;
