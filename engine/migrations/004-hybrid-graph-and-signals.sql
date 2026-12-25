PRAGMA foreign_keys = OFF;

ALTER TABLE items ADD COLUMN tldr TEXT NOT NULL DEFAULT '';
ALTER TABLE items ADD COLUMN endorsement_json TEXT NOT NULL DEFAULT '{}';

CREATE TABLE item_links (
    src_item_id TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    dst_ref     TEXT NOT NULL,
    link_type   TEXT NOT NULL,
    context     TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    PRIMARY KEY (src_item_id, dst_ref, link_type)
);

CREATE INDEX item_links_dst_idx ON item_links(dst_ref);

PRAGMA user_version = 4;
PRAGMA foreign_keys = ON;
