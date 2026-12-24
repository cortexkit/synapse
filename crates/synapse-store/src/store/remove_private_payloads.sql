-- The store is part of every backup, so it must not hold what people said or
-- wrote. Transcripts now live in files that backups leave out; jobs keep only
-- counts and sizes of their texts.

-- Speech results of an older version can't be moved to files from here, so
-- its finished jobs go with them. Startup deletes the recordings left behind.
DELETE FROM media_observation_pages;
DELETE FROM media_jobs;
DELETE FROM media_objects;
ALTER TABLE media_jobs DROP COLUMN result;
-- The media_objects row that holds the size, hash and lifetime of the job's
-- result file.
ALTER TABLE media_jobs ADD COLUMN result_object TEXT;
ALTER TABLE media_objects DROP COLUMN output;
ALTER TABLE media_objects ADD COLUMN kind TEXT NOT NULL DEFAULT 'audio'
    CHECK (kind IN ('audio', 'result'));

-- The CASE keeps the JSON functions away from a value that isn't JSON; SQLite
-- doesn't promise to evaluate the sides of an AND in order.
UPDATE jobs
SET params_json = CAST(json_remove(CAST(params_json AS TEXT), '$.items', '$.texts') AS BLOB)
WHERE CASE WHEN json_valid(CAST(params_json AS TEXT))
      THEN json_type(CAST(params_json AS TEXT), '$.items') = 'array'
        OR json_type(CAST(params_json AS TEXT), '$.texts') = 'array'
      ELSE 0 END;

-- A second copy of each vector that nothing read. The rows stay: a retry skips
-- the items they name.
ALTER TABLE checkpoints DROP COLUMN result;

-- Deleted values stay readable in free pages, and backups copy those too, until
-- the file is rewritten once. A rewrite can't run inside a migration and can
-- fail on a full disk, so this flag stays until one has succeeded. Every start of
-- the module raises module_generation, so 0 means a new store with nothing to
-- erase.
ALTER TABLE module_meta ADD COLUMN vacuum_pending INTEGER NOT NULL DEFAULT 0;
UPDATE module_meta SET vacuum_pending = 1 WHERE module_generation > 0;
