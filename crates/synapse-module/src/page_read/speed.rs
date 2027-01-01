use super::*;
use rusqlite::OptionalExtension;

const TABLE: &[u8] = include_bytes!("speed-table.png");

pub(crate) fn seconds_per_table(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> Result<Option<f64>, WireOperationError> {
    let (id, _) = self_check_key(state, entry, backend)?;
    state.store.sqlite().with_conn(|conn| {
        conn.query_row("SELECT seconds_per_table FROM catalog_self_checks WHERE check_id=?1 AND state='passed'", [&id], |r| r.get(0)).optional().map(Option::flatten)
    }).map_err(catalog_store_error)
}

pub(super) fn record_speed(
    state: &ModuleState,
    id: &str,
    generation: u64,
    elapsed: Duration,
) -> Result<(), WireOperationError> {
    let seconds = ((elapsed.as_secs_f64() * 10.0).round() / 10.0).max(0.1);
    state
        .store
        .sqlite()
        .with_conn_fenced(|tx| {
            let changed = tx.execute(
                "UPDATE catalog_self_checks SET seconds_per_table=?3
             WHERE check_id=?1 AND generation=?2 AND state='passed' AND seconds_per_table IS NULL",
                rusqlite::params![id, crate::sqlite_integer::sql_i64(generation)?, seconds],
            )?;
            if changed != 0 {
                store::enqueue_models_changed(tx, now_ms())?;
            }
            Ok(())
        })
        .map_err(catalog_store_error)
}

pub(crate) fn measure_if_missing(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    host: &Host,
) -> Result<(), WireOperationError> {
    let id = &host.check_id;
    let generation = state.store.sqlite().with_conn(|conn| {
        conn.query_row(
            "SELECT generation FROM catalog_self_checks WHERE check_id=?1 AND state='passed' AND seconds_per_table IS NULL",
            [id],
            |row| crate::sqlite_integer::row_u64(row, 0),
        ).optional()
    }).map_err(catalog_store_error)?;
    let Some(generation) = generation else {
        return Ok(());
    };
    let lane = backend.lane_id(&entry.id);
    let mut failure = None;
    let elapsed = media_jobs::speed::while_installed(state, entry, backend, || {
        transcribe_self_check::measure_second_run(|| {
            host.read(
                &lane,
                Task::Table.prompt(host::declaration(entry)),
                backend.max_tokens.expect("page ceiling") as u32,
                TABLE.to_vec(),
                None,
                None,
            )
            .map(|_| ())
            .inspect_err(|error| {
                failure = Some(error.clone());
            })
        })
    });
    if let Some(error) = failure {
        return Err(error);
    }
    if let Some(elapsed) = elapsed {
        record_speed(state, id, generation, elapsed)?;
    }
    Ok(())
}
