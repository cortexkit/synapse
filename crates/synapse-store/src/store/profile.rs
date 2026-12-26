use super::*;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProfileState {
    pub snapshot: Option<MachineProfile>,
    pub revisioned_machine_profile_hash: Option<String>,
    pub profile_activation_epoch: Option<u64>,
    pub previous_revisioned_machine_profile_hash: Option<String>,
    pub last_rotation_reason: Option<String>,
    pub last_rotation_at_ms: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RotationLedgerEvent {
    pub event_id: String,
    pub old_revisioned_machine_profile_hash: Option<String>,
    pub new_revisioned_machine_profile_hash: String,
    pub old_profile_activation_epoch: Option<u64>,
    pub new_profile_activation_epoch: u64,
    pub changed_fields: Vec<String>,
    pub previous_snapshot: Option<MachineProfile>,
    pub current_snapshot: MachineProfile,
    pub observed_at_ms: u64,
    pub module_generation: u64,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProfileActivation {
    pub state: ProfileState,
    pub rotated: bool,
    pub event: Option<RotationLedgerEvent>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StorageHealthInputs {
    pub previous_revisioned_machine_profile_hash: Option<String>,
    pub current_revisioned_machine_profile_hash: Option<String>,
    pub profile_activation_epoch: Option<u64>,
    pub last_rotation_at_ms: Option<u64>,
    pub last_rotation_reason: Option<String>,
    pub rotation_event_count: u64,
}

impl SynapseStore {
    pub fn next_module_generation(&self) -> Result<u64, SynapseStoreError> {
        Ok(self.store.with_conn_fenced(|tx| {
            let current = tx.query_row(
                "SELECT module_generation FROM module_meta WHERE id = 0",
                [],
                |row| row_u64(row, 0),
            )?;
            let next = current + 1;
            tx.execute(
                "UPDATE module_meta SET module_generation = ?1 WHERE id = 0",
                params![sql_i64(next)?],
            )?;
            Ok(next)
        })?)
    }

    pub fn profile_state(&self) -> Result<ProfileState, SynapseStoreError> {
        let state = self.store.with_conn(|conn| {
            conn.query_row(
                "SELECT snapshot_json, revisioned_machine_profile_hash,
                         profile_activation_epoch, previous_revisioned_machine_profile_hash,
                          last_rotation_reason, last_rotation_at_ms
                  FROM profile_state WHERE id = 0",
                [],
                profile_state_from_row,
            )
        })?;
        validate_profile_state(&state)?;
        Ok(state)
    }

    /// Observe and durably activate a collected profile. The first observation
    /// creates epoch 1; a changed revisioned hash performs the snapshot, epoch,
    /// and rotation event writes in one fenced transaction.
    pub fn observe_profile(
        &self,
        profile: &MachineProfile,
        observed_at_ms: u64,
        module_generation: u64,
    ) -> Result<ProfileActivation, SynapseStoreError> {
        let current_hash = profile.revisioned_hash();
        let current_snapshot_json = serde_json::to_string(profile)?;
        let activation = self.store.with_conn_fenced(|tx| {
            let persisted = tx.query_row(
                "SELECT snapshot_json, revisioned_machine_profile_hash,
                         profile_activation_epoch, previous_revisioned_machine_profile_hash,
                          last_rotation_reason, last_rotation_at_ms
                  FROM profile_state WHERE id = 0",
                [],
                profile_state_from_row,
            )?;
            validate_profile_state(&persisted).map_err(to_sql_error)?;
            let Some(old_hash) = persisted.revisioned_machine_profile_hash.clone() else {
                if persisted.snapshot.is_some() || persisted.profile_activation_epoch.is_some() {
                    return Err(rusqlite::Error::InvalidQuery);
                }
                tx.execute(
                    "UPDATE profile_state SET snapshot_json = ?1,
                         revisioned_machine_profile_hash = ?2,
                         profile_activation_epoch = 1
                     WHERE id = 0 AND revisioned_machine_profile_hash IS NULL
                       AND profile_activation_epoch IS NULL",
                    params![&current_snapshot_json, &current_hash],
                )?;
                let state = ProfileState {
                    snapshot: Some(profile.clone()),
                    revisioned_machine_profile_hash: Some(current_hash.clone()),
                    profile_activation_epoch: Some(1),
                    previous_revisioned_machine_profile_hash: None,
                    last_rotation_reason: None,
                    last_rotation_at_ms: None,
                };
                return Ok(ProfileActivation {
                    state,
                    rotated: false,
                    event: None,
                });
            };
            let old_epoch = persisted
                .profile_activation_epoch
                .ok_or_else(|| rusqlite::Error::InvalidQuery)?;
            if old_epoch == 0 || !is_digest(&old_hash) {
                return Err(rusqlite::Error::InvalidQuery);
            }
            if old_hash == current_hash {
                return Ok(ProfileActivation {
                    state: persisted,
                    rotated: false,
                    event: None,
                });
            }

            let previous_snapshot = persisted.snapshot.clone();
            let changed_fields = previous_snapshot
                .as_ref()
                .map(|previous| changed_profile_fields(previous, profile))
                .unwrap_or_else(|| vec!["unknown_previous_snapshot".to_string()]);
            let reason = if previous_snapshot.is_some() {
                changed_fields.join(",")
            } else {
                "unknown_previous_snapshot".to_string()
            };
            let next_epoch = old_epoch
                .checked_add(1)
                .ok_or_else(|| rusqlite::Error::InvalidQuery)?;
            let update_count = tx.execute(
                "UPDATE profile_state SET snapshot_json = ?1,
                     revisioned_machine_profile_hash = ?2,
                     profile_activation_epoch = ?3,
                     previous_revisioned_machine_profile_hash = ?4,
                      last_rotation_reason = ?5,
                       last_rotation_at_ms = ?6
                  WHERE id = 0 AND revisioned_machine_profile_hash = ?7
                   AND profile_activation_epoch = ?8",
                params![
                    &current_snapshot_json,
                    &current_hash,
                    sql_i64(next_epoch)?,
                    &old_hash,
                    &reason,
                    sql_i64(observed_at_ms)?,
                    &old_hash,
                    sql_i64(old_epoch)?,
                ],
            )?;
            if update_count != 1 {
                let adopted = tx.query_row(
                    "SELECT snapshot_json, revisioned_machine_profile_hash,
                         profile_activation_epoch, previous_revisioned_machine_profile_hash,
                          last_rotation_reason, last_rotation_at_ms
                  FROM profile_state WHERE id = 0",
                    [],
                    profile_state_from_row,
                )?;
                if adopted.revisioned_machine_profile_hash.as_deref() == Some(current_hash.as_str())
                {
                    return Ok(ProfileActivation {
                        state: adopted,
                        rotated: false,
                        event: None,
                    });
                }
                return Err(rusqlite::Error::InvalidQuery);
            }
            if changed_fields
                .iter()
                .any(|field| field == "chip_model" || field == "arch")
            {
                set_aside_self_checks(tx)?;
            }
            let event_id = rotation_event_id(&current_hash, next_epoch);
            let previous_snapshot_json = previous_snapshot
                .as_ref()
                .map(serde_json::to_string)
                .transpose()
                .map_err(|error| rusqlite::Error::ToSqlConversionFailure(Box::new(error)))?;
            let changed_fields_json = serde_json::to_string(&changed_fields)
                .map_err(|error| rusqlite::Error::ToSqlConversionFailure(Box::new(error)))?;
            tx.execute(
                "INSERT INTO profile_rotation_events (
                     event_id, old_revisioned_machine_profile_hash,
                     new_revisioned_machine_profile_hash, old_profile_activation_epoch,
                     new_profile_activation_epoch, changed_fields_json,
                     previous_snapshot_json, current_snapshot_json, observed_at_ms,
                     module_generation, created_at_ms
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?9)",
                params![
                    &event_id,
                    &old_hash,
                    &current_hash,
                    sql_i64(old_epoch)?,
                    sql_i64(next_epoch)?,
                    changed_fields_json,
                    previous_snapshot_json,
                    &current_snapshot_json,
                    sql_i64(observed_at_ms)?,
                    sql_i64(module_generation)?,
                ],
            )?;
            let event = rotation_event_tx(tx, &event_id)?;
            let state = ProfileState {
                snapshot: Some(profile.clone()),
                revisioned_machine_profile_hash: Some(current_hash.clone()),
                profile_activation_epoch: Some(next_epoch),
                previous_revisioned_machine_profile_hash: Some(old_hash),
                last_rotation_reason: Some(reason),
                last_rotation_at_ms: Some(observed_at_ms),
            };
            Ok(ProfileActivation {
                state,
                rotated: true,
                event: Some(event),
            })
        })?;
        if activation.rotated {
            if let Some(event) = activation.event.as_ref() {
                if event.changed_fields.iter().any(|field| field == "os_build") {
                    tracing::warn!(
                        target: "cert",
                        epoch = event.new_profile_activation_epoch,
                        changed_fields = %event.changed_fields.join(","),
                        "machine profile rotation"
                    );
                } else {
                    tracing::info!(
                        target: "cert",
                        epoch = event.new_profile_activation_epoch,
                        changed_fields = %event.changed_fields.join(","),
                        "machine profile rotation"
                    );
                }
            }
        }
        Ok(activation)
    }

    pub fn activate_profile(
        &self,
        profile: &MachineProfile,
        observed_at_ms: u64,
        module_generation: u64,
    ) -> Result<ProfileActivation, SynapseStoreError> {
        self.observe_profile(profile, observed_at_ms, module_generation)
    }

    pub fn rotation_events(&self) -> Result<Vec<RotationLedgerEvent>, SynapseStoreError> {
        let ids = self.store.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT event_id FROM profile_rotation_events
                 ORDER BY new_profile_activation_epoch ASC, event_id ASC",
            )?;
            let ids = stmt
                .query_map([], |row| row.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ids)
        })?;
        ids.iter()
            .map(|event_id| {
                self.rotation_event(event_id)?.ok_or_else(|| {
                    SynapseStoreError::Decode(format!("missing rotation event {event_id}"))
                })
            })
            .collect()
    }

    pub fn rotation_event(
        &self,
        event_id: &str,
    ) -> Result<Option<RotationLedgerEvent>, SynapseStoreError> {
        Ok(self
            .store
            .with_conn(|conn| rotation_event_conn(conn, event_id))?)
    }

    /// Return persisted values used to add storage information to health responses,
    /// without changing the existing machine-profile hash calculation or its
    /// compatibility behavior.
    pub fn storage_health_inputs(&self) -> Result<StorageHealthInputs, SynapseStoreError> {
        let state = self.profile_state()?;
        let rotation_event_count = self.store.with_conn(|conn| {
            conn.query_row("SELECT COUNT(*) FROM profile_rotation_events", [], |row| {
                row_u64(row, 0)
            })
        })?;
        Ok(StorageHealthInputs {
            previous_revisioned_machine_profile_hash: state
                .previous_revisioned_machine_profile_hash,
            current_revisioned_machine_profile_hash: state.revisioned_machine_profile_hash,
            profile_activation_epoch: state.profile_activation_epoch,
            last_rotation_at_ms: state.last_rotation_at_ms,
            last_rotation_reason: state.last_rotation_reason,
            rotation_event_count,
        })
    }
}

fn is_digest(value: &str) -> bool {
    value.len() == 64
        && value.bytes().all(|byte| byte.is_ascii_hexdigit())
        && value.bytes().all(|byte| !byte.is_ascii_uppercase())
}

fn validate_profile_state(state: &ProfileState) -> Result<(), SynapseStoreError> {
    match (
        state.snapshot.as_ref(),
        state.revisioned_machine_profile_hash.as_deref(),
        state.profile_activation_epoch,
    ) {
        (None, None, None) => {}
        (Some(snapshot), Some(hash), Some(epoch)) if epoch > 0 && is_digest(hash) => {
            if snapshot.revisioned_hash() != hash {
                return Err(SynapseStoreError::ProfileStateCorrupt(
                    "snapshot does not match revisioned profile hash".to_string(),
                ));
            }
        }
        (None, Some(hash), Some(epoch)) if epoch > 0 && is_digest(hash) => {}
        _ => {
            return Err(SynapseStoreError::ProfileStateCorrupt(
                "profile snapshot, revisioned hash, and positive epoch are inconsistent"
                    .to_string(),
            ));
        }
    }
    if let Some(previous_hash) = state.previous_revisioned_machine_profile_hash.as_deref() {
        if !is_digest(previous_hash) {
            return Err(SynapseStoreError::ProfileStateCorrupt(
                "previous revisioned profile hash is malformed".to_string(),
            ));
        }
    }
    Ok(())
}

fn profile_state_from_row(row: &Row<'_>) -> rusqlite::Result<ProfileState> {
    let snapshot_json: Option<String> = row.get(0)?;
    let snapshot = snapshot_json
        .as_deref()
        .map(serde_json::from_str)
        .transpose()
        .map_err(|error| {
            rusqlite::Error::FromSqlConversionFailure(
                0,
                rusqlite::types::Type::Text,
                Box::new(error),
            )
        })?;
    Ok(ProfileState {
        snapshot,
        revisioned_machine_profile_hash: row.get(1)?,
        profile_activation_epoch: row_optional_u64(row, 2)?,
        previous_revisioned_machine_profile_hash: row.get(3)?,
        last_rotation_reason: row.get(4)?,
        last_rotation_at_ms: row_optional_u64(row, 5)?,
    })
}

/// This store came from another computer, for example with a Mac that was copied
/// to a new one. A self-check says how a model calculates on one chip, and its
/// id doesn't name the chip, so the results found here must not count under it.
/// A lane that passed there keeps a passed row, because that is how the start
/// finds the lanes to check again by itself.
fn set_aside_self_checks(tx: &rusqlite::Transaction<'_>) -> rusqlite::Result<()> {
    tx.execute(
        "UPDATE catalog_self_checks
         SET check_id = 'another computer: ' || check_id, os_build = 'another computer'
         WHERE os_build != 'another computer'",
        [],
    )?;
    Ok(())
}

fn changed_profile_fields(previous: &MachineProfile, current: &MachineProfile) -> Vec<String> {
    let mut changed = Vec::new();
    if previous.os_build != current.os_build {
        changed.push("os_build".to_string());
    }
    if previous.arch != current.arch {
        changed.push("arch".to_string());
    }
    if previous.chip_model != current.chip_model {
        changed.push("chip_model".to_string());
    }
    if previous.ram_class != current.ram_class {
        changed.push("ram_class".to_string());
    }
    if previous.ane_subtype != current.ane_subtype {
        changed.push("ane_subtype".to_string());
    }
    if previous.engine_identities != current.engine_identities {
        changed.push("engine_identities".to_string());
    }
    changed.sort_unstable();
    changed
}

fn rotation_event_id(new_hash: &str, epoch: u64) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"rotation-ledger-v1\0");
    hasher.update(new_hash.as_bytes());
    hasher.update(epoch.to_be_bytes());
    hex::encode(hasher.finalize())
}

fn rotation_event_conn(
    conn: &rusqlite::Connection,
    event_id: &str,
) -> rusqlite::Result<Option<RotationLedgerEvent>> {
    let raw = conn
        .query_row(
            "SELECT event_id, old_revisioned_machine_profile_hash,
                    new_revisioned_machine_profile_hash, old_profile_activation_epoch,
                    new_profile_activation_epoch, changed_fields_json,
                    previous_snapshot_json, current_snapshot_json, observed_at_ms,
                    module_generation, created_at_ms
             FROM profile_rotation_events WHERE event_id = ?1",
            params![event_id],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, Option<String>>(1)?,
                    row.get::<_, String>(2)?,
                    row_optional_u64(row, 3)?,
                    row_u64(row, 4)?,
                    row.get::<_, String>(5)?,
                    row.get::<_, Option<String>>(6)?,
                    row.get::<_, String>(7)?,
                    row_u64(row, 8)?,
                    row_u64(row, 9)?,
                    row_u64(row, 10)?,
                ))
            },
        )
        .optional()?;
    let Some((
        event_id,
        old_hash,
        new_hash,
        old_epoch,
        new_epoch,
        changed_fields_json,
        previous_snapshot_json,
        current_snapshot_json,
        observed_at_ms,
        module_generation,
        created_at_ms,
    )) = raw
    else {
        return Ok(None);
    };
    let changed_fields: Vec<String> =
        serde_json::from_str(&changed_fields_json).map_err(|error| {
            rusqlite::Error::FromSqlConversionFailure(
                5,
                rusqlite::types::Type::Text,
                Box::new(error),
            )
        })?;
    let previous_snapshot = previous_snapshot_json
        .as_deref()
        .map(serde_json::from_str)
        .transpose()
        .map_err(|error| {
            rusqlite::Error::FromSqlConversionFailure(
                6,
                rusqlite::types::Type::Text,
                Box::new(error),
            )
        })?;
    let current_snapshot: MachineProfile =
        serde_json::from_str(&current_snapshot_json).map_err(|error| {
            rusqlite::Error::FromSqlConversionFailure(
                7,
                rusqlite::types::Type::Text,
                Box::new(error),
            )
        })?;
    Ok(Some(RotationLedgerEvent {
        event_id,
        old_revisioned_machine_profile_hash: old_hash,
        new_revisioned_machine_profile_hash: new_hash,
        old_profile_activation_epoch: old_epoch,
        new_profile_activation_epoch: new_epoch,
        changed_fields,
        previous_snapshot,
        current_snapshot,
        observed_at_ms,
        module_generation,
        created_at_ms,
    }))
}

fn rotation_event_tx(
    tx: &rusqlite::Transaction<'_>,
    event_id: &str,
) -> rusqlite::Result<RotationLedgerEvent> {
    rotation_event_conn(tx, event_id)?.ok_or(rusqlite::Error::QueryReturnedNoRows)
}

fn to_sql_error(error: SynapseStoreError) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(error))
}
