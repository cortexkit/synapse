//! Constructors for the facts Synapse publishes in `causes.json`.

use cortexkit_causes::{Cause, Started, Value, MAX_CAUSES, MAX_SAFE_INTEGER, MAX_VALUE_TEXT_CHARS};
use serde_json::{json, Value as Json};

use crate::{catalog::CatalogEntry, resolved_catalog_lane, ModelTask, RuntimeState};

#[derive(Clone)]
pub(crate) struct Model {
    id: String,
    name: Option<String>,
}

impl From<&CatalogEntry> for Model {
    fn from(entry: &CatalogEntry) -> Self {
        Self {
            id: entry.id.clone(),
            name: Some(entry.name.clone()),
        }
    }
}

impl Model {
    pub(crate) fn for_lane(runtime: &RuntimeState, lane: &str) -> Self {
        resolved_catalog_lane(runtime, lane)
            .map_or_else(|| Self::preload(lane), |(entry, _)| entry.into())
    }

    pub(crate) fn preload(id: &str) -> Self {
        Self {
            id: id.into(),
            name: None,
        }
    }

    fn value(self) -> Value {
        match self.name {
            Some(name) => Value::thing_named(self.id, name),
            None => Value::thing(self.id),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Memory {
    Computer,
    Unspecified,
}

impl Memory {
    fn value(self) -> Option<Value> {
        match self {
            Self::Computer => Some(Value::choice("computer")),
            Self::Unspecified => None,
        }
    }
}

macro_rules! plain {
    ($($name:ident => $group:literal),* $(,)?) => {$ (
        pub(crate) fn $name() -> Cause { Cause::new(stringify!($name), $group) }
    )*};
}

macro_rules! for_model {
    ($($name:ident => $group:literal),* $(,)?) => {$ (
        pub(crate) fn $name(model: Model) -> Cause {
            Cause::new(stringify!($name), $group).with_value("model", model.value())
        }
    )*};
}

plain! {
    could_not_start => "defect",
    data_from_newer_version => "update",
    data_in_use => "other",
    data_replaced => "other",
    data_unusable => "disk",
    busy => "wait",
    disk_full => "disk",
    engine_part_missing => "update",
    gpu_check_failed => "defect",
    gpu_restart_needed => "update",
    models_folder_unusable => "disk",
    no_usable_gpu => "other",
    recordings_folder_unusable => "disk",
    text_too_long => "input",
    took_too_long => "wait",
    work_crashed => "defect",
    work_interrupted => "wait",
}

for_model! {
    download_certificate_refused => "connection",
    download_damaged => "connection",
    download_interrupted => "wait",
    download_lost_connection => "connection",
    model_check_failed => "defect",
    model_downloading => "wait",
    model_in_use => "wait",
    model_not_downloaded => "not_found",
}

pub(crate) fn not_started(cause: Cause) -> Cause {
    cause.with_started(Started::from("no"))
}

/// Adds the admission fact to causes that were already attached while checking
/// a request. Call only when the operation makes changes and made none.
pub(crate) fn mark_not_started(detail: &mut Option<Json>) {
    if let Some(entries) = detail
        .as_mut()
        .and_then(|object| object.get_mut("causes"))
        .and_then(Json::as_array_mut)
    {
        for entry in entries {
            entry["started"] = json!("no");
        }
    }
}

pub(crate) fn download_refused(model: Model, status: Option<u16>) -> Cause {
    optional(
        Cause::new("download_refused", "provider").with_value("model", model.value()),
        "status",
        status.map(|value| Value::name(value.to_string())),
    )
}

pub(crate) fn gpu_driver_old(needed: &'static str) -> Cause {
    Cause::new("gpu_driver_old", "update").with_value("needed", Value::name(needed))
}

pub(crate) fn memory_full(model: Option<Model>, memory: Memory) -> Cause {
    let cause = optional(Cause::new("memory_full", "limit"), "memory", memory.value());
    optional(cause, "model", model.map(Model::value))
}

pub(crate) fn model_getting_ready(model: Option<Model>, left: Option<u64>) -> Cause {
    let cause = optional(
        Cause::new("model_getting_ready", "wait"),
        "model",
        model.map(Model::value),
    );
    optional(
        cause,
        "left",
        left.filter(in_wire_range).map(Value::duration),
    )
}

pub(crate) fn model_paused(until: Option<u64>) -> Cause {
    optional(
        Cause::new("model_paused", "wait"),
        "until",
        until.filter(in_wire_range).map(Value::time),
    )
}

pub(crate) fn model_resting(model: Option<Model>, until: Option<u64>) -> Cause {
    let cause = optional(
        Cause::new("model_resting", "wait"),
        "model",
        model.map(Model::value),
    );
    optional(cause, "until", until.filter(in_wire_range).map(Value::time))
}

pub(crate) fn model_too_big(model: Model, memory: Memory) -> Cause {
    optional(
        Cause::new("model_too_big", "limit").with_value("model", model.value()),
        "memory",
        memory.value(),
    )
}

pub(crate) fn model_unknown(asked_for: &str) -> Cause {
    let name: String = asked_for
        .chars()
        .filter(|ch| !ch.is_control())
        .take(MAX_VALUE_TEXT_CHARS)
        .collect();
    Cause::new("model_unknown", "not_found").with_value("asked_for", Value::name(name))
}

/// None for writing text: the catalog has no model that a person could download
/// for it.
pub(crate) fn no_model_for_task(task: ModelTask) -> Option<Cause> {
    let task = match task {
        ModelTask::Embed => "search",
        ModelTask::Rerank => "ranking",
        ModelTask::Generate => return None,
    };
    Some(Cause::new("no_model_for_task", "not_found").with_value("task", Value::choice(task)))
}

pub(crate) fn no_room_for_model(model: Model, free: Option<u64>, needed: Option<u64>) -> Cause {
    let cause = Cause::new("no_room_for_model", "disk").with_value("model", model.value());
    let cause = optional(cause, "free", free.filter(in_wire_range).map(Value::size));
    optional(
        cause,
        "needed",
        needed.filter(in_wire_range).map(Value::size),
    )
}

fn optional(cause: Cause, name: &str, value: Option<Value>) -> Cause {
    match value {
        Some(value) => cause.with_value(name, value),
        None => cause,
    }
}

fn in_wire_range(value: &u64) -> bool {
    *value <= MAX_SAFE_INTEGER
}

/// A refused request can name an id that is empty after removing controls. Do
/// not put an invalid value on the wire, or invent a name for it.
pub(crate) fn attach_to_detail(detail: &mut Option<Json>, cause: Cause) {
    if cause.check().is_err() {
        return;
    }
    let detail = detail.get_or_insert_with(|| json!({}));
    if let Some(fields) = detail.as_object_mut() {
        if let Some(entries) = fields
            .entry("causes")
            .or_insert_with(|| json!([]))
            .as_array_mut()
        {
            if entries.len() < MAX_CAUSES {
                entries.push(cause.to_json_value());
            }
        }
    }
}
