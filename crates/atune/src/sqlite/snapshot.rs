//! The complete storage snapshot, read inside one transaction: trial state
//! rows in bounded batches, outbox records, and the statement probe the unit
//! tests use to assert that bound.

#[cfg(test)]
use super::SqliteStorage;
use super::{encode, outbox, read};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::storage::{
    Cursor, OutboxKey, OutboxRecord, Scope, SnapshotConsistency, SnapshotRequest, StateBlob,
    StorageSnapshot,
};
use rusqlite::{Connection, OptionalExtension, types};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Deref;

/// Keep a state batch below `SQLite`'s conservative 999-variable limit.
///
/// A state key occupies three bound variables (`scope`, `owner`, and `name`).
/// `SQLite` builds with a larger limit are common, but 300 keys remains valid
/// for every supported build and keeps a request bounded without needing a
/// temporary table.
pub(super) const SNAPSHOT_STATE_SCOPES_PER_QUERY: usize = 300;

type SnapshotStateRow = (String, i64, String, String, i64, String);
type SnapshotOutboxRow = (OutboxKey, String, String, String, String);

/// The structural events exposed by the `SQLite` snapshot test seam.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "production reads build these events, but only the test probe reads their fields"
    )
)]
pub(super) enum SnapshotStatement {
    StateBatch {
        scope_count: usize,
        bind_count: usize,
    },
    OutboxPayload,
}

#[derive(Debug, Default)]
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the snapshot query probe is a test seam; only tests build one"
    )
)]
pub(super) struct SnapshotQueryProbe {
    pub(super) statements: Vec<SnapshotStatement>,
}

/// Reads all requested state rows with one bounded set query per chunk.
pub(super) fn snapshot_states<C: Deref<Target = Connection>>(
    tx: &C,
    scopes: impl IntoIterator<Item = Scope>,
    mut observe: impl FnMut(SnapshotStatement),
) -> Result<BTreeMap<Scope, StateBlob>> {
    let requested: Vec<_> = scopes
        .into_iter()
        .map(|scope| {
            let (kind, owner, name) = encode::scope_key(&scope);
            let name = name.to_owned();
            (scope, kind, owner, name)
        })
        .collect();
    let requested_by_key: BTreeMap<_, _> = requested
        .iter()
        .map(|(scope, kind, owner, name)| {
            (((*kind).to_owned(), *owner, name.clone()), scope.clone())
        })
        .collect();

    let mut states = BTreeMap::new();
    for chunk in requested.chunks(SNAPSHOT_STATE_SCOPES_PER_QUERY) {
        read_snapshot_state_chunk(tx, chunk, &requested_by_key, &mut observe, &mut states)?;
    }
    Ok(states)
}

fn read_snapshot_state_chunk<C: Deref<Target = Connection>>(
    tx: &C,
    chunk: &[(Scope, &'static str, i64, String)],
    requested_by_key: &BTreeMap<(String, i64, String), Scope>,
    observe: &mut impl FnMut(SnapshotStatement),
    states: &mut BTreeMap<Scope, StateBlob>,
) -> Result<()> {
    let placeholders = (0..chunk.len())
        .map(|_| "(?, ?, ?)")
        .collect::<Vec<_>>()
        .join(", ");
    let query = format!(
        "SELECT scope, owner, name, kind, version, data FROM state
             WHERE (scope, owner, name) IN ({placeholders})
             ORDER BY scope ASC, owner ASC, name ASC"
    );
    let bindings: Vec<_> = chunk
        .iter()
        .flat_map(|(_, kind, owner, name)| {
            [
                types::Value::Text((*kind).to_owned()),
                types::Value::Integer(*owner),
                types::Value::Text(name.clone()),
            ]
        })
        .collect();
    let mut statement = tx
        .prepare(&query)
        .map_err(|err| encode::sql("preparing snapshot state batch", &err))?;
    observe(SnapshotStatement::StateBatch {
        scope_count: chunk.len(),
        bind_count: bindings.len(),
    });
    let rows = statement
        .query_map(rusqlite::params_from_iter(bindings), |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, i64>(4)?,
                row.get::<_, String>(5)?,
            ))
        })
        .map_err(|err| encode::sql("reading snapshot state batch", &err))?;
    insert_snapshot_states(rows, requested_by_key, states)
}

fn insert_snapshot_states(
    rows: impl Iterator<Item = rusqlite::Result<SnapshotStateRow>>,
    requested_by_key: &BTreeMap<(String, i64, String), Scope>,
    states: &mut BTreeMap<Scope, StateBlob>,
) -> Result<()> {
    for row in rows {
        let row = row.map_err(|err| encode::sql("reading a snapshot state row", &err))?;
        insert_snapshot_state(requested_by_key, states, row)?;
    }
    Ok(())
}

fn insert_snapshot_state(
    requested_by_key: &BTreeMap<(String, i64, String), Scope>,
    states: &mut BTreeMap<Scope, StateBlob>,
    row: (String, i64, String, String, i64, String),
) -> Result<()> {
    let (scope_kind, owner, name, kind, raw_version, data) = row;
    let scope = requested_by_key
        .get(&(scope_kind.clone(), owner, name.clone()))
        .cloned()
        .ok_or_else(|| {
            Error::Storage(format!(
                "sqlite: snapshot state row {scope_kind}:{owner}:{name} was not requested"
            ))
        })?;
    let version = u32::try_from(raw_version).map_err(|_| {
        Error::Storage(format!(
            "sqlite: snapshot state version {raw_version} is not a u32"
        ))
    })?;
    states.insert(
        scope,
        StateBlob::new(kind, version, encode::from_json("snapshot state", &data)?),
    );
    Ok(())
}

/// Reads every outbox payload for one study in one deterministic joined query.
pub(super) fn snapshot_outboxes<C: Deref<Target = Connection>>(
    tx: &C,
    study: StudyId,
    mut observe: impl FnMut(SnapshotStatement),
) -> Result<Vec<OutboxRecord>> {
    let mut statement = tx
        .prepare(
            "SELECT o.trial, o.worker, o.epoch, o.phase, o.terminal,
                    o.intent, o.completed_effects
             FROM outbox AS o
             JOIN trial AS t ON t.id = o.trial
             WHERE t.study = ?1
             ORDER BY o.trial ASC, o.worker ASC, o.epoch ASC",
        )
        .map_err(|err| encode::sql("preparing snapshot outbox payload", &err))?;
    observe(SnapshotStatement::OutboxPayload);
    let rows = statement
        .query_map([encode::to_i64(study.get())], snapshot_outbox_columns)
        .map_err(|err| encode::sql("reading snapshot outbox payload", &err))?;

    rows.map(decode_snapshot_outbox).collect()
}

fn decode_snapshot_outbox(row: rusqlite::Result<SnapshotOutboxRow>) -> Result<OutboxRecord> {
    let (key, phase, terminal, intent, completed_effects) =
        row.map_err(|err| encode::sql("reading a snapshot outbox row", &err))?;
    outbox::decode_outbox_record(key, &phase, &terminal, &intent, &completed_effects)
}

fn snapshot_outbox_columns(row: &rusqlite::Row<'_>) -> rusqlite::Result<SnapshotOutboxRow> {
    Ok((
        OutboxKey::new(
            TrialId::new(encode::to_u64(row.get::<_, i64>(0)?)),
            WorkerId::new(encode::to_u64(row.get::<_, i64>(1)?)),
            encode::to_u64(row.get::<_, i64>(2)?),
        ),
        row.get::<_, String>(3)?,
        row.get::<_, String>(4)?,
        row.get::<_, String>(5)?,
        row.get::<_, String>(6)?,
    ))
}

/// Reads the complete `SQLite`-backed storage snapshot inside one transaction.
pub(super) fn read_snapshot_tx<C: Deref<Target = Connection>, F>(
    tx: &C,
    request: &SnapshotRequest,
    mut observe: F,
) -> Result<StorageSnapshot>
where
    F: FnMut(SnapshotStatement),
{
    let head: Option<i64> = tx
        .query_row(
            "SELECT seq FROM study WHERE id = ?1",
            [encode::to_i64(request.study().get())],
            |row| row.get(0),
        )
        .optional()
        .map_err(|err| encode::sql("reading a study head for a snapshot", &err))?;
    let head = encode::to_u64(head.ok_or_else(|| encode::no_study(request.study()))?);
    let deltas = read::load_deltas(tx, request.study(), request.cursor())?;
    let cursor = Cursor::new(head.max(request.cursor().get()));

    let mut scopes = request.concrete_scopes(&deltas);
    add_named_snapshot_scopes(tx, request, &mut scopes)?;

    let states = snapshot_states(tx, scopes, &mut observe)?;
    let outboxes = if request.includes_outbox() {
        snapshot_outboxes(tx, request.study(), &mut observe)?
    } else {
        Vec::new()
    };

    Ok(StorageSnapshot::new(
        deltas,
        cursor,
        states,
        outboxes,
        SnapshotConsistency::Atomic,
    ))
}

fn add_named_snapshot_scopes<C: Deref<Target = Connection>>(
    tx: &C,
    request: &SnapshotRequest,
    scopes: &mut BTreeSet<Scope>,
) -> Result<()> {
    let named_prefixes: Vec<_> = request.named_prefixes().collect();
    if named_prefixes.is_empty() {
        return Ok(());
    }
    let names = {
        let mut statement = tx
            .prepare(
                "SELECT name FROM state
                     WHERE scope = 'named' AND owner = ?1
                     ORDER BY name ASC",
            )
            .map_err(|err| encode::sql("preparing named snapshot state enumeration", &err))?;
        statement
            .query_map([encode::to_i64(request.study().get())], |row| {
                row.get::<_, String>(0)
            })
            .map_err(|err| encode::sql("enumerating named snapshot state", &err))?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|err| encode::sql("reading named snapshot state", &err))?
    };
    for name in names {
        if named_prefixes.iter().any(|prefix| name.starts_with(prefix)) {
            scopes.insert(Scope::Named(request.study(), name));
        }
    }
    Ok(())
}

#[cfg(test)]
impl SqliteStorage {
    pub(super) fn read_snapshot_with_probe(
        &self,
        request: &SnapshotRequest,
    ) -> Result<(StorageSnapshot, SnapshotQueryProbe)> {
        let mut probe = SnapshotQueryProbe::default();
        let snapshot = self.read(|tx| {
            read_snapshot_tx(tx, request, |statement| probe.statements.push(statement))
        })?;
        Ok((snapshot, probe))
    }
}
