//! The kurobako **solver** protocol, implemented against atune's samplers.
//!
//! [kurobako](https://github.com/optuna/kurobako) is Optuna's Rust benchmark
//! harness. It drives an external solver over a pair of pipes, one
//! newline-delimited JSON message per line (`kurobako_core`'s `epi` — external
//! program interface). This module is the **solver side** of that protocol:
//! kurobako `ask` becomes an atune sampler suggestion, kurobako `tell` becomes
//! an atune observation.
//!
//! # The message flow, exactly
//!
//! 1. On startup the solver emits one [`SolverMessage::SolverSpecCast`] telling
//!    kurobako its name and the search-space kinds it can handle.
//! 2. Then it serves a request loop, keyed by `solver_id` so one process can
//!    back several concurrent studies:
//!    - [`CreateSolverCast`](SolverMessage::CreateSolverCast) — a *cast* (no
//!      reply): translate the problem's parameter domain into an atune
//!      [`SpaceSchema`] and start a session
//!      seeded from kurobako's `random_seed`.
//!    - [`AskCall`](SolverMessage::AskCall) — reply
//!      [`AskReply`](SolverMessage::AskReply): sample the next point, encode it
//!      positionally as `Vec<f64>` in the domain's variable order.
//!    - [`TellCall`](SolverMessage::TellCall) — reply
//!      [`TellReply`](SolverMessage::TellReply): fold the evaluated objective
//!      back into the session's history.
//!    - [`DropSolverCast`](SolverMessage::DropSolverCast) — drop the session.
//!
//! # Trial ids
//!
//! kurobako owns the trial-id counter and sends its next value as
//! `next_trial_id` on every [`AskCall`](SolverMessage::AskCall); the solver assigns that id to the new
//! trial and replies with the counter advanced by one (it consumes exactly one
//! id per ask). Internally the session numbers trials densely from zero — that
//! internal number is what seeds the sampler — and maps kurobako's id onto it so
//! a later `tell` finds the right trial.
//!
//! # Domain translation
//!
//! | kurobako range + distribution | atune [`Distribution`] |
//! |---|---|
//! | `CONTINUOUS` + `UNIFORM` | `Float { low, high, log: false }` |
//! | `CONTINUOUS` + `LOG_UNIFORM` | `Float { low, high, log: true }` |
//! | `DISCRETE [low, high)` + `UNIFORM` | `Int(low, high − 1)` |
//! | `DISCRETE [low, high)` + `LOG_UNIFORM` | `Int(low, high − 1, log)` |
//! | `CATEGORICAL` | `Cat(choices)` |
//!
//! kurobako's numeric ranges are half-open (`high` exclusive); atune's are
//! closed. For a discrete range the exclusive upper bound maps to the inclusive
//! `high − 1`. For a continuous range the single excluded endpoint has measure
//! zero, so it is mapped directly — the only faithful choice given closed atune
//! ranges, and documented here rather than hidden.
//!
//! # Fidelity is not modelled
//!
//! These samplers do not prune or do multi-fidelity, so every `ask` requests
//! evaluation to the problem's **last** step (`next_step = last`), exactly as
//! kurobako's own random solver does in its non-multi-fidelity mode. The
//! advertised [`Capability`] therefore omit `Concurrent`, `MultiObjective`
//! and `Conditional`; the internal history model already tracks in-flight
//! (`Running`) trials, so enabling `Concurrent` later is a one-line capability
//! change — but it is left off because it cannot be verified without the
//! kurobako binary, which is not installed here.

use crate::harness::{record, suggest};
use crate::sampler::SamplerKind;
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::TrialState;
use serde::de::Deserializer;
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

/// The synthetic study id every session's view uses.
const STUDY: atune_core::id::StudyId = atune_core::id::StudyId::new(0);

// ---------------------------------------------------------------- wire format

/// A message on the kurobako solver protocol.
///
/// A field-for-field mirror of `kurobako_core::epi::solver::SolverMessage`:
/// internally tagged on `"type"` in `SCREAMING_SNAKE_CASE`, every message on one
/// JSON line. The variants a solver *sends* and the ones it *receives* share one
/// enum because that is how the wire format is defined.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "SCREAMING_SNAKE_CASE")]
#[allow(
    missing_docs,
    reason = "a faithful mirror of an external wire format; the protocol is the specification"
)]
pub enum SolverMessage {
    /// Sent once at startup: the solver's specification.
    SolverSpecCast { spec: SolverSpec },
    /// Create a solver session for a problem, seeded by `random_seed`.
    CreateSolverCast {
        solver_id: u64,
        random_seed: u64,
        problem: ProblemSpec,
    },
    /// Drop a solver session.
    DropSolverCast { solver_id: u64 },
    /// Ask for the next trial; `next_trial_id` is kurobako's id counter.
    AskCall { solver_id: u64, next_trial_id: u64 },
    /// The asked trial, and the advanced id counter.
    AskReply {
        trial: NextTrial,
        next_trial_id: u64,
    },
    /// Report an evaluated trial.
    TellCall {
        solver_id: u64,
        trial: EvaluatedTrial,
    },
    /// Acknowledge a `tell`.
    TellReply,
    /// Any failure, reported in place of the expected reply.
    ErrorReply {
        kind: ErrorKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        message: Option<String>,
    },
}

/// The solver's specification (mirror of `kurobako_core::solver::SolverSpec`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(missing_docs, reason = "wire mirror; see SolverMessage")]
pub struct SolverSpec {
    pub name: String,
    #[serde(default)]
    pub attrs: BTreeMap<String, String>,
    #[serde(default)]
    pub capabilities: Vec<Capability>,
}

/// A solver capability (mirror of `kurobako_core::solver::Capability`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[allow(missing_docs, reason = "wire mirror; see SolverMessage")]
pub enum Capability {
    UniformContinuous,
    UniformDiscrete,
    LogUniformContinuous,
    LogUniformDiscrete,
    Categorical,
    Conditional,
    MultiObjective,
    Concurrent,
}

/// A kurobako error kind (mirror of `kurobako_core::ErrorKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[allow(missing_docs, reason = "wire mirror; see SolverMessage")]
pub enum ErrorKind {
    InvalidInput,
    IoError,
    UnexpectedEos,
    Incapable,
    UnevaluableParams,
    Bug,
    Other,
}

/// A problem specification — only the fields the solver reads.
///
/// serde ignores the rest (`name`, `values_domain`, `attrs`, `reference_point`)
/// by default, so this stays minimal without rejecting a full `ProblemSpec`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(missing_docs, reason = "wire mirror; see SolverMessage")]
pub struct ProblemSpec {
    pub params_domain: Domain,
    #[serde(default)]
    pub steps: Steps,
}

/// A parameter domain: an ordered list of variables (mirror of
/// `kurobako_core::domain::Domain`, a newtype over the vector).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(missing_docs, reason = "wire mirror; see SolverMessage")]
pub struct Domain(pub Vec<Variable>);

/// One domain variable (mirror of `kurobako_core::domain::Variable`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(missing_docs, reason = "wire mirror; see SolverMessage")]
pub struct Variable {
    pub name: String,
    pub range: Range,
    #[serde(default = "uniform_distribution")]
    pub distribution: KurobakoDistribution,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint: Option<serde_json::Value>,
}

/// The prior distribution of a variable (mirror of
/// `kurobako_core::domain::Distribution`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[allow(missing_docs, reason = "wire mirror; see SolverMessage")]
pub enum KurobakoDistribution {
    Uniform,
    LogUniform,
}

/// The default distribution (`UNIFORM`) when a variable omits it.
fn uniform_distribution() -> KurobakoDistribution {
    KurobakoDistribution::Uniform
}

/// A variable's value range (mirror of `kurobako_core::domain::Range`).
///
/// Numeric ranges are half-open `[low, high)`. Continuous bounds are omitted
/// from the JSON when non-finite, so they default to `±∞` here.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "SCREAMING_SNAKE_CASE")]
#[allow(missing_docs, reason = "wire mirror; see SolverMessage")]
pub enum Range {
    Continuous {
        #[serde(default = "neg_infinity", skip_serializing_if = "not_finite")]
        low: f64,
        #[serde(default = "infinity", skip_serializing_if = "not_finite")]
        high: f64,
    },
    Discrete {
        low: i64,
        high: i64,
    },
    Categorical {
        choices: Vec<String>,
    },
}

/// `-∞`, the default lower bound of an unbounded continuous range.
fn neg_infinity() -> f64 {
    f64::NEG_INFINITY
}

/// `+∞`, the default upper bound of an unbounded continuous range.
fn infinity() -> f64 {
    f64::INFINITY
}

/// Whether a bound is non-finite (skipped on serialize, mirroring kurobako).
#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde's skip_serializing_if requires a &f64 predicate"
)]
fn not_finite(x: &f64) -> bool {
    !x.is_finite()
}

/// The evaluable steps of a problem (mirror of
/// `kurobako_core::problem::EvaluableSteps`, serialized untagged).
///
/// Either a bare maximum (`[1..=n]` collapses to the number `n`) or an explicit
/// ascending list.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
#[allow(missing_docs, reason = "wire mirror; see SolverMessage")]
pub enum Steps {
    Max(u64),
    List(Vec<u64>),
}

impl Default for Steps {
    fn default() -> Self {
        Self::Max(1)
    }
}

impl Steps {
    /// The last (largest) evaluable step.
    #[must_use]
    pub fn last(&self) -> u64 {
        match self {
            Self::Max(n) => *n,
            Self::List(steps) => steps.last().copied().unwrap_or(1),
        }
    }
}

/// A trial to evaluate (mirror of `kurobako_core::trial::NextTrial`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(missing_docs, reason = "wire mirror; see SolverMessage")]
pub struct NextTrial {
    pub id: u64,
    pub params: NullableF64Vec,
    #[serde(default)]
    pub next_step: Option<u64>,
}

/// An evaluated trial (mirror of `kurobako_core::trial::EvaluatedTrial`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(missing_docs, reason = "wire mirror; see SolverMessage")]
pub struct EvaluatedTrial {
    pub id: u64,
    #[serde(default)]
    pub values: NullableF64Vec,
    #[serde(default)]
    pub current_step: u64,
}

impl EvaluatedTrial {
    /// The single objective value, if the trial was evaluable.
    ///
    /// kurobako sends an **empty** `values` for an unevaluable trial and encodes
    /// a non-finite objective as JSON `null` (which decodes to `NaN` here); both
    /// become `None`, i.e. a failed observation invisible to the sampler.
    #[must_use]
    pub fn single_value(&self) -> Option<f64> {
        self.values.0.first().copied().filter(|v| v.is_finite())
    }
}

/// A `Vec<f64>` that round-trips non-finite entries as JSON `null`.
///
/// Mirrors kurobako's `nullable_f64_vec`: kurobako's `Params` serialize this
/// way, and its `Values` serialize non-finite objectives as `null` too, so the
/// solver both emits and accepts the nullable encoding through this one type.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NullableF64Vec(pub Vec<f64>);

impl Serialize for NullableF64Vec {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let nullable: Vec<Option<f64>> = self
            .0
            .iter()
            .map(|v| if v.is_finite() { Some(*v) } else { None })
            .collect();
        nullable.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for NullableF64Vec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let nullable: Vec<Option<f64>> = Vec::deserialize(deserializer)?;
        Ok(Self(
            nullable
                .into_iter()
                .map(|v| v.unwrap_or(f64::NAN))
                .collect(),
        ))
    }
}

// ------------------------------------------------------------------- adapter

/// The solver process: one sampler kind, and a session per live `solver_id`.
///
/// Feed it decoded [`SolverMessage`]s with [`handle`](Adapter::handle); it
/// returns the reply to send back (or `None` for a cast that expects none). The
/// startup [`SolverSpecCast`](SolverMessage::SolverSpecCast) is produced by
/// [`spec_message`](Adapter::spec_message).
#[derive(Debug)]
pub struct Adapter {
    /// Which sampler every session runs.
    kind: SamplerKind,
    /// Live sessions, keyed by kurobako `solver_id`.
    sessions: BTreeMap<u64, Session>,
}

impl Adapter {
    /// A fresh adapter that will run `kind` for every session it is asked to
    /// create.
    #[must_use]
    pub fn new(kind: SamplerKind) -> Self {
        Self {
            kind,
            sessions: BTreeMap::new(),
        }
    }

    /// The startup message announcing this solver to kurobako.
    #[must_use]
    pub fn spec_message(&self) -> SolverMessage {
        let mut attrs = BTreeMap::new();
        attrs.insert(
            "version".to_owned(),
            format!("atune_bench={}", env!("CARGO_PKG_VERSION")),
        );
        attrs.insert("sampler".to_owned(), self.kind.label().to_owned());
        SolverMessage::SolverSpecCast {
            spec: SolverSpec {
                name: format!("atune-{}", self.kind.label()),
                attrs,
                // The kinds every atune sampler handles through the transform
                // layer. `Concurrent`/`MultiObjective`/`Conditional` are
                // deliberately omitted (see the module docs).
                capabilities: vec![
                    Capability::UniformContinuous,
                    Capability::UniformDiscrete,
                    Capability::LogUniformContinuous,
                    Capability::LogUniformDiscrete,
                    Capability::Categorical,
                ],
            },
        }
    }

    /// Handles one inbound message, returning the reply to send (if any).
    ///
    /// Casts (`CreateSolverCast`, `DropSolverCast`) return `None`; calls
    /// (`AskCall`, `TellCall`) return their reply or an
    /// [`ErrorReply`](SolverMessage::ErrorReply). A message a solver should
    /// never receive is logged to stderr and ignored, which is the safe choice
    /// against a desynchronized stream.
    pub fn handle(&mut self, message: SolverMessage) -> Option<SolverMessage> {
        match message {
            SolverMessage::CreateSolverCast {
                solver_id,
                random_seed,
                problem,
            } => {
                match Session::new(self.kind, random_seed, &problem) {
                    Ok(session) => {
                        self.sessions.insert(solver_id, session);
                    }
                    Err(err) => {
                        // A cast has no reply channel; the failure surfaces as an
                        // `ErrorReply` at the first `AskCall` for this id, which
                        // finds no session. Log so the reason is not lost.
                        eprintln!("atune-solver: cannot create solver {solver_id}: {err}");
                    }
                }
                None
            }
            SolverMessage::DropSolverCast { solver_id } => {
                self.sessions.remove(&solver_id);
                None
            }
            SolverMessage::AskCall {
                solver_id,
                next_trial_id,
            } => Some(self.ask(solver_id, next_trial_id)),
            SolverMessage::TellCall { solver_id, trial } => Some(self.tell(solver_id, &trial)),
            other => {
                eprintln!("atune-solver: ignoring unexpected message: {other:?}");
                None
            }
        }
    }

    /// Serves an `AskCall`.
    fn ask(&mut self, solver_id: u64, next_trial_id: u64) -> SolverMessage {
        let Some(session) = self.sessions.get_mut(&solver_id) else {
            return error(
                ErrorKind::InvalidInput,
                format!("no solver with id {solver_id}"),
            );
        };
        match session.ask(next_trial_id) {
            Ok(trial) => SolverMessage::AskReply {
                trial,
                // Exactly one id consumed per ask.
                next_trial_id: next_trial_id + 1,
            },
            Err(err) => error(ErrorKind::Other, err),
        }
    }

    /// Serves a `TellCall`.
    fn tell(&mut self, solver_id: u64, trial: &EvaluatedTrial) -> SolverMessage {
        let Some(session) = self.sessions.get_mut(&solver_id) else {
            return error(
                ErrorKind::InvalidInput,
                format!("no solver with id {solver_id}"),
            );
        };
        session.tell(trial);
        SolverMessage::TellReply
    }
}

/// Builds an [`ErrorReply`](SolverMessage::ErrorReply).
fn error(kind: ErrorKind, message: impl Into<String>) -> SolverMessage {
    SolverMessage::ErrorReply {
        kind,
        message: Some(message.into()),
    }
}

/// How one domain variable's atune value is turned back into a kurobako `f64`.
#[derive(Debug, Clone, Copy)]
enum Encoding {
    /// A float parameter: its value.
    Float,
    /// An integer parameter: its value as `f64`.
    Int,
    /// A categorical (or boolean) parameter: its choice index as `f64`.
    Cat,
}

/// One live solver session: a sampler bound to a translated problem, plus the
/// growing history and the kurobako-id map.
struct Session {
    /// The sampler this session runs.
    sampler: Arc<dyn atune_core::sampler::Sampler>,
    /// The translated search space, in domain order.
    schema: SpaceSchema,
    /// How to encode each variable's value, parallel to the domain order.
    encodings: Vec<(String, Encoding)>,
    /// The study seed, taken from kurobako's `random_seed`.
    seed: u64,
    /// The accumulated history the sampler learns from.
    view: StudyView,
    /// The next dense internal trial number.
    next_number: u64,
    /// kurobako trial id -> internal trial number.
    id_to_number: BTreeMap<u64, u64>,
    /// The problem's last evaluable step (every ask requests evaluation to it).
    last_step: u64,
}

impl core::fmt::Debug for Session {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Session")
            .field("schema", &self.schema)
            .field("seed", &self.seed)
            .field("next_number", &self.next_number)
            .field("last_step", &self.last_step)
            .finish_non_exhaustive()
    }
}

impl Session {
    /// Creates a session by translating `problem`'s parameter domain.
    ///
    /// # Errors
    ///
    /// A human-readable message if any variable's range/distribution cannot be
    /// represented (an unbounded continuous range, or a name collision).
    fn new(kind: SamplerKind, seed: u64, problem: &ProblemSpec) -> Result<Self, String> {
        let (schema, encodings) = translate(&problem.params_domain)?;
        let view = StudyView::new(STUDY, vec![Direction::Minimize], Some(schema.clone()));
        Ok(Self {
            sampler: kind.build(),
            schema,
            encodings,
            seed,
            view,
            next_number: 0,
            id_to_number: BTreeMap::new(),
            last_step: problem.steps.last(),
        })
    }

    /// Samples the next trial, recording it as in-flight.
    fn ask(&mut self, kurobako_id: u64) -> Result<NextTrial, String> {
        let number = self.next_number;
        let assignment =
            suggest(&*self.sampler, &self.view, self.seed, number).map_err(|e| e.to_string())?;
        let params = self.encode(&assignment);

        // A `Running` trial with its params is visible to the sampler's
        // pending-trial repulsion (TPE's constant liar) on the next ask.
        record(
            &mut self.view,
            &self.schema,
            number,
            assignment,
            TrialState::Running,
            None,
        );
        self.id_to_number.insert(kurobako_id, number);
        self.next_number += 1;

        Ok(NextTrial {
            id: kurobako_id,
            params: NullableF64Vec(params),
            next_step: Some(self.last_step),
        })
    }

    /// Folds an evaluated trial into the history.
    ///
    /// An unknown id is ignored (kurobako never tells a trial it did not ask
    /// for); an empty/non-finite objective marks the trial `Failed`.
    fn tell(&mut self, trial: &EvaluatedTrial) {
        let Some(&number) = self.id_to_number.get(&trial.id) else {
            eprintln!("atune-solver: tell for unknown trial id {}", trial.id);
            return;
        };
        let Some(existing) = self.view.get(atune_core::id::TrialNumber::new(number)) else {
            return;
        };
        let params = existing.params.clone();
        let value = trial.single_value();
        let state = if value.is_some() {
            TrialState::Complete
        } else {
            TrialState::Failed
        };
        record(&mut self.view, &self.schema, number, params, state, value);
    }

    /// Encodes an assignment into a kurobako parameter vector, in domain order.
    #[allow(
        clippy::cast_precision_loss,
        reason = "integer/categorical parameters are far below 2^53; kurobako's own domain uses the same f64 encoding"
    )]
    fn encode(&self, assignment: &Assignment) -> Vec<f64> {
        self.encodings
            .iter()
            .map(|(name, encoding)| {
                let value = assignment.get(name);
                match encoding {
                    Encoding::Float => value.and_then(ParamValue::as_f64).unwrap_or(f64::NAN),
                    Encoding::Int => value
                        .and_then(ParamValue::as_i64)
                        .map_or(f64::NAN, |v| v as f64),
                    Encoding::Cat => value
                        .and_then(ParamValue::as_cat)
                        .map_or(f64::NAN, f64::from),
                }
            })
            .collect()
    }
}

/// Translates a kurobako parameter domain into an atune schema plus the
/// per-variable encoding used to turn sampled values back into kurobako's
/// positional `Vec<f64>`.
///
/// # Errors
///
/// A human-readable message if a range/distribution cannot be represented or a
/// name repeats.
fn translate(domain: &Domain) -> Result<(SpaceSchema, Vec<(String, Encoding)>), String> {
    let mut specs = Vec::with_capacity(domain.0.len());
    let mut encodings = Vec::with_capacity(domain.0.len());

    for variable in &domain.0 {
        if variable.constraint.is_some() {
            return Err(format!(
                "variable `{}` has a constraint, which this solver does not support (it does not advertise the CONDITIONAL capability)",
                variable.name
            ));
        }
        let (distribution, encoding) = translate_variable(variable)?;
        specs.push(
            ParamSpec::new(variable.name.clone(), distribution)
                .map_err(|e| format!("variable `{}`: {e}", variable.name))?,
        );
        encodings.push((variable.name.clone(), encoding));
    }

    let schema = SpaceSchema::new(specs).map_err(|e| e.to_string())?;
    Ok((schema, encodings))
}

/// Translates one variable's range and distribution.
fn translate_variable(variable: &Variable) -> Result<(Distribution, Encoding), String> {
    use KurobakoDistribution::{LogUniform, Uniform};
    let name = &variable.name;
    let dist = match (&variable.range, variable.distribution) {
        (Range::Continuous { low, high }, Uniform) => {
            Distribution::float(*low, *high).map(|d| (d, Encoding::Float))
        }
        (Range::Continuous { low, high }, LogUniform) => {
            Distribution::float_log(*low, *high).map(|d| (d, Encoding::Float))
        }
        // kurobako's discrete range is half-open `[low, high)`, so the inclusive
        // atune bound is `high - 1` (saturating so a pathological i64::MIN
        // cannot wrap).
        (Range::Discrete { low, high }, Uniform) => {
            Distribution::int(*low, high.saturating_sub(1)).map(|d| (d, Encoding::Int))
        }
        (Range::Discrete { low, high }, LogUniform) => {
            Distribution::int_log(*low, high.saturating_sub(1)).map(|d| (d, Encoding::Int))
        }
        (Range::Categorical { choices }, _) => {
            Distribution::cat_labels(choices.clone()).map(|d| (d, Encoding::Cat))
        }
    };
    dist.map_err(|e| format!("variable `{name}`: {e}"))
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod tests {
    use super::{
        Adapter, Domain, EvaluatedTrial, KurobakoDistribution, NextTrial, NullableF64Vec,
        ProblemSpec, Range, SolverMessage, Steps, Variable, translate,
    };
    use crate::sampler::SamplerKind;

    fn var(name: &str, range: Range, dist: KurobakoDistribution) -> Variable {
        Variable {
            name: name.to_owned(),
            range,
            distribution: dist,
            constraint: None,
        }
    }

    fn continuous(low: f64, high: f64) -> Range {
        Range::Continuous { low, high }
    }

    // ------------------------------------------------------ wire round-trips

    /// The spec message serializes with the tag and screaming-snake names
    /// kurobako expects.
    #[test]
    fn the_spec_message_matches_the_wire_shape() {
        let adapter = Adapter::new(SamplerKind::Tpe);
        let json = serde_json::to_string(&adapter.spec_message()).unwrap();
        assert!(json.contains(r#""type":"SOLVER_SPEC_CAST""#), "{json}");
        assert!(json.contains(r#""name":"atune-tpe""#), "{json}");
        assert!(json.contains("UNIFORM_CONTINUOUS"), "{json}");
        // The capabilities we deliberately do NOT advertise.
        assert!(!json.contains("CONCURRENT"), "{json}");
        assert!(!json.contains("MULTI_OBJECTIVE"), "{json}");
    }

    /// A real kurobako `AskCall`/`CreateSolverCast`/`TellCall` line decodes into
    /// the mirror enum.
    #[test]
    fn kurobako_lines_decode_into_the_mirror_enum() {
        let create = r#"{"type":"CREATE_SOLVER_CAST","solver_id":0,"random_seed":42,"problem":{"name":"p","attrs":{},"params_domain":[{"name":"x","range":{"type":"CONTINUOUS","low":0.0,"high":1.0},"distribution":"UNIFORM"}],"values_domain":[{"name":"objective value","range":{"type":"CONTINUOUS"},"distribution":"UNIFORM"}],"steps":1}}"#;
        let decoded: SolverMessage = serde_json::from_str(create).unwrap();
        assert!(matches!(
            decoded,
            SolverMessage::CreateSolverCast {
                solver_id: 0,
                random_seed: 42,
                ..
            }
        ));

        let ask = r#"{"type":"ASK_CALL","solver_id":0,"next_trial_id":7}"#;
        assert!(matches!(
            serde_json::from_str::<SolverMessage>(ask).unwrap(),
            SolverMessage::AskCall {
                solver_id: 0,
                next_trial_id: 7
            }
        ));

        // A `null` objective (kurobako encodes non-finite this way) decodes.
        let tell = r#"{"type":"TELL_CALL","solver_id":0,"trial":{"id":3,"values":[null],"current_step":1}}"#;
        let SolverMessage::TellCall { trial, .. } = serde_json::from_str(tell).unwrap() else {
            panic!("expected TELL_CALL");
        };
        assert_eq!(trial.single_value(), None, "null objective is unevaluable");
    }

    /// An unbounded-continuous range (bounds omitted) decodes to ±∞ and is then
    /// rejected by translation rather than silently mis-sampled.
    #[test]
    fn an_unbounded_continuous_range_is_rejected() {
        let json = r#"[{"name":"x","range":{"type":"CONTINUOUS"},"distribution":"UNIFORM"}]"#;
        let domain: Domain = serde_json::from_str(json).unwrap();
        assert!(translate(&domain).is_err(), "±∞ bounds cannot be sampled");
    }

    // ----------------------------------------------------- domain translation

    #[test]
    fn every_range_and_distribution_translates() {
        let domain = Domain(vec![
            var("cont", continuous(-2.0, 6.0), KurobakoDistribution::Uniform),
            var(
                "logc",
                continuous(1e-5, 1e-1),
                KurobakoDistribution::LogUniform,
            ),
            var(
                "disc",
                Range::Discrete { low: 0, high: 8 },
                KurobakoDistribution::Uniform,
            ),
            var(
                "logd",
                Range::Discrete { low: 1, high: 257 },
                KurobakoDistribution::LogUniform,
            ),
            var(
                "cat",
                Range::Categorical {
                    choices: vec!["a".into(), "b".into(), "c".into()],
                },
                KurobakoDistribution::Uniform,
            ),
        ]);
        let (schema, encodings) = translate(&domain).unwrap();
        assert_eq!(schema.len(), 5);
        assert_eq!(encodings.len(), 5);
        // The half-open discrete range [0, 8) maps to the inclusive int(0, 7).
        assert_eq!(
            schema.distribution("disc"),
            Some(&atune_core::space::Distribution::int(0, 7).unwrap())
        );
        // Order is preserved for the positional encoding.
        assert_eq!(
            encodings
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>(),
            ["cont", "logc", "disc", "logd", "cat"]
        );
    }

    // --------------------------------------------------- end-to-end protocol

    /// A whole create -> ask -> tell -> ask cycle through the adapter, checking
    /// that ids advance, params land in range, and the objective is folded in.
    #[test]
    fn a_full_ask_tell_cycle_produces_in_range_params_and_advances_ids() {
        let mut adapter = Adapter::new(SamplerKind::Tpe);

        let problem = ProblemSpec {
            params_domain: Domain(vec![
                var("x", continuous(-5.0, 5.0), KurobakoDistribution::Uniform),
                var("y", continuous(-5.0, 5.0), KurobakoDistribution::Uniform),
            ]),
            steps: Steps::Max(1),
        };
        assert!(
            adapter
                .handle(SolverMessage::CreateSolverCast {
                    solver_id: 0,
                    random_seed: 1,
                    problem,
                })
                .is_none(),
            "a cast expects no reply"
        );

        // Drive 20 ask/tell rounds against the sphere.
        for round in 0..20u64 {
            let reply = adapter
                .handle(SolverMessage::AskCall {
                    solver_id: 0,
                    next_trial_id: round,
                })
                .expect("ask has a reply");
            let SolverMessage::AskReply {
                trial,
                next_trial_id,
            } = reply
            else {
                panic!("expected ASK_REPLY, got {reply:?}");
            };
            assert_eq!(next_trial_id, round + 1, "exactly one id per ask");
            assert_eq!(trial.id, round, "the trial takes the offered id");
            assert_eq!(trial.params.0.len(), 2);
            for p in &trial.params.0 {
                assert!((-5.0..=5.0).contains(p), "param {p} out of range");
            }
            assert_eq!(trial.next_step, Some(1));

            let objective = trial.params.0.iter().map(|v| v * v).sum::<f64>();
            let tell = adapter
                .handle(SolverMessage::TellCall {
                    solver_id: 0,
                    trial: EvaluatedTrial {
                        id: trial.id,
                        values: NullableF64Vec(vec![objective]),
                        current_step: 1,
                    },
                })
                .expect("tell has a reply");
            assert!(matches!(tell, SolverMessage::TellReply));
        }

        // Dropping the session then asking it is an error, not a panic.
        assert!(
            adapter
                .handle(SolverMessage::DropSolverCast { solver_id: 0 })
                .is_none()
        );
        let missing = adapter
            .handle(SolverMessage::AskCall {
                solver_id: 0,
                next_trial_id: 99,
            })
            .unwrap();
        assert!(matches!(missing, SolverMessage::ErrorReply { .. }));
    }

    /// An `ask` for an unknown solver id is a clean `ErrorReply`.
    #[test]
    fn an_unknown_solver_id_is_an_error_reply() {
        let mut adapter = Adapter::new(SamplerKind::Random);
        let reply = adapter
            .handle(SolverMessage::AskCall {
                solver_id: 5,
                next_trial_id: 0,
            })
            .unwrap();
        assert!(matches!(reply, SolverMessage::ErrorReply { .. }));
    }

    /// `next_step` follows the problem's last step.
    #[test]
    fn next_step_is_the_last_evaluable_step() {
        let mut adapter = Adapter::new(SamplerKind::Random);
        adapter.handle(SolverMessage::CreateSolverCast {
            solver_id: 0,
            random_seed: 0,
            problem: ProblemSpec {
                params_domain: Domain(vec![var(
                    "x",
                    continuous(0.0, 1.0),
                    KurobakoDistribution::Uniform,
                )]),
                steps: Steps::List(vec![10, 20, 100]),
            },
        });
        let SolverMessage::AskReply { trial, .. } = adapter
            .handle(SolverMessage::AskCall {
                solver_id: 0,
                next_trial_id: 0,
            })
            .unwrap()
        else {
            panic!("expected reply");
        };
        assert_eq!(trial.next_step, Some(100));
    }

    #[test]
    fn a_next_trial_serializes_ids_as_bare_numbers_and_params_nullable() {
        let trial = NextTrial {
            id: 4,
            params: NullableF64Vec(vec![1.5, f64::NAN]),
            next_step: Some(1),
        };
        let json = serde_json::to_string(&trial).unwrap();
        assert!(json.contains(r#""id":4"#), "{json}");
        // Non-finite params become null, exactly as kurobako expects.
        assert!(json.contains("null"), "{json}");
    }
}
