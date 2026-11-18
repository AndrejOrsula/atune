//! The page's query: reading the run and view a link asks for, and writing
//! the share link that reopens the current page.

use crate::app::{Pace, Session, View};
use crate::belief::ModelMap;
use crate::chart::ChartKind;
use crate::controller::{MIN_BUDGET, RunConfig, SamplerChoice, SchedulerChoice};
use crate::landscape::Landscape;
use crate::problem::Problem;
use web_sys::UrlSearchParams;

/// What the page's query asked for, with a sentence for each value it could
/// not use.
pub(super) struct Requested {
    pub(super) config: RunConfig,
    pub(super) pace: Option<Pace>,
    pub(super) view: View,
    /// Why the link's formula was not used, for the formula panel.
    pub(super) formula_problem: Option<String>,
    /// Why another value was not used as given, for the run panel.
    pub(super) problems: Vec<String>,
}

/// Reads the run and view from the query keys the share link writes:
/// `function`, `f`, `sampler`, `scheduler`, `seed`, `trials`, `pace`, `map`,
/// `chart` and `contours`. Without a `function` key the page runs `CartPole`
/// every other key keeps its default from before. None of them is a gallery key (`view`, `study`,
/// `trial`, `param`), which `index.html` forwards to the gallery.
pub(super) fn requested(search: &str) -> Requested {
    // `URLSearchParams` reads `+` as a space, as the form encoding that
    // shared links may use does; the page's own links escape it.
    let query = UrlSearchParams::new_with_str(search).ok();
    let first = |key: &str| query.as_ref().and_then(|query| query.get(key));
    let mut problems = Vec::new();
    let mut formula_problem = None;
    let problem = match first("function").as_deref() {
        Some(Problem::CUSTOM_SLUG) => {
            let landscape = match first("f").as_deref().map(Landscape::parse) {
                None => Landscape::new(),
                Some(Ok(landscape)) => landscape,
                Some(Err(message)) => {
                    formula_problem = Some(format!("The link's formula was not used: {message}"));
                    Landscape::new()
                }
            };
            Problem::new_with_custom(landscape)
        }
        slug => known(
            "function",
            slug.map(str::to_owned),
            Problem::from_slug,
            &mut problems,
        )
        .unwrap_or(Problem::Cartpole),
    };
    let sampler = known(
        "sampler",
        first("sampler"),
        SamplerChoice::from_slug,
        &mut problems,
    )
    .unwrap_or(SamplerChoice::Tpe);
    let scheduler = known(
        "scheduler",
        first("scheduler"),
        SchedulerChoice::from_slug,
        &mut problems,
    )
    .unwrap_or(SchedulerChoice::None);
    let mut config = RunConfig::new_with_demo(problem, sampler, scheduler);
    if let Some(text) = first("seed") {
        match parse_seed(&text) {
            Some(seed) => config = config.with_seed(seed),
            None => problems.push(format!(
                "The link's seed {text:?} was not used: {}",
                seed_rule()
            )),
        }
    }
    if let Some(text) = first("trials") {
        match text.trim().parse::<u64>() {
            Ok(trials) => {
                config = config.with_budget(trials);
                if config.budget != trials {
                    problems.push(format!(
                        "The link asked for {trials} trials; a run takes at least {MIN_BUDGET}, so this one takes {}.",
                        config.budget
                    ));
                }
            }
            Err(_) => problems.push(format!(
                "The link's trial count {text:?} was not used: {}",
                budget_rule()
            )),
        }
    }
    let defaults = View::default();
    let view = View {
        map: known(
            "model map",
            first("map"),
            ModelMap::from_slug,
            &mut problems,
        )
        .unwrap_or(defaults.map),
        chart: known("chart", first("chart"), ChartKind::from_slug, &mut problems)
            .unwrap_or(defaults.chart),
        contours: first("contours").map_or(defaults.contours, |text| {
            !matches!(text.as_str(), "0" | "off" | "false" | "no")
        }),
    };
    let pace = known("speed", first("pace"), Pace::from_slug, &mut problems);
    Requested {
        config,
        pace,
        view,
        formula_problem,
        problems,
    }
}

/// Parses a query value with `parse`, adding a sentence to `problems` when a
/// value is present but not one the page offers.
fn known<T>(
    what: &str,
    text: Option<String>,
    parse: impl Fn(&str) -> Option<T>,
    problems: &mut Vec<String>,
) -> Option<T> {
    let text = text?;
    let parsed = parse(&text);
    if parsed.is_none() {
        problems.push(format!(
            "The link's {what} {text:?} was not used: the page offers no such {what}."
        ));
    }
    parsed
}

pub(super) fn parse_seed(text: &str) -> Option<u64> {
    text.trim().parse().ok()
}

pub(super) fn seed_rule() -> String {
    format!("a seed is a whole number from 0 to {}.", u64::MAX)
}

pub(super) fn budget_rule() -> String {
    format!("a run takes a whole number of trials, at least {MIN_BUDGET}.")
}

/// The page's query for the current run and view: every key [`requested`]
/// reads, so the link reopens exactly this page.
pub(super) fn share_query(session: &Session) -> String {
    let config = session.controller.config();
    let formula = if config.problem.landscape().is_some() {
        format!(
            "&f={}",
            String::from(js_sys::encode_uri_component(session.custom().source()))
        )
    } else {
        String::new()
    };
    format!(
        "?function={}{formula}&sampler={}&scheduler={}&seed={}&trials={}&pace={}&map={}&chart={}&contours={}",
        config.problem.slug(),
        config.sampler.slug(),
        config.scheduler.slug(),
        config.seed,
        config.budget,
        session.pace.slug(),
        session.view.map.slug(),
        session.view.chart.slug(),
        u8::from(session.view.contours),
    )
}
