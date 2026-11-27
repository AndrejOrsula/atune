//! The page's query: reading the run and view a link asks for, and writing
//! the share link that reopens the current page.

use crate::app::{Pace, Session, View};
use crate::belief::ModelMap;
use crate::chart::ChartKind;
use crate::controller::{MIN_BUDGET, RunConfig, SamplerChoice, SchedulerChoice};
use crate::landscape::Landscape;
use crate::problem::Problem;

/// What the page's query asked for, with a sentence for each value it could
/// not use.
pub(crate) struct Requested {
    pub(crate) config: RunConfig,
    pub(crate) pace: Option<Pace>,
    pub(crate) view: View,
    /// Why the link's formula was not used, for the formula panel.
    pub(crate) formula_problem: Option<String>,
    /// Why another value was not used as given, for the run panel.
    pub(crate) problems: Vec<String>,
}

/// Reads the run and view from the query keys the share link writes:
/// `function`, `f`, `sampler`, `scheduler`, `seed`, `trials`, `pace`, `map`,
/// `chart` and `contours`. Without a `function` key the page runs `CartPole`;
/// every other key keeps its default from before. None of them is a gallery key (`view`, `study`,
/// `trial`, `param`), which `index.html` forwards to the gallery.
///
/// `query` returns a key's first decoded value; the page reads it through
/// `URLSearchParams`.
pub(crate) fn requested(query: impl Fn(&str) -> Option<String>) -> Requested {
    let query = &query;
    let mut problems = Vec::new();
    let mut formula_problem = None;
    let problem = requested_problem(query, &mut problems, &mut formula_problem);
    let sampler = known(
        "sampler",
        query("sampler"),
        SamplerChoice::from_slug,
        &mut problems,
    )
    .unwrap_or(SamplerChoice::Tpe);
    let scheduler = known(
        "scheduler",
        query("scheduler"),
        SchedulerChoice::from_slug,
        &mut problems,
    )
    .unwrap_or(SchedulerChoice::None);
    let config = requested_config(query, problem, sampler, scheduler, &mut problems);
    let (view, pace) = requested_view(query, &mut problems);
    Requested {
        config,
        pace,
        view,
        formula_problem,
        problems,
    }
}

fn requested_problem(
    query: &impl Fn(&str) -> Option<String>,
    problems: &mut Vec<String>,
    formula_problem: &mut Option<String>,
) -> Problem {
    match query("function").as_deref() {
        Some(Problem::CUSTOM_SLUG) => {
            let landscape = match query("f").as_deref().map(Landscape::parse) {
                None => Landscape::new(),
                Some(Ok(landscape)) => landscape,
                Some(Err(message)) => {
                    *formula_problem = Some(format!("The link's formula was not used: {message}"));
                    Landscape::new()
                }
            };
            Problem::new_with_custom(landscape)
        }
        slug => known(
            "function",
            slug.map(str::to_owned),
            Problem::from_slug,
            problems,
        )
        .unwrap_or(Problem::Cartpole),
    }
}

fn requested_config(
    query: &impl Fn(&str) -> Option<String>,
    problem: Problem,
    sampler: SamplerChoice,
    scheduler: SchedulerChoice,
    problems: &mut Vec<String>,
) -> RunConfig {
    let mut config = RunConfig::new_with_demo(problem, sampler, scheduler);
    if let Some(text) = query("seed") {
        match parse_seed(&text) {
            Some(seed) => config = config.with_seed(seed),
            None => problems.push(format!(
                "The link's seed {text:?} was not used: {}",
                seed_rule()
            )),
        }
    }
    if let Some(text) = query("trials") {
        config = apply_budget(config, &text, problems);
    }
    config
}

fn apply_budget(mut config: RunConfig, text: &str, problems: &mut Vec<String>) -> RunConfig {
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
    config
}

fn requested_view(
    query: &impl Fn(&str) -> Option<String>,
    problems: &mut Vec<String>,
) -> (View, Option<Pace>) {
    let defaults = View::default();
    let view = View {
        map: known("model map", query("map"), ModelMap::from_slug, problems)
            .unwrap_or(defaults.map),
        chart: known("chart", query("chart"), ChartKind::from_slug, problems)
            .unwrap_or(defaults.chart),
        contours: query("contours").map_or(defaults.contours, |text| {
            !matches!(text.as_str(), "0" | "off" | "false" | "no")
        }),
    };
    let pace = known("speed", query("pace"), Pace::from_slug, problems);
    (view, pace)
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

pub(crate) fn parse_seed(text: &str) -> Option<u64> {
    text.trim().parse().ok()
}

pub(crate) fn seed_rule() -> String {
    format!("a seed is a whole number from 0 to {}.", u64::MAX)
}

pub(crate) fn budget_rule() -> String {
    format!("a run takes a whole number of trials, at least {MIN_BUDGET}.")
}

/// The page's query for the current run and view: every key [`requested`]
/// reads, so the link reopens exactly this page. `encode` escapes the custom
/// formula as a URI component; the page uses `encodeURIComponent`.
pub(crate) fn share_query(session: &Session, encode: impl Fn(&str) -> String) -> String {
    let config = session.controller.config();
    let formula = if config.problem.landscape().is_some() {
        format!("&f={}", encode(session.custom().source()))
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

#[cfg(test)]
mod tests {
    use super::{Requested, budget_rule, parse_seed, requested, seed_rule, share_query};
    use crate::app::{Pace, Session, View};
    use crate::belief::ModelMap;
    use crate::chart::ChartKind;
    use crate::controller::{Controller, MIN_BUDGET, RunConfig, SamplerChoice, SchedulerChoice};
    use crate::landscape::Landscape;
    use crate::problem::Problem;

    /// Reads `pairs` as a decoded query that returns each key's first value,
    /// as `URLSearchParams.get` does.
    fn read(pairs: &[(&str, &str)]) -> Requested {
        requested(|key| {
            pairs
                .iter()
                .find(|(name, _)| *name == key)
                .map(|(_, value)| (*value).to_owned())
        })
    }

    /// Splits a share query (`?a=1&b=2`) into its pairs, undoing `escape`.
    fn pairs(query: &str) -> Vec<(String, String)> {
        query
            .trim_start_matches('?')
            .split('&')
            .map(|pair| {
                let (name, value) = pair.split_once('=').expect("every key has a value");
                (
                    name.to_owned(),
                    value.replace("%2B", "+").replace("%20", " "),
                )
            })
            .collect()
    }

    fn escape(source: &str) -> String {
        source.replace('+', "%2B").replace(' ', "%20")
    }

    fn demo(problem: Problem) -> RunConfig {
        RunConfig::new_with_demo(problem, SamplerChoice::Tpe, SchedulerChoice::None)
    }

    #[test]
    fn an_empty_query_runs_the_default_cartpole_page() {
        let request = read(&[]);
        assert_eq!(request.config, demo(Problem::Cartpole));
        assert_eq!(request.view, View::default());
        assert_eq!(request.pace, None);
        assert_eq!(request.formula_problem, None);
        assert_eq!(request.problems, Vec::<String>::new());
    }

    #[test]
    fn a_share_link_reopens_the_same_run_and_view() {
        let config = RunConfig::new_with_demo(
            Problem::Himmelblau,
            SamplerChoice::Random,
            SchedulerChoice::Median,
        )
        .with_seed(7)
        .with_budget(MIN_BUDGET + 3);
        let mut session = Session::new(
            Controller::try_new(config.clone()).unwrap(),
            Pace::Slow,
            false,
        );
        session.view = View {
            map: ModelMap::Improvement,
            chart: ChartKind::Gap,
            contours: false,
        };
        let link = pairs(&share_query(&session, escape));
        let names: Vec<_> = link.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names,
            [
                "function",
                "sampler",
                "scheduler",
                "seed",
                "trials",
                "pace",
                "map",
                "chart",
                "contours"
            ]
        );
        let pairs: Vec<_> = link
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        let request = read(&pairs);
        assert_eq!(request.config, config);
        assert_eq!(request.view, session.view);
        assert_eq!(request.pace, Some(Pace::Slow));
        assert_eq!(request.problems, Vec::<String>::new());
    }

    #[test]
    fn a_share_link_carries_the_custom_formula_through_its_encoder() {
        let source = "x * x + y * y";
        let landscape = Landscape::parse(source).unwrap();
        let config = demo(Problem::new_with_custom(landscape));
        let session = Session::new(Controller::try_new(config).unwrap(), Pace::Max, false);
        let link = share_query(&session, escape);
        assert!(
            link.starts_with("?function=custom&f=x%20*%20x%20%2B%20y%20*%20y&sampler="),
            "{link}"
        );
        let link = pairs(&link);
        let pairs: Vec<_> = link
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        let request = read(&pairs);
        let problem = &request.config.problem;
        assert_eq!(
            problem.landscape().map(|landscape| landscape.source()),
            Some(source)
        );
        assert_eq!(request.formula_problem, None);
    }

    #[test]
    fn a_custom_function_without_a_usable_formula_uses_the_default_formula() {
        let default = Landscape::new();
        let request = read(&[("function", "custom")]);
        let source = request
            .config
            .problem
            .landscape()
            .map(|landscape| landscape.source().to_owned());
        assert_eq!(source.as_deref(), Some(default.source()));
        assert_eq!(request.formula_problem, None);

        let request = read(&[("function", "custom"), ("f", "x +")]);
        let source = request
            .config
            .problem
            .landscape()
            .map(|landscape| landscape.source().to_owned());
        assert_eq!(source.as_deref(), Some(default.source()));
        let message = request
            .formula_problem
            .expect("the broken formula is reported");
        assert!(
            message.starts_with("The link's formula was not used: "),
            "{message}"
        );
        assert_eq!(request.problems, Vec::<String>::new());
    }

    #[test]
    fn an_unknown_value_keeps_its_default_and_names_the_value() {
        let request = read(&[
            ("function", "sphere"),
            ("sampler", "anneal"),
            ("scheduler", "eager"),
            ("map", "relief"),
            ("chart", "pie"),
            ("pace", "warp"),
        ]);
        assert_eq!(request.config, demo(Problem::Cartpole));
        assert_eq!(request.view, View::default());
        assert_eq!(request.pace, None);
        assert_eq!(
            request.problems,
            [
                "The link's function \"sphere\" was not used: the page offers no such function.",
                "The link's sampler \"anneal\" was not used: the page offers no such sampler.",
                "The link's scheduler \"eager\" was not used: the page offers no such scheduler.",
                "The link's model map \"relief\" was not used: the page offers no such model map.",
                "The link's chart \"pie\" was not used: the page offers no such chart.",
                "The link's speed \"warp\" was not used: the page offers no such speed.",
            ]
        );
    }

    #[test]
    fn the_seed_is_a_trimmed_whole_number() {
        assert_eq!(read(&[("seed", " 42 ")]).config.seed, 42);
        assert_eq!(parse_seed(&u64::MAX.to_string()), Some(u64::MAX));
        for text in ["-1", "4.5", "seven", ""] {
            let request = read(&[("seed", text)]);
            assert_eq!(request.config.seed, demo(Problem::Cartpole).seed);
            assert_eq!(
                request.problems,
                [format!(
                    "The link's seed {text:?} was not used: {}",
                    seed_rule()
                )]
            );
        }
        assert_eq!(
            seed_rule(),
            "a seed is a whole number from 0 to 18446744073709551615."
        );
    }

    #[test]
    fn a_trial_count_below_the_minimum_is_raised_and_reported() {
        let request = read(&[("trials", &MIN_BUDGET.to_string())]);
        assert_eq!(request.config.budget, MIN_BUDGET);
        assert_eq!(request.problems, Vec::<String>::new());

        let request = read(&[("trials", " 1 ")]);
        assert_eq!(request.config.budget, MIN_BUDGET);
        assert_eq!(
            request.problems,
            [format!(
                "The link asked for 1 trials; a run takes at least {MIN_BUDGET}, so this one takes {MIN_BUDGET}."
            )]
        );

        let request = read(&[("trials", "many")]);
        assert_eq!(request.config.budget, demo(Problem::Cartpole).budget);
        assert_eq!(
            request.problems,
            [format!(
                "The link's trial count \"many\" was not used: {}",
                budget_rule()
            )]
        );
        assert_eq!(
            budget_rule(),
            format!("a run takes a whole number of trials, at least {MIN_BUDGET}.")
        );
    }

    #[test]
    fn contours_are_on_unless_the_link_turns_them_off() {
        for text in ["0", "off", "false", "no"] {
            assert!(!read(&[("contours", text)]).view.contours, "{text}");
        }
        for text in ["1", "on", "yes", ""] {
            assert!(read(&[("contours", text)]).view.contours, "{text}");
        }
        assert_eq!(read(&[]).view.contours, View::default().contours);
    }
}
