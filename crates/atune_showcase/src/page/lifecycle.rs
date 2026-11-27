//! Page startup, frame timing, keyboard release, and embed messages.

use std::iter;
use std::time::Duration;

use egui::Theme;

use super::query::Requested;
use crate::app::{Pace, Session};
use crate::controller::Controller;

/// Looks up a required element and reports an absent element or an incompatible type.
fn required_element<T, U>(
    id: &str,
    find: impl FnOnce(&str) -> Option<T>,
    cast: impl FnOnce(T) -> Option<U>,
) -> Result<U, String> {
    let element = find(id).ok_or_else(|| format!("missing #{id}"))?;
    cast(element).ok_or_else(|| format!("#{id} has the wrong element type"))
}

/// Checks the required elements in declaration order, stopping at the first error.
pub(crate) fn required_elements<S, T, U, const N: usize>(
    specs: [(&str, S); N],
    mut find: impl FnMut(&str) -> Option<T>,
    mut cast: impl FnMut(S, T) -> Option<U>,
) -> Result<[U; N], String> {
    let elements: Vec<U> = specs
        .into_iter()
        .map(|(id, spec)| required_element(id, &mut find, |element| cast(spec, element)))
        .collect::<Result<_, _>>()?;
    // Unreachable: on success the iterator yields exactly `N` elements. The
    // `Vec` is one allocation at startup.
    elements
        .try_into()
        .map_err(|_| "could not bind the page's elements".to_owned())
}

/// Creates the linked session and preserves its independent formula and run notices.
pub(crate) fn initial_session(
    request: Requested,
    reduced_motion: bool,
) -> Result<(Session, Option<String>), String> {
    // The fastest pace by default, including with reduced motion.
    let pace = request.pace.unwrap_or(Pace::Max);
    let controller = Controller::try_new(request.config).map_err(|error| error.to_string())?;
    let mut session = Session::new(controller, pace, reduced_motion);
    session.view = request.view;
    if let Some(message) = request.formula_problem {
        session.refuse(message);
    }
    let notice = (!request.problems.is_empty()).then(|| request.problems.join(" "));
    Ok((session, notice))
}

/// Schedules readiness, installs controls, then enables them if both succeeded.
pub(crate) fn activate<E>(
    schedule_ready: impl FnOnce() -> Result<(), E>,
    wire_controls: impl FnOnce() -> Result<(), E>,
    enable: impl FnOnce(),
) -> Result<(), E> {
    schedule_ready()?;
    wire_controls()?;
    enable();
    Ok(())
}

/// Maps a scheme returned by the demo kit onto an egui theme.
pub(crate) fn theme(scheme: &str) -> Option<Theme> {
    matches!(scheme, "dark" | "light").then(|| Theme::from_dark_mode(scheme == "dark"))
}

/// Keeps canvas Tab out of eframe's listener so the browser can move focus.
pub(crate) fn release_tab(key: Option<&str>, on_canvas: bool) -> bool {
    key == Some("Tab") && on_canvas
}

/// Translates the browser wall clock from milliseconds to seconds.
pub(crate) fn wall_seconds(milliseconds: f64) -> f64 {
    milliseconds / 1000.0
}

/// Requests a timed repaint for pacing, then an immediate repaint for pending work.
pub(crate) fn repaint(
    wait: Option<f64>,
    busy: bool,
    delayed: impl FnOnce(Duration),
    immediate: impl FnOnce(),
) {
    if let Some(wait) = wait {
        delayed(Duration::from_secs_f64(wait));
    }
    if busy {
        immediate();
    }
}

/// Returns the receiving window only when the page is embedded.
pub(crate) fn embedding_parent<T: PartialEq>(window: &T, parent: Option<T>) -> Option<T> {
    parent.filter(|parent| parent != window)
}

/// The portfolio embed protocol version.
pub(crate) const PROTOCOL: u32 = 1;
/// The demo id used by the portfolio embed.
pub(crate) const DEMO_ID: &str = "atune";
/// The build label sent to the portfolio embed.
pub(crate) const BUILD: &str = concat!("atune ", env!("CARGO_PKG_VERSION"));
/// The startup failure sentence shown on the page.
pub(crate) const STARTUP_NOTICE: &str = "The atune demo is unavailable right now. Reload the page, or open it in a current browser with WebGL2 and WebAssembly enabled.";

const CONTROLS: [&str; 18] = [
    "atune-toggle",
    "atune-step",
    "atune-reset",
    "atune-function",
    "atune-sampler",
    "atune-scheduler",
    "atune-budget",
    "atune-seed",
    "atune-random-seed",
    "atune-pace",
    "atune-map",
    "atune-chart",
    "atune-contours",
    "atune-formula",
    "atune-apply",
    "atune-brush",
    "atune-brush-size",
    "atune-copy",
];

/// Marks the root failed, then disables all startup controls in page order.
pub(crate) fn failure_attributes()
-> impl Iterator<Item = (&'static str, &'static str, &'static str)> {
    iter::once(("atune-showcase", "data-atune-startup-failed", "true"))
        .chain(CONTROLS.into_iter().map(|id| (id, "disabled", "")))
}

/// Returns the payload fields for the portfolio ready event.
pub(crate) const fn ready_fields() -> [(&'static str, &'static str); 2] {
    [("type", "wasm-demo-ready"), ("build", BUILD)]
}

/// Returns the payload fields for a startup failure, keeping its diagnostic.
pub(crate) const fn startup_error_fields(message: &str) -> [(&str, &str); 4] {
    [
        ("type", "wasm-demo-error"),
        ("build", BUILD),
        ("phase", "startup"),
        ("message", message),
    ]
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::time::Duration;

    use egui::Theme;

    use super::{
        BUILD, DEMO_ID, PROTOCOL, STARTUP_NOTICE, activate, embedding_parent, failure_attributes,
        initial_session, ready_fields, release_tab, repaint, required_elements,
        startup_error_fields, theme, wall_seconds,
    };
    use crate::app::Pace;
    use crate::belief::ModelMap;
    use crate::page::query;

    /// The bulk lookup reports the first bad element and preserves its diagnostic.
    #[test]
    fn required_elements_keep_lookup_order_and_errors() {
        let ids = [("root", "div"), ("run", "button"), ("later", "span")];
        let find = |id: &str| match id {
            "root" => Some("div"),
            "run" => Some("input"),
            _ => panic!("must stop after the first error"),
        };
        let cast = |wanted, found| (wanted == found).then_some(found);
        assert_eq!(
            required_elements(ids, find, cast).unwrap_err(),
            "#run has the wrong element type"
        );
        assert_eq!(
            required_elements(ids, |_| None, cast).unwrap_err(),
            "missing #root"
        );
        let valid = [("root", "div"), ("later", "span")];
        assert_eq!(
            required_elements(
                valid,
                |id| Some(if id == "root" { "div" } else { "span" }),
                cast
            )
            .unwrap(),
            ["div", "span"]
        );
    }

    /// Linked configuration and notices survive startup, with max pace as the default.
    #[test]
    fn starts_with_linked_configuration_and_separate_notices() {
        let request = query::requested(|key| match key {
            "function" => Some("custom".to_owned()),
            "f" => Some("(".to_owned()),
            "seed" | "trials" => Some("bad".to_owned()),
            "pace" => Some("slow".to_owned()),
            "map" => Some("off".to_owned()),
            "chart" => Some("params".to_owned()),
            "contours" => Some("0".to_owned()),
            _ => None,
        });
        let expected_formula = request.formula_problem.clone().unwrap();
        let expected_notice = request.problems.join(" ");
        assert_eq!(request.problems.len(), 2);
        let (session, notice) = initial_session(request, true).unwrap();
        assert_eq!(session.pace, Pace::Slow);
        assert_eq!(session.view.map, ModelMap::Off);
        assert_eq!(session.view.chart.slug(), "params");
        assert!(!session.view.contours);
        assert!(session.reduced_motion);
        assert_eq!(session.controller.config().problem.slug(), "custom");
        assert_eq!(session.notice(), Some(expected_formula.as_str()));
        assert_eq!(notice, Some(expected_notice));
        let (session, notice) = initial_session(query::requested(|_| None), false).unwrap();
        assert_eq!(session.pace, Pace::Max);
        assert!(!session.reduced_motion);
        assert!(session.notice().is_none());
        assert!(notice.is_none());
    }

    /// Handler installation follows readiness scheduling; failure leaves controls inert.
    #[test]
    fn activation_short_circuits_and_enables_last() {
        for (ready, controls, expected) in [
            (Err("schedule"), Ok(()), vec!["ready"]),
            (Ok(()), Err("listen"), vec!["ready", "handlers"]),
            (Ok(()), Ok(()), vec!["ready", "handlers", "enable"]),
        ] {
            let calls = RefCell::new(Vec::new());
            let result = activate(
                || {
                    calls.borrow_mut().push("ready");
                    ready
                },
                || {
                    calls.borrow_mut().push("handlers");
                    controls
                },
                || calls.borrow_mut().push("enable"),
            );
            assert_eq!(result, ready.and(controls));
            assert_eq!(calls.into_inner(), expected);
        }
    }

    /// The kit controls the theme only when it returns a supported scheme.
    #[test]
    fn kit_schemes_map_to_egui() {
        assert_eq!(theme("dark"), Some(Theme::Dark));
        assert_eq!(theme("light"), Some(Theme::Light));
        assert_eq!(theme("system"), None);
        assert_eq!(theme(""), None);
    }

    /// Only canvas Tab and the frame's own focus recipients are released.
    #[test]
    fn keyboard_release_is_scoped_to_the_canvas() {
        for (key, canvas, expected) in [
            (Some("Tab"), true, true),
            (Some("Tab"), false, false),
            (Some("Enter"), true, false),
            (None, true, false),
        ] {
            assert_eq!(release_tab(key, canvas), expected);
        }
    }

    /// Frame scheduling keeps subsecond slices and queues the delayed repaint first.
    #[test]
    fn frame_clock_and_repaint_preserve_timing_and_order() {
        assert!((wall_seconds(1234.5) - 1.2345).abs() < 1e-12);
        for (wait, busy, expected) in [
            (Some(0.125), true, vec![(125, "delayed"), (0, "now")]),
            (Some(0.125), false, vec![(125, "delayed")]),
            (None, true, vec![(0, "now")]),
            (None, false, vec![]),
        ] {
            let calls = RefCell::new(Vec::new());
            repaint(
                wait,
                busy,
                |delay: Duration| calls.borrow_mut().push((delay.as_millis(), "delayed")),
                || calls.borrow_mut().push((0, "now")),
            );
            assert_eq!(calls.into_inner(), expected);
        }
    }

    /// Parent frames get exact ready/error fields and failed startup disables every control.
    #[test]
    fn embed_protocol_and_startup_failure_match_the_page_contract() {
        assert_eq!(embedding_parent(&"self", Some("self")), None);
        assert_eq!(embedding_parent(&"self", Some("parent")), Some("parent"));
        assert_eq!(embedding_parent(&"self", None), None);
        assert_eq!(PROTOCOL, 1);
        assert_eq!(DEMO_ID, "atune");
        assert_eq!(
            ready_fields(),
            [("type", "wasm-demo-ready"), ("build", BUILD)]
        );
        assert_eq!(
            startup_error_fields("WebGL2"),
            [
                ("type", "wasm-demo-error"),
                ("build", BUILD),
                ("phase", "startup"),
                ("message", "WebGL2"),
            ]
        );
        assert_eq!(
            STARTUP_NOTICE,
            "The atune demo is unavailable right now. Reload the page, or open it in a current browser with WebGL2 and WebAssembly enabled."
        );
        let attrs: Vec<_> = failure_attributes().collect();
        let [(root, name, value), controls @ ..] = attrs.as_slice() else {
            panic!("missing failure attributes")
        };
        assert_eq!(
            (*root, *name, *value),
            ("atune-showcase", "data-atune-startup-failed", "true")
        );
        let expected = [
            "atune-toggle",
            "atune-step",
            "atune-reset",
            "atune-function",
            "atune-sampler",
            "atune-scheduler",
            "atune-budget",
            "atune-seed",
            "atune-random-seed",
            "atune-pace",
            "atune-map",
            "atune-chart",
            "atune-contours",
            "atune-formula",
            "atune-apply",
            "atune-brush",
            "atune-brush-size",
            "atune-copy",
        ];
        assert_eq!(
            controls.iter().map(|&(id, _, _)| id).collect::<Vec<_>>(),
            expected
        );
        assert!(
            controls
                .iter()
                .all(|&(_, name, value)| name == "disabled" && value.is_empty())
        );
    }
}
