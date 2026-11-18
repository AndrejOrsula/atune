use super::mirror::TABLES;
use std::collections::BTreeMap;
use std::path::Path;
use toml_edit::DocumentMut;

fn table(toml: &str, path: &[&str]) -> BTreeMap<String, String> {
    let document: DocumentMut = toml.parse().unwrap();
    super::mirror::lints(&document, path, Path::new("test")).unwrap()
}

/// Compares a workspace `[workspace.lints.clippy]` body with a crate's
/// `[lints.clippy]` mirror body and checks that this yields exactly one
/// failure, whose message contains `needle`.
fn assert_one_failure_naming(workspace: &str, mirror: &str, needle: &str) {
    let expected = table(
        &format!("[workspace.lints.clippy]\n{workspace}"),
        &["workspace", "lints", "clippy"],
    );
    let actual = table(&format!("[lints.clippy]\n{mirror}"), &["lints", "clippy"]);
    let failures = super::mirror::compare("clippy", &expected, &actual);
    let [failure] = failures.as_slice() else {
        panic!("one divergence, so one failure: {failures:?}");
    };
    let failure = failure.to_string();
    assert!(
        failure.contains(needle),
        "expected {needle:?} in: {failure}"
    );
}

#[test]
fn the_repository_itself_passes() {
    // The check's own subject, so a failure here is the real gate firing
    // rather than a fixture problem.
    super::run().expect("the workspace and the mirror agree");
}

#[test]
fn a_lint_added_only_to_the_workspace_is_reported() {
    // The failure names the lint that was not copied.
    assert_one_failure_naming(
        "pedantic = \"warn\"\ndbg_macro = \"warn\"\n",
        "pedantic = \"warn\"\n",
        "dbg_macro",
    );
}

#[test]
fn a_lint_present_only_in_the_mirror_is_reported() {
    // The failure says the workspace does not have the lint.
    assert_one_failure_naming(
        "pedantic = \"warn\"\n",
        "pedantic = \"warn\"\ndbg_macro = \"warn\"\n",
        "which `[workspace.lints",
    );
}

#[test]
fn a_dropped_priority_is_a_divergence_rather_than_a_match() {
    // The case a naive level-only comparison would miss: a lint group
    // without its negative priority stops yielding to the specific lints
    // that follow it.
    // The value differs, so it is reported as drift.
    assert_one_failure_naming(
        "pedantic = { level = \"warn\", priority = -1 }\n",
        "pedantic = \"warn\"\n",
        "has drifted",
    );
}

#[test]
fn a_comment_on_a_lint_is_not_a_difference() {
    // Both manifests carry comments on these keys. A renderer that kept
    // them would make every commented lint look drifted.
    let expected = table(
        "[workspace.lints.rust]\n# why\nmissing_docs = \"warn\"\n",
        &["workspace", "lints", "rust"],
    );
    let actual = table(
        "[lints.rust]\nmissing_docs = \"warn\"\n",
        &["lints", "rust"],
    );
    assert!(
        super::mirror::compare("rust", &expected, &actual).is_empty(),
        "a comment is not a lint level"
    );
}

#[test]
fn a_relaxed_lint_that_is_absent_is_not_told_to_copy_the_workspace_value() {
    // The general "missing" message ends "copy the line across". For
    // `unsafe_code` that instruction would re-impose `forbid` on the one
    // crate that cannot build under it — a message that turns a red gate
    // into a wasted afternoon.
    let expected = table(
        "[workspace.lints.rust]\nunsafe_code = \"forbid\"\n",
        &["workspace", "lints", "rust"],
    );
    let actual = table(
        "[lints.rust]\nmissing_docs = \"warn\"\n",
        &["lints", "rust"],
    );
    let failures = super::mirror::compare("rust", &expected, &actual);
    let absent = failures
        .iter()
        .map(ToString::to_string)
        .find(|text| text.contains("unsafe_code"))
        .expect("the absent relaxation is reported");
    assert!(
        absent.contains("do NOT copy the workspace value here"),
        "and it says the opposite of the general hint: {absent}"
    );
    assert!(
        !absent.contains("copy the line across"),
        "the general hint must not also appear: {absent}"
    );
}

#[test]
fn the_recorded_relaxation_must_still_be_a_relaxation() {
    // `unsafe_code` is the one lint allowed to differ — but only in the
    // recorded direction. Mirroring `forbid` back is as much a failure as
    // widening it to `allow`, because either way the record has stopped
    // describing the tree.
    let expected = table(
        "[workspace.lints.rust]\nunsafe_code = \"forbid\"\n",
        &["workspace", "lints", "rust"],
    );
    for wrong in ["\"forbid\"", "\"allow\"", "\"warn\""] {
        let actual = table(
            &format!("[lints.rust]\nunsafe_code = {wrong}\n"),
            &["lints", "rust"],
        );
        let failures = super::mirror::compare("rust", &expected, &actual);
        assert_eq!(
            failures.len(),
            1,
            "`{wrong}` is not the recorded relaxation"
        );
        assert!(
            failures[0]
                .to_string()
                .contains("the recorded relaxation is"),
            "the failure quotes the record: {}",
            failures[0]
        );
    }
    let right = table("[lints.rust]\nunsafe_code = \"deny\"\n", &["lints", "rust"]);
    assert!(
        super::mirror::compare("rust", &expected, &right).is_empty(),
        "the recorded direction is the one that passes"
    );
}

#[test]
fn both_tables_are_checked() {
    assert_eq!(TABLES, ["rust", "clippy"], "a third table needs a decision");
}
