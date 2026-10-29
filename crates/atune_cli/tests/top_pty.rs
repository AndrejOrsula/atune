#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "the PTY regression test reports its own fixture and transcript failures"
)]
#![cfg_attr(
    not(target_os = "linux"),
    allow(
        dead_code,
        unused_imports,
        reason = "the util-linux PTY implementation is Linux-only"
    )
)]
//! End-to-end proof for `atune top` in a real pseudo-terminal.
//!
//! The test intentionally drives the built binary through util-linux `script`.
//! That gives crossterm a real PTY, so the assertions cover the terminal setup
//! and teardown that ratatui's `TestBackend` cannot observe.

use atune::atune_core::id::{StudyId, WorkerId};
use atune::atune_core::space::{Distribution, ParamValue};
use atune::atune_core::storage::{
    ClaimRequest, ClaimTarget, FinalizationIntent, JournalStorage, OutboxAdvanceRequest,
    OutboxEffectCompletion, OutboxEffectIntent, OutboxEffectKey, OutboxPhase, ParamWrite,
    ReservationOutcome, ReserveAndCreateRequest, Storage, TerminalOutcome, TerminalRequest,
    TrialLifecycleStorage,
};
use atune::atune_core::study::{Direction, StudyConfig};
use atune::atune_core::trial::TrialState;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const TOP_PTY_FIXTURE: &str = "top-pty-fixture";
const TOP_PTY_EFFECT: u32 = 17;
const TOP_PTY_TIMEOUT: Duration = Duration::from_secs(10);
const TOP_PTY_TEST_COMMAND: &str = "cargo test -p atune_cli --test top_pty -- --test-threads=1";
const EVIDENCE_SOURCES: &[&str] = &[
    "crates/atune_cli/src/top.rs",
    "crates/atune_cli/src/top/live.rs",
    "crates/atune_cli/src/top/render.rs",
    "crates/atune_cli/src/summary.rs",
    "crates/atune_cli/src/summary/format.rs",
    "crates/atune_cli/src/summary/growth.rs",
    "crates/atune_cli/src/summary/observer.rs",
    "crates/atune_cli/src/summary/reduction.rs",
    "crates/atune_cli/src/summary/study_summary.rs",
    "crates/atune_cli/tests/top_pty.rs",
    "crates/atune_dev/env_public.toml",
    "crates/atune_core/src/study/reader.rs",
    "crates/atune_core/src/study/snapshot.rs",
];

/// Creates a study whose source is complete while its paused target and source
/// finalization remain observable to the read-only viewer.
fn populate(path: &Path) {
    let storage = JournalStorage::try_new(path).expect("open fixture journal");
    let study = storage
        .create_study(
            StudyConfig::new(TOP_PTY_FIXTURE)
                .with_seed(17)
                .with_directions([Direction::Minimize])
                .expect("one objective direction"),
        )
        .expect("create fixture study");
    let lifecycle = storage
        .trial_lifecycle()
        .expect("journal lifecycle capability");

    let target = reserve(lifecycle, study, 2);
    let target_id = target.trial_id();
    let target_token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(target),
            WorkerId::new(11),
            1,
        ))
        .expect("claim target");
    lifecycle
        .fenced_mutate(atune::atune_core::storage::FencedMutationRequest::new(
            target_token,
            atune::atune_core::storage::FencedMutation::Pause,
        ))
        .expect("pause target");

    let source = reserve(lifecycle, study, 2);
    let source_token = lifecycle
        .claim(
            ClaimRequest::new(ClaimTarget::Reservation(source), WorkerId::new(12), 2).with_params(
                vec![ParamWrite {
                    name: "x".to_owned(),
                    distribution: Distribution::try_new_with_float(0.0, 1.0)
                        .expect("valid fixture distribution"),
                    value: ParamValue::F64(0.25),
                }],
            ),
        )
        .expect("claim source");
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(source_token, TerminalOutcome::Complete(vec![0.17])),
            FinalizationIntent::new().with_effect(OutboxEffectIntent::new_with_resume(
                TOP_PTY_EFFECT,
                target_id,
            )),
        )
        .expect("commit source and outbox");

    for phase in [
        OutboxPhase::Initial,
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
    ] {
        assert_eq!(
            lifecycle
                .advance_outbox(OutboxAdvanceRequest::new(key, phase))
                .expect("advance outbox phase"),
            phase.next().expect("non-final phase has a successor"),
        );
    }
    lifecycle
        .complete_outbox_effect(OutboxEffectCompletion::new(OutboxEffectKey::new(
            key,
            TOP_PTY_EFFECT,
        )))
        .expect("acknowledge effect");

    let source_trial = storage
        .get_trial(source_token.trial_id())
        .expect("read source");
    assert_eq!(source_trial.state, TrialState::Complete);
    assert_eq!(
        storage.get_trial(target_id).expect("read target").state,
        TrialState::Paused
    );
    let outbox = lifecycle
        .get_outbox(key)
        .expect("read outbox")
        .expect("outbox remains pending");
    assert_eq!(outbox.phase, OutboxPhase::Effects);
    assert!(
        outbox
            .completed_effects
            .contains(&OutboxEffectKey::new(key, TOP_PTY_EFFECT))
    );
}

fn reserve(
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
    max_trials: u64,
) -> atune::atune_core::storage::TrialReservation {
    match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(max_trials)))
        .expect("reserve fixture trial")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("fixture budget unexpectedly exhausted"),
    }
}

/// Captures every directory entry's bytes and kind for the read-only proof.
fn directory_snapshot(dir: &Path) -> BTreeMap<String, (bool, Vec<u8>)> {
    let mut snapshot = BTreeMap::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(directory).expect("read fixture directory") {
            let entry = entry.expect("read fixture directory entry");
            let path = entry.path();
            let metadata = std::fs::symlink_metadata(&path).expect("stat fixture entry");
            let is_file = metadata.file_type().is_file();
            let bytes = if is_file {
                std::fs::read(&path).expect("read fixture entry")
            } else {
                Vec::new()
            };
            if metadata.is_dir() {
                pending.push(path.clone());
            }
            snapshot.insert(
                path.strip_prefix(dir)
                    .expect("fixture descendant")
                    .to_string_lossy()
                    .into_owned(),
                (is_file, bytes),
            );
        }
    }
    snapshot
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crate has a workspace parent")
        .parent()
        .expect("workspace has a repository root")
        .to_path_buf()
}

fn git_output(workspace: &Path, args: &[&str]) -> std::process::Output {
    Command::new("git")
        .args(args)
        .current_dir(workspace)
        .output()
        .unwrap_or_else(|error| panic!("run git {args:?}: {error}"))
}

fn git_bytes(workspace: &Path, args: &[&str]) -> Vec<u8> {
    let output = git_output(workspace, args);
    assert!(
        output.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn git_text(workspace: &Path, args: &[&str]) -> String {
    let text = String::from_utf8_lossy(&git_bytes(workspace, args))
        .trim()
        .to_owned();
    assert!(!text.is_empty(), "git {args:?} returned empty output");
    text
}

fn git_hash_bytes(workspace: &Path, bytes: &[u8]) -> String {
    let mut child = Command::new("git")
        .args(["hash-object", "--stdin"])
        .current_dir(workspace)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn git hash-object");
    child
        .stdin
        .take()
        .expect("git hash-object stdin")
        .write_all(bytes)
        .expect("write git hash-object input");
    let output = child.wait_with_output().expect("wait for git hash-object");
    assert!(
        output.status.success(),
        "git hash-object failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let hash = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    assert!(!hash.is_empty(), "git hash-object returned empty output");
    hash
}

fn git_file_hash(workspace: &Path, path: &Path) -> String {
    git_text(
        workspace,
        &[
            "hash-object",
            "--",
            path.to_str().expect("UTF-8 evidence path"),
        ],
    )
}

fn untracked_content_hashes(workspace: &Path) -> Vec<(String, String)> {
    let mut paths: Vec<_> = git_bytes(
        workspace,
        &["ls-files", "--others", "--exclude-standard", "-z"],
    )
    .split(|byte| *byte == 0)
    .filter(|path| !path.is_empty())
    .map(|path| String::from_utf8(path.to_vec()).expect("UTF-8 untracked path"))
    .collect();
    paths.sort();
    paths
        .into_iter()
        .map(|path| {
            let hash = git_file_hash(workspace, Path::new(&path));
            (path, hash)
        })
        .collect()
}

fn untracked_content_manifest(workspace: &Path, entries: &[(String, String)]) -> String {
    let mut contents = String::new();
    for (path, hash) in entries {
        writeln!(contents, "{}\t{hash}", path.escape_default())
            .expect("write untracked content manifest");
    }
    git_hash_bytes(workspace, contents.as_bytes())
}

fn tool_version(name: &str) -> String {
    let output = Command::new(name)
        .arg("--version")
        .output()
        .unwrap_or_else(|error| panic!("run {name} --version: {error}"));
    assert!(
        output.status.success(),
        "{name} --version failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    let version = text.lines().next().unwrap_or_default().trim().to_owned();
    assert!(
        !version.is_empty(),
        "{name} --version returned empty output"
    );
    version.replace('\r', "\\r").replace('\n', "\\n")
}

fn remove_stale_evidence(path: &Path) {
    if let Err(error) = std::fs::remove_file(path) {
        assert_eq!(
            error.kind(),
            io::ErrorKind::NotFound,
            "remove stale PTY evidence {}: {error}",
            path.display()
        );
    }
    assert!(
        !path.exists(),
        "stale PTY evidence remains: {}",
        path.display()
    );
}

/// Writes provenance beside the transcript so it cannot be mistaken for a
/// result from a different source tree or toolchain.
fn write_evidence_manifest(
    workspace: &Path,
    evidence: &Path,
    capture: &Path,
    script_command: &str,
    tool_versions: &[(&str, String)],
) {
    let status = git_bytes(
        workspace,
        &["status", "--porcelain", "--untracked-files=all"],
    );
    let tracked_diff = git_bytes(workspace, &["diff", "HEAD", "--binary", "--no-ext-diff"]);
    let untracked_entries = untracked_content_hashes(workspace);
    let untracked_manifest_hash = untracked_content_manifest(workspace, &untracked_entries);
    let head = git_text(workspace, &["rev-parse", "HEAD"]);
    let dirty = !status.is_empty();
    let mut manifest = String::new();
    writeln!(manifest, "head={head}").expect("write manifest head");
    writeln!(manifest, "git_dirty={dirty}").expect("write manifest dirty flag");
    writeln!(
        manifest,
        "git_status_command=git status --porcelain --untracked-files=all"
    )
    .expect("write manifest status command");
    writeln!(
        manifest,
        "git_status_hash={}",
        git_hash_bytes(workspace, &status).trim()
    )
    .expect("write manifest status hash");
    writeln!(
        manifest,
        "tracked_diff_head_hash={}",
        git_hash_bytes(workspace, &tracked_diff)
    )
    .expect("write manifest diff hash");
    writeln!(
        manifest,
        "tracked_diff_command=git diff HEAD --binary --no-ext-diff"
    )
    .expect("write manifest diff command");
    writeln!(
        manifest,
        "untracked_content_manifest_hash={untracked_manifest_hash}"
    )
    .expect("write manifest untracked hash");
    writeln!(
        manifest,
        "untracked_content_command=git ls-files --others --exclude-standard -z"
    )
    .expect("write manifest untracked command");
    writeln!(manifest, "untracked_file_count={}", untracked_entries.len())
        .expect("write manifest untracked count");
    for (path, hash) in &untracked_entries {
        writeln!(
            manifest,
            "untracked_file_hash={}={hash}",
            path.escape_default()
        )
        .expect("write manifest untracked file hash");
    }
    writeln!(manifest, "test_command={TOP_PTY_TEST_COMMAND}").expect("write manifest command");
    writeln!(manifest, "test_status=0").expect("write manifest status");
    writeln!(manifest, "script_command={script_command}").expect("write manifest script");
    writeln!(manifest, "transcript={}", capture.display()).expect("write manifest transcript");
    writeln!(
        manifest,
        "transcript_hash={}",
        git_file_hash(workspace, capture)
    )
    .expect("write manifest transcript hash");
    for (name, version) in tool_versions {
        writeln!(manifest, "{name}_version={version}").expect("write manifest tool version");
    }
    for source in EVIDENCE_SOURCES {
        let path = workspace.join(source);
        writeln!(
            manifest,
            "source_hash_{source}={}",
            git_file_hash(workspace, &path)
        )
        .expect("write manifest source hash");
    }
    std::fs::write(evidence.join("top-pty.manifest"), manifest)
        .expect("write PTY evidence manifest");
}

/// Drops `script(1)`'s opening header line, if it wrote one.
///
/// util-linux `script` begins a typescript with `Script started on ...` and
/// quotes the command it was handed inside it -- it does so even under `-q`,
/// measured on util-linux 2.39.3. The command this test runs carries all three
/// `__ATUNE_TOP_*` literals in its `printf` format, so each marker lands in the
/// transcript **twice**: once echoed in that header, before the program has run
/// at all, and once where the shell actually printed it after cleanup.
///
/// Forward searches therefore found the wrong copy. `assert_terminal_cleanup`
/// read the status marker at byte 326 against an alternate-screen enter at 473
/// and concluded the terminal had reported status before it ever entered the
/// alternate screen; `marker` would likewise have returned `%s` from the format
/// string rather than a value. The ordering it checks was correct all along.
///
/// Removing the header leaves exactly one occurrence of each marker, so every
/// lookup below means what it reads as. A transcript without the header is
/// returned unchanged, so this stays correct if a `script` build omits it.
fn strip_script_header(transcript: &[u8]) -> &[u8] {
    if !transcript.starts_with(b"Script started on") {
        return transcript;
    }
    match transcript.iter().position(|&byte| byte == b'\n') {
        Some(end) => &transcript[end + 1..],
        None => transcript,
    }
}

fn marker<'a>(transcript: &'a str, prefix: &str) -> &'a str {
    transcript
        .lines()
        .find_map(|line| line.strip_prefix(prefix))
        .unwrap_or_else(|| panic!("missing marker {prefix:?} in PTY transcript"))
}

/// Removes crossterm CSI cursor/style controls while retaining pane text.
fn visible_text(transcript: &[u8]) -> String {
    let mut visible = Vec::with_capacity(transcript.len());
    let mut index = 0;
    while index < transcript.len() {
        if transcript[index] != 0x1b {
            visible.push(transcript[index]);
            index += 1;
            continue;
        }
        index += 1;
        if transcript.get(index) == Some(&b'[') {
            index += 1;
            while let Some(byte) = transcript.get(index).copied() {
                index += 1;
                if (0x40..=0x7e).contains(&byte) {
                    break;
                }
            }
        } else {
            index = index.saturating_add(1);
        }
    }
    String::from_utf8_lossy(&visible).into_owned()
}

fn assert_in_order(text: &str, terms: &[&str]) {
    let mut offset = 0;
    for term in terms {
        let found = text[offset..]
            .find(term)
            .unwrap_or_else(|| panic!("missing pane text {term:?}"));
        offset += found + term.len();
    }
}

fn has_pty_tool(name: &str) -> bool {
    Command::new(name)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// `setsid` makes the launcher PID the process-group leader. Killing that
/// group on timeout contains the shell and the actual `atune` child as well.
fn terminate_process_group(child: &mut Child) {
    let process_group = format!("-{}", child.id());
    let _ = Command::new("kill")
        .args(["-KILL", "--", &process_group])
        .status();
    let _ = child.wait();
}

fn wait_for_top(mut child: Child, input: &mut impl Write, capture: &Path) -> io::Result<Vec<u8>> {
    let deadline = Instant::now() + TOP_PTY_TIMEOUT;
    let mut quit_sent = false;
    loop {
        let bytes = std::fs::read(capture).unwrap_or_default();
        if !quit_sent
            && bytes
                .windows(b"pending finalizations".len())
                .any(|window| window == b"pending finalizations")
        {
            if let Err(error) = input.write_all(b"q").and_then(|()| input.flush()) {
                terminate_process_group(&mut child);
                return Err(error);
            }
            quit_sent = true;
        }
        let status = match child.try_wait() {
            Ok(status) => status,
            Err(error) => {
                terminate_process_group(&mut child);
                return Err(error);
            }
        };
        if let Some(status) = status {
            assert!(
                status.success(),
                "script/top exited unsuccessfully: {status}"
            );
            return std::fs::read(capture);
        }
        if Instant::now() >= deadline {
            terminate_process_group(&mut child);
            panic!(
                "timed out waiting for atune top; transcript: {}",
                capture.display()
            );
        }
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn cleanup_status_ignores_script_command_header() {
    // util-linux 2.39 includes the command in its log header, unlike 2.37.
    // Its quoted printf source is metadata, not the child's status output.
    let transcript = b"Script started [COMMAND=\"printf '\\n__ATUNE_TOP_STATUS__%s'\"]\n\
        \x1b[?1049h\x1b[?1049l\x1b[?25h\n\
        __ATUNE_TOP_STATUS__0\n__ATUNE_TOP_BEFORE__mode\n__ATUNE_TOP_AFTER__mode\n";
    assert_terminal_cleanup(transcript, &visible_text(transcript));
}

#[test]
#[should_panic(expected = "status marker")]
fn cleanup_requires_status_output_not_only_command_header() {
    let transcript = b"Script started [COMMAND=\"printf '\\n__ATUNE_TOP_STATUS__%s'\"]\n\
        \x1b[?1049h\x1b[?1049l\x1b[?25h\n";
    assert_terminal_cleanup(transcript, &visible_text(transcript));
}

#[test]
#[should_panic(expected = "terminal cleanup must leave alternate screen")]
fn cleanup_rejects_status_before_cursor_restoration() {
    let transcript = b"\x1b[?1049h\x1b[?1049l\n__ATUNE_TOP_STATUS__0\n\
        \x1b[?25h\n__ATUNE_TOP_BEFORE__mode\n__ATUNE_TOP_AFTER__mode\n";
    assert_terminal_cleanup(transcript, &visible_text(transcript));
}

fn assert_terminal_cleanup(transcript: &[u8], transcript_text: &str) {
    let enter = transcript
        .windows(b"\x1b[?1049h".len())
        .position(|window| window == b"\x1b[?1049h")
        .expect("alternate-screen enter sequence");
    let leave = transcript
        .windows(b"\x1b[?1049l".len())
        .position(|window| window == b"\x1b[?1049l")
        .expect("alternate-screen leave sequence");
    let cursor_show = transcript
        .windows(b"\x1b[?25h".len())
        .position(|window| window == b"\x1b[?25h")
        .expect("cursor-show cleanup sequence");
    let status_marker = transcript
        .windows(b"\n__ATUNE_TOP_STATUS__".len())
        .position(|window| window == b"\n__ATUNE_TOP_STATUS__")
        .expect("status marker");
    assert!(
        enter < leave && leave < cursor_show && cursor_show < status_marker,
        "terminal cleanup must leave alternate screen, show cursor, then report status"
    );

    assert_eq!(marker(transcript_text, "__ATUNE_TOP_STATUS__"), "0");
    let before_mode = marker(transcript_text, "__ATUNE_TOP_BEFORE__");
    let after_mode = marker(transcript_text, "__ATUNE_TOP_AFTER__");
    assert!(
        !before_mode.is_empty(),
        "before terminal mode marker is empty"
    );
    assert!(
        !after_mode.is_empty(),
        "after terminal mode marker is empty"
    );
    assert_eq!(
        before_mode, after_mode,
        "raw terminal mode must be restored exactly",
    );
}

#[cfg(target_os = "linux")]
#[test]
fn top_real_pty_renders_pending_effects_and_restores_terminal() {
    let workspace = workspace_root();
    let head = git_text(&workspace, &["rev-parse", "HEAD"]);
    let evidence = workspace.join("target/visual").join(head).join("top-pty");
    std::fs::create_dir_all(&evidence).expect("create PTY evidence directory");
    let capture = evidence.join("top-pty.transcript");
    let manifest = evidence.join("top-pty.manifest");
    remove_stale_evidence(&capture);
    remove_stale_evidence(&manifest);

    let required_tools = ["script", "stty", "setsid", "kill"];
    let missing_tools: Vec<_> = required_tools
        .into_iter()
        .filter(|tool| !has_pty_tool(tool))
        .collect();
    assert!(
        missing_tools.is_empty(),
        "top PTY regression requires Linux PTY tools; missing: {}",
        missing_tools.join(", ")
    );
    let tool_versions: Vec<_> = required_tools
        .into_iter()
        .map(|tool| (tool, tool_version(tool)))
        .collect();

    let dir = tempfile::tempdir().expect("create fixture directory");
    let journal = dir.path().join("study.atj");
    populate(&journal);
    let before_bytes = std::fs::read(&journal).expect("read fixture journal before top");
    let before_dir = directory_snapshot(dir.path());

    let binary = assert_cmd::cargo::cargo_bin("atune");
    let command = "if ! stty rows 24 cols 100; then exit 125; fi; before=$(stty -g) || exit 126; if [ -z \"$before\" ]; then exit 127; fi; \"$ATUNE_TOP_BIN\" top --study \"$ATUNE_TOP_STUDY\" --interval 100; status=$?; after=$(stty -g) || exit 128; if [ -z \"$after\" ]; then exit 129; fi; printf '\\n__ATUNE_TOP_STATUS__%s\\n__ATUNE_TOP_BEFORE__%s\\n__ATUNE_TOP_AFTER__%s\\n' \"$status\" \"$before\" \"$after\"; exit \"$status\"";
    let mut child = Command::new("setsid")
        .arg("script")
        .args(["-qefc", command])
        .arg(&capture)
        .env("ATUNE_TOP_BIN", &binary)
        .env("ATUNE_TOP_STUDY", &journal)
        .env("SHELL", "/bin/sh")
        .env_remove("DISPLAY")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn script PTY");
    let mut input = child.stdin.take().expect("script PTY stdin");
    let raw_transcript = wait_for_top(child, &mut input, &capture).expect("read PTY transcript");
    drop(input);
    let transcript = strip_script_header(&raw_transcript);
    let transcript_text = visible_text(transcript);

    assert_in_order(
        &transcript_text,
        &[
            "atune",
            "top-pty-fixture",
            "consistency",
            "Atomic",
            "complete",
            "paused",
            "best trial #1",
            "pending finalizations — 1",
            "phase",
            "Effects",
            "completed",
            "effects:",
            "17",
        ],
    );

    assert_terminal_cleanup(transcript, &transcript_text);
    assert_eq!(
        std::fs::read(&journal).expect("read fixture journal after top"),
        before_bytes
    );
    assert_eq!(directory_snapshot(dir.path()), before_dir);

    write_evidence_manifest(&workspace, &evidence, &capture, command, &tool_versions);
}

#[cfg(not(target_os = "linux"))]
#[test]
#[ignore = "requires Linux util-linux script, stty, setsid, and kill"]
fn top_real_pty_renders_pending_effects_and_restores_terminal() {}
