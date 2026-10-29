//! Point-of-use security contract checks for the generated CLI help.

use atune_cli::Cli;

fn help_for(name: &str) -> String {
    use clap::CommandFactory;

    let mut command = Cli::command();
    let subcommand = command.find_subcommand_mut(name);
    assert!(subcommand.is_some(), "missing `{name}` subcommand");
    match subcommand {
        Some(subcommand) => subcommand.render_long_help().to_string(),
        None => String::new(),
    }
}

#[test]
fn observer_storage_help_states_the_no_auth_no_tls_boundary() {
    for name in [
        "best",
        "trials",
        "export",
        "top",
        "report",
        "doctor",
        "importance",
    ] {
        let help = help_for(name);
        for phrase in [
            "atune://host:port",
            "no authentication and no TLS",
            "loopback",
            "private VPN",
            "host firewall",
            "cloud/network ACL",
            "mTLS proxy",
        ] {
            assert!(
                help.contains(phrase),
                "`atune {name} --help` must state `{phrase}`:\n{help}"
            );
        }
    }
}

#[test]
fn local_storage_help_warns_about_plaintext_at_rest() {
    for name in ["run", "import", "serve"] {
        let help = help_for(name);
        for phrase in [
            "plaintext",
            "restrictive file permissions",
            "encrypted volume",
            "protected backups",
        ] {
            assert!(
                help.contains(phrase),
                "`atune {name} --help` must state `{phrase}`:\n{help}"
            );
        }
    }
    for name in ["import", "serve"] {
        let help = help_for(name);
        assert!(
            help.contains("SQLite"),
            "`atune {name} --help` must identify SQLite storage:\n{help}"
        );
    }
}

#[test]
fn run_help_warns_untrusted_program_is_not_sandboxed() {
    let help = help_for("run");
    for phrase in [
        "not a sandbox",
        "untrusted objective/program",
        "OS/container sandbox",
    ] {
        assert!(
            help.contains(phrase),
            "`atune run --help` must state `{phrase}`:\n{help}"
        );
    }
}

#[test]
fn observer_help_warns_plaintext_study_data_and_export_output() {
    for name in [
        "best",
        "trials",
        "export",
        "top",
        "report",
        "doctor",
        "importance",
    ] {
        let help = help_for(name);
        for phrase in [
            "Local Journal",
            "SQLite",
            "plaintext",
            "restrictive file permissions",
            "encrypted volume",
            "protected backups",
        ] {
            assert!(
                help.contains(phrase),
                "`atune {name} --help` must state `{phrase}`:\n{help}"
            );
        }
    }

    let export = help_for("export");
    assert!(
        export.contains("Export output is plaintext"),
        "`atune export --help` must warn about plaintext output:\n{export}"
    );
}
