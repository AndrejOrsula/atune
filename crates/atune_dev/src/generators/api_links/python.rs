//! The Python half: the live module's symbols, each pointed at its
//! `mkdocstrings` anchor or its submodule's section.

use crate::error::Result;
use crate::generators::pystub::{self, MemberKind};
use std::collections::BTreeMap;

/// The mkdocs page carrying the Python reference.
const PYTHON_PAGE: &str = "api/python.md";

/// The three Python submodules that have no `mkdocstrings` anchors of their own,
/// and the section heading each one's symbols are pointed at instead.
const SUBMODULE_SECTIONS: [(&str, &str); 3] = [
    ("atune.samplers", "atunesamplers"),
    ("atune.schedulers", "atuneschedulers"),
    ("atune.pb2", "atunepb2"),
];

/// Every Python symbol, as its dotted path → `page.md#anchor`.
///
/// The top-level module's members carry a `mkdocstrings` anchor each — one per
/// class, function and member, minted from the live object's canonical path — and
/// `mkdocs build --strict` validates every one of them. The `#[pymodule]`
/// submodules have no `:::` block to mint anchors from, so their symbols
/// point at the section that documents them.
///
/// A submodule is reached **twice**: once as a member of the top-level surface and
/// once as a surface of its own, and it is the first of those that produced this
/// generator's one fail-open bug — `atune.samplers` was written with a
/// `mkdocstrings` anchor because the *enclosing* surface has no section, even
/// though the symbol itself is a submodule. The section is therefore looked up by
/// the symbol's own dotted path first, and [`check_submodules_use_their_section`]
/// re-checks the whole map afterwards so the same slip cannot come back through a
/// different route.
///
/// An **alias** is the second such trap and produced the same class of dead link.
/// `atune.TrialPruned` and `atune.Pruned` are one live class object bound under two
/// names, so `mkdocstrings` renders it once and mints one anchor, from the
/// canonical path; a per-name anchor for the second spelling never exists. The map
/// therefore points an alias at **its target's** anchor — the section of the page
/// that does document the object — and [`resolve_aliases`] fails closed if the
/// target resolved to nothing, because a silently dropped alias is the dead link
/// this pass exists to remove.
pub(super) fn python_symbols() -> Result<BTreeMap<String, String>> {
    let surfaces = pystub::introspect()?;
    let sections: BTreeMap<&str, &str> = SUBMODULE_SECTIONS.iter().copied().collect();

    let mut symbols = BTreeMap::new();
    let mut aliases: Vec<(String, String)> = Vec::new();
    for surface in &surfaces {
        let section = sections.get(surface.dotted).copied();
        for member in &surface.members {
            add_member_symbols(
                &mut symbols,
                &mut aliases,
                surface.dotted,
                &member.name,
                &member.kind,
                section,
            );
        }
    }
    resolve_aliases(&mut symbols, &aliases)?;

    check_submodule_sections(&symbols)?;
    check_submodules_use_their_section(&symbols)?;
    Ok(symbols)
}

fn add_member_symbols(
    symbols: &mut BTreeMap<String, String>,
    aliases: &mut Vec<(String, String)>,
    surface: &str,
    member_name: &str,
    kind: &MemberKind,
    section: Option<&str>,
) {
    let dotted = format!("{surface}.{member_name}");
    // The symbol's own path decides, and the enclosing surface's is only
    // the fallback: `atune.samplers` is a submodule whether it is met as
    // `atune`'s member or as a surface in its own right.
    let anchor = SUBMODULE_SECTIONS
        .iter()
        .find_map(|(module, anchor)| (dotted == *module).then_some(*anchor))
        .or(section);
    let target = match anchor {
        Some(anchor) => format!("{PYTHON_PAGE}#{anchor}"),
        None => format!("{PYTHON_PAGE}#{dotted}"),
    };
    symbols.insert(dotted.clone(), target.clone());
    // Compiled submodule classes have public methods too. Preserve
    // every dotted lookup even though they share the section anchor.
    // Top-level class members each have an anchor of their own.
    if anchor.is_some() {
        if let MemberKind::Class { members, .. } = kind {
            add_class_member_symbols(
                symbols,
                &dotted,
                members.iter().map(|nested| &nested.name),
                Some(&target),
            );
        }
        return;
    }
    match kind {
        MemberKind::Class { members, .. } => add_class_member_symbols(
            symbols,
            &dotted,
            members.iter().map(|nested| &nested.name),
            None,
        ),
        // Recorded, not resolved here: the target may live on a surface
        // this loop has not reached yet.
        MemberKind::Alias { target } => aliases.push((dotted, target.clone())),
        _ => {}
    }
}

fn add_class_member_symbols<'a>(
    symbols: &mut BTreeMap<String, String>,
    dotted: &str,
    names: impl Iterator<Item = &'a String>,
    shared_target: Option<&str>,
) {
    for name in names {
        let nested_path = format!("{dotted}.{name}");
        if let Some(target) = shared_target {
            symbols.insert(nested_path, target.to_owned());
            continue;
        }
        // `pystub` synthesizes `__init__` from a `#[new]`
        // signature, but the live class has no `__init__` of
        // its own, so `mkdocstrings` documents the constructor
        // on the class heading and mints no member anchor.
        let anchor = if name == "__init__" {
            dotted.to_owned()
        } else {
            nested_path.clone()
        };
        symbols.insert(nested_path, format!("{PYTHON_PAGE}#{anchor}"));
    }
}

fn check_submodule_sections(symbols: &BTreeMap<String, String>) -> Result<()> {
    for (dotted, anchor) in SUBMODULE_SECTIONS {
        if !symbols.values().any(|target| target.ends_with(anchor)) {
            return Err(super::unclassifiable(format!(
                "no live symbol resolved to `{PYTHON_PAGE}#{anchor}`, so either `{dotted}` has \
                 lost its members or this generator's submodule table names a module that no \
                 longer exists"
            )));
        }
    }
    Ok(())
}

/// Repoints every alias at the anchor its canonical target resolved to.
///
/// `pystub`'s [`canonicalize_aliases`](crate::generators::pystub) has already decided which of
/// several names for one live class is canonical; this only follows that decision
/// into the map. The target is looked up in the finished map rather than
/// re-derived, so an alias to a *submodule* symbol lands on the submodule's
/// section exactly as the symbol itself does, with no second rule to keep in step.
///
/// # Errors
///
/// [`Error::Unclassifiable`](crate::error::Error) when the target has no entry.
/// That cannot happen while both names come from the same introspection pass, and
/// it is an error rather than a skip precisely because the alternative — leaving
/// the alias pointing at an anchor minted from its own name — is the dead link
/// `check-api-links` found in the map (`atune.TrialPruned`).
fn resolve_aliases(
    symbols: &mut BTreeMap<String, String>,
    aliases: &[(String, String)],
) -> Result<()> {
    for (dotted, target) in aliases {
        let Some(resolved) = symbols.get(target).cloned() else {
            return Err(super::unclassifiable(format!(
                "`{dotted}` is a second name for `{target}`, which resolved to no page: \
                 `mkdocstrings` mints one anchor per live object, from the canonical path, so \
                 the alias has nowhere of its own to point and the target must be in the map"
            )));
        };
        symbols.insert(dotted.clone(), resolved);
    }
    Ok(())
}

/// Fails if a submodule symbol was given a `mkdocstrings` anchor.
///
/// The invariant, stated once so that no future edit to the loop above has to
/// restate it: **a symbol that is a `#[pymodule]` submodule, or lives under one,
/// resolves to that submodule's section anchor and to nothing else.** A
/// `mkdocstrings` anchor is minted from a `:::` directive, `docs/api/python.md`
/// carries none for these submodules, and `mkdocs build --strict` only notices
/// when a page happens to name the symbol — so the check has to be here, where it
/// runs on every symbol on every build.
fn check_submodules_use_their_section(symbols: &BTreeMap<String, String>) -> Result<()> {
    for (dotted, target) in symbols {
        let Some((_, anchor)) = SUBMODULE_SECTIONS
            .iter()
            .find(|(module, _)| dotted == module || dotted.starts_with(&format!("{module}.")))
        else {
            continue;
        };
        let expected = format!("{PYTHON_PAGE}#{anchor}");
        if target != &expected {
            return Err(super::unclassifiable(format!(
                "`{dotted}` is a `#[pymodule]` submodule symbol and resolves to `{target}`, but a \
                 submodule has no `:::` directive on {PYTHON_PAGE} and therefore no anchor of its \
                 own; it must resolve to `{expected}`, the section that documents it"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    #[test]
    fn a_submodule_resolves_to_its_section_by_either_route() {
        // The fail-open bug: a submodule is met twice — as a member of the top-level
        // surface and as a surface of its own — and the first route wrote a
        // `mkdocstrings` anchor that `docs/api/python.md` mints for nothing.
        let python = super::python_symbols().unwrap();
        for (dotted, anchor) in super::SUBMODULE_SECTIONS {
            assert_eq!(
                python.get(dotted).map(String::as_str),
                Some(format!("api/python.md#{anchor}").as_str()),
                "{dotted} met as a member of `atune`"
            );
        }
        assert_eq!(
            python.get("atune.samplers.Tpe").map(String::as_str),
            Some("api/python.md#atunesamplers")
        );
        for symbol in [
            "atune.pb2.InRunPopulation.__init__",
            "atune.pb2.InRunPopulation.lineage",
            "atune.pb2.InRunPopulation.snapshot",
            "atune.pb2.Ipbt.round",
            "atune.pb2.Ipbt.decide",
            "atune.pb2.Ipbt.restore",
        ] {
            assert_eq!(
                python.get(symbol).map(String::as_str),
                Some("api/python.md#atunepb2"),
                "{symbol}"
            );
        }
    }

    #[test]
    fn a_submodule_symbol_with_a_mkdocstrings_anchor_is_rejected() {
        // The invariant, checked rather than merely restored: the anchor that
        // caused the fail-open bug must fail the whole generator, not just be absent.
        let symbols = BTreeMap::from([(
            "atune.samplers.Tpe".to_owned(),
            "api/python.md#atune.samplers.Tpe".to_owned(),
        )]);
        let error = super::check_submodules_use_their_section(&symbols)
            .expect_err("a mkdocstrings anchor on a submodule symbol must be rejected");
        let message = error.to_string();
        assert!(message.contains("atunesamplers"), "{message}");
        assert!(message.contains("no `:::` directive"), "{message}");
    }

    #[test]
    fn an_alias_points_at_the_anchor_its_target_got() {
        // `atune.TrialPruned` and `atune.Pruned` are one live class under two
        // names. `mkdocstrings` renders it once, so only the canonical name has an
        // `id=` — and the map claimed `#atune.TrialPruned` until `check-api-links`
        // measured the built page and found nothing there.
        let python = super::python_symbols().unwrap();
        let canonical = python
            .get("atune.Pruned")
            .expect("the canonical name is in the map");
        assert_eq!(python.get("atune.TrialPruned"), Some(canonical));
        assert_eq!(canonical, "api/python.md#atune.Pruned");
    }

    #[test]
    fn an_alias_to_an_unmapped_target_fails_the_generator() {
        // Fail-closed: the alternative is the alias keeping an anchor minted from
        // its own name, which is exactly the dead link this pass removes.
        let mut symbols = BTreeMap::new();
        let error = super::resolve_aliases(
            &mut symbols,
            &[("atune.TrialPruned".to_owned(), "atune.Pruned".to_owned())],
        )
        .expect_err("an alias whose target resolved to nothing must fail");
        let message = error.to_string();
        assert!(message.contains("atune.TrialPruned"), "{message}");
        assert!(message.contains("second name for"), "{message}");
    }
}
