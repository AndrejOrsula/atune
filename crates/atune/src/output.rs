//! Safe, staged publication for file outputs.
//!
//! An [`OutputPlan`] validates every destination before a caller creates an
//! artifact. A [`StagedOutput`] then writes the complete artifact to an
//! exclusively-created temporary file in the destination directory and
//! publishes it only after source and destination identities are checked
//! again. This keeps generic exporters from replacing a study file or one of
//! its fixed sidecars by accident.
//!
//! Existing-output access retention includes [`std::fs::Permissions`] plus the
//! supported platform access metadata: Unix owner/group and mode, Linux POSIX
//! access ACLs, macOS extended ACLs, and Windows owner/group/DACL protection.
//! On a target that is neither Unix nor Windows only the portable
//! [`std::fs::Permissions`] (the read-only bit) is retained. Arbitrary xattrs,
//! audit SACLs, mandatory labels, alternate streams, and hostile-directory
//! races remain outside this contract.

mod access;
mod output_plan;
mod path;
mod staged_output;
mod types;

pub use types::{OutputPlan, StagedOutput};

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::path::Path;

    use super::OutputPlan;
    use crate::Error;

    #[cfg(target_os = "linux")]
    fn linux_acl_bytes(entries: &[(u16, u16, u32)]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(4 + entries.len() * 8);
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        for &(tag, permissions, identifier) in entries {
            bytes.extend_from_slice(&tag.to_le_bytes());
            bytes.extend_from_slice(&permissions.to_le_bytes());
            bytes.extend_from_slice(&identifier.to_le_bytes());
        }
        bytes
    }

    #[cfg(target_os = "linux")]
    fn set_linux_xattr(path: &Path, name: &str, value: &[u8]) -> bool {
        match rustix::fs::setxattr(path, name, value, rustix::fs::XattrFlags::empty()) {
            Ok(()) => true,
            Err(
                rustix::io::Errno::ACCESS
                | rustix::io::Errno::NOSYS
                | rustix::io::Errno::OPNOTSUPP
                | rustix::io::Errno::PERM,
            ) => false,
            Err(error) => panic!("setting Linux ACL xattr failed: {error}"),
        }
    }

    fn publish(protected: Option<Vec<std::path::PathBuf>>, path: &Path, bytes: &[u8]) {
        let plan = OutputPlan::try_new(protected, &[path]).unwrap();
        let mut staged = plan.stage(path).unwrap();
        staged.file_mut().write_all(bytes).unwrap();
        staged.publish().unwrap();
    }

    #[test]
    fn known_empty_provenance_can_replace_existing_output() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("result");
        publish(Some(Vec::new()), &path, b"first");
        publish(Some(Vec::new()), &path, b"second");
        assert_eq!(std::fs::read(path).unwrap(), b"second");
    }

    #[test]
    fn unknown_provenance_refuses_existing_output() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"keep").unwrap();
        let error = OutputPlan::try_new(None, &[path.as_path()]).unwrap_err();
        assert!(matches!(error, Error::Conflict(_)));
        assert_eq!(std::fs::read(path).unwrap(), b"keep");
    }

    #[test]
    fn protected_source_aliases_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source");
        let alias = dir.path().join("alias");
        std::fs::write(&source, b"source").unwrap();
        std::fs::hard_link(&source, &alias).unwrap();
        assert!(matches!(
            OutputPlan::try_new(Some(vec![source]), &[alias.as_path()]),
            Err(Error::Conflict(_))
        ));
    }

    #[test]
    fn journal_data_descendants_are_protected_before_and_after_directory_creation() {
        use crate::storage::{JournalStorage, Storage};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("study.atj");
        let storage = JournalStorage::try_new(&path).unwrap();
        let data = dir.path().join("study.atj.d");
        let nested = data.join("nested").join("output");
        assert!(matches!(
            OutputPlan::try_new(storage.backing_paths(), &[nested.as_path()]),
            Err(Error::Conflict(_))
        ));
        storage
            .create_study(crate::study::StudyConfig::new("protected"))
            .unwrap();
        let extent = std::fs::read_dir(&data)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        assert!(matches!(
            OutputPlan::try_new(storage.backing_paths(), &[extent.as_path()]),
            Err(Error::Conflict(_))
        ));
        let hard_link = dir.path().join("extent-hard-link");
        std::fs::hard_link(&extent, &hard_link).unwrap();
        assert!(matches!(
            OutputPlan::try_new(storage.backing_paths(), &[hard_link.as_path()]),
            Err(Error::Conflict(_))
        ));
        #[cfg(unix)]
        {
            let alias = dir.path().join("data-alias");
            std::os::unix::fs::symlink(&data, &alias).unwrap();
            let alias_child = alias.join(extent.file_name().unwrap());
            assert!(matches!(
                OutputPlan::try_new(storage.backing_paths(), &[alias_child.as_path()]),
                Err(Error::Conflict(_))
            ));
        }
    }

    #[cfg(unix)]
    #[test]
    fn output_symlink_is_rejected_without_following_target() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source");
        let output = dir.path().join("output");
        std::fs::write(&source, b"source").unwrap();
        std::fs::write(&output, b"keep").unwrap();
        std::os::unix::fs::symlink(&source, dir.path().join("link")).unwrap();
        let link = dir.path().join("link");
        assert!(matches!(
            OutputPlan::try_new(Some(vec![source]), &[link.as_path()]),
            Err(Error::Conflict(_))
        ));
        assert_eq!(std::fs::read(output).unwrap(), b"keep");
    }

    #[test]
    fn destination_collision_is_rejected_before_staging() {
        let dir = tempfile::tempdir().unwrap();
        let first = dir.path().join("first");
        let second = dir.path().join("second");
        assert!(matches!(
            OutputPlan::try_new(Some(Vec::new()), &[first.as_path(), first.as_path()]),
            Err(Error::Conflict(_))
        ));
        OutputPlan::try_new(Some(Vec::new()), &[first.as_path(), second.as_path()])
            .expect("distinct output paths must be accepted");
    }

    #[test]
    fn new_target_does_not_clobber_a_racing_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("result");
        let plan = OutputPlan::try_new(Some(Vec::new()), &[path.as_path()]).unwrap();
        let mut staged = plan.stage(&path).unwrap();
        staged.file_mut().write_all(b"new").unwrap();
        std::fs::write(&path, b"racer").unwrap();
        assert!(matches!(staged.publish(), Err(Error::Conflict(_))));
        assert_eq!(std::fs::read(path).unwrap(), b"racer");
    }

    #[test]
    fn failed_publish_cleans_staged_temporary() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source");
        let path = dir.path().join("result");
        std::fs::write(&source, b"source").unwrap();
        let plan = OutputPlan::try_new(Some(vec![source.clone()]), &[path.as_path()]).unwrap();
        let mut staged = plan.stage(&path).unwrap();
        staged.file_mut().write_all(b"new").unwrap();
        let replacement = dir.path().join("replacement");
        std::fs::write(&replacement, b"replacement").unwrap();
        std::fs::rename(replacement, &source).unwrap();

        assert!(matches!(staged.publish(), Err(Error::Conflict(_))));
        let entries = std::fs::read_dir(dir.path()).unwrap().count();
        assert_eq!(entries, 1, "failed publication must remove its temporary");
    }

    #[cfg(unix)]
    #[test]
    fn existing_destination_permissions_are_retained() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
        publish(Some(Vec::new()), &path, b"new");
        let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o640);
    }

    #[cfg(unix)]
    #[test]
    fn zero_mode_destination_is_retained_without_reopening_after_publish() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
        publish(Some(Vec::new()), &path, b"new");
        let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o000);
    }

    #[cfg(unix)]
    #[test]
    fn destination_permission_change_aborts_without_restoring_old_mode() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();

        let plan = OutputPlan::try_new(Some(Vec::new()), &[path.as_path()]).unwrap();
        let mut staged = plan.stage(&path).unwrap();
        staged.file_mut().write_all(b"new").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();

        assert!(matches!(staged.publish(), Err(Error::Conflict(_))));
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn destination_acl_change_aborts_without_mutating_existing_output() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();
        let original = linux_acl_bytes(&[
            (0x0001, 0o6, 0xffff_ffff),
            (0x0002, 0o4, 65_534),
            (0x0004, 0o6, 0xffff_ffff),
            (0x0010, 0o4, 0xffff_ffff),
            (0x0020, 0o4, 0xffff_ffff),
        ]);
        if !set_linux_xattr(&path, super::access::LINUX_ACCESS_ACL_XATTR, &original) {
            eprintln!("skipping ACL failure-preservation probe: access ACL xattr unsupported");
            return;
        }
        let changed = linux_acl_bytes(&[
            (0x0001, 0o6, 0xffff_ffff),
            (0x0002, 0o4, 65_534),
            (0x0004, 0o6, 0xffff_ffff),
            (0x0010, 0o0, 0xffff_ffff),
            (0x0020, 0o4, 0xffff_ffff),
        ]);
        let plan = OutputPlan::try_new(Some(Vec::new()), &[path.as_path()]).unwrap();
        let mut staged = plan.stage(&path).unwrap();
        staged.file_mut().write_all(b"new").unwrap();
        assert!(set_linux_xattr(
            &path,
            super::access::LINUX_ACCESS_ACL_XATTR,
            &changed
        ));

        assert!(matches!(staged.publish(), Err(Error::Conflict(_))));
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        assert_eq!(
            super::access::capture_linux_acl(&path).unwrap(),
            Some(changed)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_acl_and_changed_group_identity_are_retained() {
        use std::os::unix::fs::MetadataExt;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();

        let current_gid = rustix::process::getgid().as_raw();
        let Some(destination_gid) = rustix::process::getgroups()
            .unwrap()
            .into_iter()
            .map(rustix::process::Gid::as_raw)
            .find(|gid| *gid != current_gid)
        else {
            eprintln!("skipping changed-group ACL probe: no supplementary group");
            return;
        };
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        rustix::fs::fchown(
            &file,
            None,
            Some(rustix::fs::Gid::from_raw(destination_gid)),
        )
        .unwrap();
        drop(file);

        let acl = linux_acl_bytes(&[
            (0x0001, 0o6, 0xffff_ffff),
            (0x0002, 0o4, 65_534),
            (0x0004, 0o0, 0xffff_ffff),
            (0x0010, 0o4, 0xffff_ffff),
            (0x0020, 0o0, 0xffff_ffff),
        ]);
        if !set_linux_xattr(&path, super::access::LINUX_ACCESS_ACL_XATTR, &acl) {
            eprintln!("skipping changed-group ACL probe: access ACL xattr unsupported");
            return;
        }
        let expected_gid = std::fs::metadata(&path).unwrap().gid();
        assert_eq!(expected_gid, destination_gid);
        assert_eq!(
            super::access::capture_linux_acl(&path).unwrap(),
            Some(acl.clone())
        );

        publish(Some(Vec::new()), &path, b"new");

        let metadata = std::fs::metadata(&path).unwrap();
        assert_eq!(metadata.gid(), expected_gid);
        assert_eq!(super::access::capture_linux_acl(&path).unwrap(), Some(acl));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_inherited_default_acl_is_removed_before_staging() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let default_acl = linux_acl_bytes(&[
            (0x0001, 0o7, 0xffff_ffff),
            (0x0002, 0o4, 65_534),
            (0x0004, 0o7, 0xffff_ffff),
            (0x0010, 0o7, 0xffff_ffff),
            (0x0020, 0o4, 0xffff_ffff),
        ]);
        if !set_linux_xattr(dir.path(), "system.posix_acl_default", &default_acl) {
            eprintln!("skipping inherited-ACL probe: default ACL xattr unsupported");
            return;
        }

        let inherited = dir.path().join("inherited");
        std::fs::File::create(&inherited).unwrap();
        assert!(
            super::access::capture_linux_acl(&inherited)
                .unwrap()
                .is_some()
        );
        std::fs::remove_file(inherited).unwrap();

        let path = dir.path().join("result");
        let plan = OutputPlan::try_new(Some(Vec::new()), &[path.as_path()]).unwrap();
        let mut staged = plan.stage(&path).unwrap();
        assert_eq!(
            std::fs::metadata(staged.path())
                .unwrap()
                .permissions()
                .mode()
                & 0o7777,
            0o600
        );
        assert_eq!(
            super::access::capture_linux_acl(staged.path()).unwrap(),
            None
        );
        staged.file_mut().write_all(b"new").unwrap();
        staged.publish().unwrap();
        assert_eq!(super::access::capture_linux_acl(&path).unwrap(), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_extended_acl_is_retained() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();
        let acl = vec![exacl::AclEntry::allow_user("root", exacl::Perm::READ, None)];
        exacl::setfacl(&[path.as_path()], &acl, None).unwrap();

        let mut expected = exacl::getfacl(&path, None).unwrap();
        expected.sort();
        publish(Some(Vec::new()), &path, b"new");

        let mut actual = exacl::getfacl(&path, None).unwrap();
        actual.sort();
        assert_eq!(actual, expected);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_inherited_acl_is_removed_before_staging() {
        let dir = tempfile::tempdir().unwrap();
        let inherited_acl = vec![exacl::AclEntry::allow_user(
            "root",
            exacl::Perm::READ,
            exacl::Flag::FILE_INHERIT | exacl::Flag::DIRECTORY_INHERIT,
        )];
        exacl::setfacl(&[dir.path()], &inherited_acl, None).unwrap();

        let inherited = dir.path().join("inherited");
        std::fs::File::create(&inherited).unwrap();
        assert_ne!(
            exacl::getfacl(&inherited, None).unwrap(),
            [] as [exacl::AclEntry; 0]
        );
        std::fs::remove_file(inherited).unwrap();

        let path = dir.path().join("result");
        let plan = OutputPlan::try_new(Some(Vec::new()), &[path.as_path()]).unwrap();
        let staged = plan.stage(&path).unwrap();
        assert_eq!(
            exacl::getfacl(staged.path(), None).unwrap(),
            [] as [exacl::AclEntry; 0]
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_new_target_has_a_protected_owner_only_dacl() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("result");
        let plan = OutputPlan::try_new(Some(Vec::new()), &[path.as_path()]).unwrap();
        let mut staged = plan.stage(&path).unwrap();
        let dacl = super::access::windows_file_dacl(&*staged.file_mut())
            .unwrap()
            .unwrap();
        assert!(dacl.starts_with("D:P"));
        assert_eq!(dacl.matches('(').count(), 1);
    }

    #[cfg(windows)]
    #[test]
    fn windows_existing_access_descriptor_is_retained() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("result");
        std::fs::write(&path, b"old").unwrap();
        let source = std::fs::File::open(&path).unwrap();
        let expected = super::access::windows_file_access_descriptor(&source).unwrap();
        drop(source);

        publish(Some(Vec::new()), &path, b"new");

        let output = std::fs::File::open(&path).unwrap();
        let actual = super::access::windows_file_access_descriptor(&output).unwrap();
        assert_eq!(actual, expected);
    }
}
