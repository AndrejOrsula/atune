# Release verification

Release checks should verify the exact artifacts users will install. Build from
a clean source revision, record the source revision and artifact hashes, and
test those artifacts outside the source checkout.

## Verify packages

- Build each crate, wheel, and source archive for its supported targets.
- Install each artifact in a clean environment with its declared runtime
  dependencies. Confirm imports, a small study, and the documented examples.
- Run platform-specific checks on the native target. A cross-compile does not
  verify installation or runtime behavior on that platform.
- Check dependency advisories against the lockfiles used to build the artifacts.
- Keep build logs, test results, and artifact hashes together so a report can
  be traced to the tested files.

## Verify a documentation deployment

Build the site with strict warnings, then check the built pages and links. Test
interactive examples in a browser and confirm that the deployed site serves the
same build that was reviewed. Keep the previous site version available until
the new deployment has been checked.

For contribution checks and the commands used by this repository, see
[Contributing](contributing.md). Public compatibility promises are described
in [Versioning and stability](versioning-and-stability.md).
