use std::os::unix::fs::PermissionsExt;

use super::*;

#[test]
fn compiler_mounts_dev_null_as_a_device() {
    let command = compiler_command(
        Path::new("/usr/bin/bwrap"),
        Path::new("/host/toolchain"),
        Path::new("/host/work"),
    );
    assert_eq!(command.get_program(), "/usr/bin/bwrap");
    let args = command.get_args().collect::<Vec<_>>();
    let bind = ["--dev-bind", "/dev/null", "/dev/null"];
    assert!(args.windows(3).any(|window| window == bind), "{args:?}");
    let sysroot = ["--sysroot", "/toolchain"];
    assert!(args.windows(2).any(|window| window == sysroot), "{args:?}");
    let ro_bind = ["--ro-bind", "/dev/null", "/dev/null"];
    assert!(!args.windows(3).any(|window| window == ro_bind), "{args:?}");
}

#[test]
fn bwrap_lookup_enforces_trust_and_retries_unlaunchable_candidates() {
    let root = rig_harness_test_support::scratch_dir("rust-codemode-bwrap");
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(root.clone());

    let uid = fs::metadata(&root).map(|meta| meta.uid()).unwrap_or(0);
    assert!(fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).is_ok());
    let trusted_dir = root.join("bin");
    let writable_dir = root.join("delegated");
    let link_dir = root.join("link-bin");
    assert!(fs::create_dir(&trusted_dir).is_ok());
    assert!(fs::set_permissions(&trusted_dir, fs::Permissions::from_mode(0o755)).is_ok());
    assert!(fs::create_dir(&writable_dir).is_ok());
    assert!(fs::set_permissions(&writable_dir, fs::Permissions::from_mode(0o775)).is_ok());
    assert!(std::os::unix::fs::symlink(&trusted_dir, &link_dir).is_ok());

    let missing = trusted_dir.join("missing");
    let non_exec = trusted_dir.join("non-exec");
    let world_writable = trusted_dir.join("world-writable");
    let delegated_exec = writable_dir.join("bwrap");
    let first_exec = trusted_dir.join("first-exec");
    let second_exec = trusted_dir.join("second-exec");
    let symlinked_exec = link_dir.join("second-exec");
    let inner_link = writable_dir.join("inner-link");
    let via_writable = trusted_dir.join("via-writable");
    for (file, mode) in [
        (&non_exec, 0o600),
        (&world_writable, 0o777),
        (&delegated_exec, 0o755),
        (&first_exec, 0o755),
        (&second_exec, 0o755),
    ] {
        assert!(fs::write(file, b"").is_ok());
        assert!(fs::set_permissions(file, fs::Permissions::from_mode(mode)).is_ok());
    }
    assert!(std::os::unix::fs::symlink(&second_exec, &inner_link).is_ok());
    assert!(std::os::unix::fs::symlink(&inner_link, &via_writable).is_ok());
    // Linux lookup fails `first-exec/../second-exec` with ENOTDIR; the
    // resolver must not pop past the file and pick another trusted one.
    let through_file = trusted_dir.join("through-file");
    assert!(std::os::unix::fs::symlink("first-exec/../second-exec", &through_file).is_ok());
    assert_eq!(
        resolve_trusted_executable_under(&through_file, &root, uid),
        None
    );
    // Likewise a trailing slash after a regular file: `first-exec/` is ENOTDIR.
    let slashed = trusted_dir.join("slashed");
    assert!(std::os::unix::fs::symlink("first-exec/", &slashed).is_ok());
    assert_eq!(resolve_trusted_executable_under(&slashed, &root, uid), None);

    assert_eq!(resolve_trusted_executable_under(&missing, &root, uid), None);
    assert_eq!(
        resolve_trusted_executable_under(&non_exec, &root, uid),
        None
    );
    assert_eq!(
        resolve_trusted_executable_under(&world_writable, &root, uid),
        None
    );
    assert_eq!(
        resolve_trusted_executable_under(&delegated_exec, &root, uid),
        None
    );
    assert_eq!(
        resolve_trusted_executable_under(&via_writable, &root, uid),
        None
    );
    assert_eq!(
        resolve_trusted_executable_under(&first_exec, &root, uid),
        Some(first_exec.clone())
    );
    assert_eq!(
        resolve_trusted_executable_under(&symlinked_exec, &root, uid),
        Some(second_exec.clone())
    );
    assert_eq!(
        resolve_trusted_executable_under(&first_exec, &root, uid.wrapping_add(1)),
        None
    );

    let missing_s = missing.to_string_lossy().into_owned();
    let non_exec_s = non_exec.to_string_lossy().into_owned();
    let writable_s = world_writable.to_string_lossy().into_owned();
    let delegated_s = delegated_exec.to_string_lossy().into_owned();
    let via_writable_s = via_writable.to_string_lossy().into_owned();
    let first_s = first_exec.to_string_lossy().into_owned();
    let symlinked_s = symlinked_exec.to_string_lossy().into_owned();
    let candidates = [
        missing_s.as_str(),
        non_exec_s.as_str(),
        writable_s.as_str(),
        delegated_s.as_str(),
        via_writable_s.as_str(),
        first_s.as_str(),
        symlinked_s.as_str(),
    ];

    // First trusted candidate fails with PermissionDenied (e.g. noexec mount);
    // the second trusted candidate must be tried via its validated resolved path.
    let mut tried = Vec::new();
    let outcome = run_with_bwrap_candidates(
        &candidates,
        |path| resolve_trusted_executable_under(path, &root, uid),
        |path| {
            tried.push(path.to_path_buf());
            if path == first_exec {
                Err(RunError::Io(io::Error::from(
                    io::ErrorKind::PermissionDenied,
                )))
            } else {
                Ok(true)
            }
        },
    );
    assert!(matches!(outcome, Ok(true)));
    assert_eq!(tried, vec![first_exec.clone(), second_exec.clone()]);

    // First trusted candidate disappears with NotFound; fallback reaches the second.
    let mut tried_not_found = Vec::new();
    let recovered = run_with_bwrap_candidates(
        &[first_s.as_str(), symlinked_s.as_str()],
        |path| resolve_trusted_executable_under(path, &root, uid),
        |path| {
            tried_not_found.push(path.to_path_buf());
            if path == first_exec {
                Err(RunError::Io(io::Error::from(io::ErrorKind::NotFound)))
            } else {
                Ok(true)
            }
        },
    );
    assert!(matches!(recovered, Ok(true)));
    assert_eq!(tried_not_found, vec![first_exec, second_exec]);

    // When no candidate can launch, preserve PermissionDenied rather than
    // silently swallowing the reason, and return MissingSandbox when none exist.
    let denied = run_with_bwrap_candidates(
        &[first_s.as_str()],
        |path| resolve_trusted_executable_under(path, &root, uid),
        |_| {
            Err(RunError::Io(io::Error::from(
                io::ErrorKind::PermissionDenied,
            )))
        },
    );
    assert!(matches!(
        denied,
        Err(RunError::Io(ref err)) if err.kind() == io::ErrorKind::PermissionDenied
    ));

    let none = run_with_bwrap_candidates(
        &[
            missing_s.as_str(),
            non_exec_s.as_str(),
            writable_s.as_str(),
            delegated_s.as_str(),
            via_writable_s.as_str(),
        ],
        |path| resolve_trusted_executable_under(path, &root, uid),
        |_| Ok(true),
    );
    assert!(matches!(none, Err(RunError::MissingSandbox)));
}

#[test]
fn compiler_limits_never_raise_inherited_limits() {
    let cap = 16;
    let got = [
        (4, 8),
        (8, 24),
        (20, 24),
        (libc::RLIM_INFINITY, libc::RLIM_INFINITY),
    ]
    .map(|(soft, hard)| {
        let limit = clamp_rlimit(
            libc::rlimit {
                rlim_cur: soft,
                rlim_max: hard,
            },
            cap,
        );
        (limit.rlim_cur, limit.rlim_max)
    });
    assert_eq!(got, [(4, 8), (8, 16), (16, 16), (16, 16)]);
}

#[test]
fn stale_cleanup_continues_after_an_entry_disappears() {
    let root = rig_harness_test_support::scratch_dir("rust-codemode-reap");
    let orphan = root.join(format!("{}-0", i32::MAX));
    assert!(fs::create_dir(&orphan).is_ok());
    let entries = fs::read_dir(&root);
    assert!(
        entries.is_ok(),
        "could not read {}: {entries:?}",
        root.display()
    );
    let entries = std::iter::once(Err(io::Error::from(io::ErrorKind::NotFound)))
        .chain(entries.into_iter().flatten());
    reap_stale(entries);
    assert!(
        !orphan.exists(),
        "cleanup stopped before reaching the orphan"
    );
    assert!(fs::remove_dir(&root).is_ok());
}
