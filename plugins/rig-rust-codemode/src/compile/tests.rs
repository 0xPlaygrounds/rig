use super::*;

#[test]
fn compiler_mounts_dev_null_as_a_device() {
    let command = compiler_command(Path::new("/host/toolchain"), Path::new("/host/work"));
    let args = command.get_args().collect::<Vec<_>>();
    let bind = ["--dev-bind", "/dev/null", "/dev/null"];
    assert!(args.windows(3).any(|window| window == bind), "{args:?}");
    let sysroot = ["--sysroot", "/toolchain"];
    assert!(args.windows(2).any(|window| window == sysroot), "{args:?}");
    let ro_bind = ["--ro-bind", "/dev/null", "/dev/null"];
    assert!(!args.windows(3).any(|window| window == ro_bind), "{args:?}");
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
