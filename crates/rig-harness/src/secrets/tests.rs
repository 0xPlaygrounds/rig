use super::*;

#[test]
#[allow(clippy::disallowed_methods)]
fn non_empty_secrets_mark_linux_process_non_dumpable() {
    let empty = BTreeMap::from([(secret_variable("empty"), String::new())]);
    lock_dumpable_if_non_empty(&empty);

    let present = BTreeMap::from([(secret_variable("linear"), "secret_val".to_owned())]);
    lock_dumpable_if_non_empty(&present);

    // SAFETY: `PR_GET_DUMPABLE` takes no pointers and queries the current
    // dumpable flag of this process.
    let dumpable = unsafe { libc::prctl(libc::PR_GET_DUMPABLE, 0, 0, 0, 0) };
    assert_eq!(dumpable, 0);

    // SAFETY: `geteuid` and `getpid` read process credentials/pid without pointers.
    let (euid, ppid) = unsafe { (libc::geteuid(), std::process::id()) };
    if euid != 0 {
        let status = std::process::Command::new("sh")
            .args(["-c", &format!("cat /proc/{ppid}/environ >/dev/null 2>&1")])
            .status();
        assert!(status.is_ok_and(|s| !s.success()));
    }

    // Restore dumpable flag so sibling tests in the same binary keep normal behavior.
    // SAFETY: `PR_SET_DUMPABLE` with value `1` restores default dumpability.
    unsafe {
        libc::prctl(libc::PR_SET_DUMPABLE, 1, 0, 0, 0);
    }
}
