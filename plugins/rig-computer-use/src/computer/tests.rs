use super::*;

#[test]
fn giving_back_the_computer_releases_it_even_with_an_inherited_descriptor() {
    let dir = rig_harness_test_support::scratch_dir("computer-lock");
    let owner = lock_out(&dir).ok().flatten();
    let inherited = owner.as_ref().and_then(|lock| lock.0.try_clone().ok());
    assert!(inherited.is_some());
    assert!(matches!(lock_out(&dir), Ok(None)));
    drop(owner);
    assert!(matches!(lock_out(&dir), Ok(Some(_))));
    drop(inherited);
    fs::remove_dir_all(dir).ok();
}
