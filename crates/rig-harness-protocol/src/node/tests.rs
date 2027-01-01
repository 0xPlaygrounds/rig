use super::*;

#[test]
fn each_side_hears_what_the_other_says() -> Result<()> {
    let (here, there) = UnixStream::pair()?;
    let (mut here, mut there) = (Line::new(here)?, Line::new(there)?);
    for (_, kind) in KINDS {
        here.say(kind, "one\ntwo ż")?;
        let heard = there.hear()?;
        if heard != (kind, "one\ntwo ż".to_owned()) {
            return Err(Error::other(format!("{heard:?}")));
        }
    }
    let long = "x".repeat(LONGEST + 1);
    if here.say(Kind::Say, &long).is_ok() {
        return Err(Error::other("it took too much"));
    }
    drop(here);
    if there.hear().is_ok() {
        return Err(Error::other("nobody said that"));
    }
    Ok(())
}
