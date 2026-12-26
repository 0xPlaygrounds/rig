//! The launcher and the agent it built, from Terminal.app.

use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use super::super::agent::{camera, fox, keep, run};
use super::super::fox::boxed;
use super::super::until;
use super::panel::{PAUSE, Work, in_front};
use super::within;
use crate::screen::lock;
use crate::system::Host;
use crate::system::windows::{Info, all};

fn rigs() -> Option<Info> {
    all()
        .into_iter()
        .find(|window| format!("{window:?}").contains("title: \"rig\""))
}

fn long<T>(what: &str, secs: u64, mut found: impl FnMut() -> Option<T>) -> T {
    let begun = Instant::now();
    loop {
        if let Some(found) = found() {
            println!("{what}: after {:.1?}", begun.elapsed());
            return found;
        }
        if begun.elapsed() > Duration::from_secs(secs) {
            keep("69-in-vain.png", &camera(&Host));
            println!("in front {}; windows {:?}", in_front(), all());
        }
        assert!(
            begun.elapsed() < Duration::from_secs(secs),
            "waited in vain for {what}"
        );
        thread::sleep(Duration::from_millis(250));
    }
}

#[test]
fn the_real_rig() {
    let Some(real) = std::env::var_os("REAL").map(PathBuf::from) else {
        return;
    };
    let Some(work) = Work::begin("real") else {
        return;
    };
    let requests = || fs::read_to_string(real.join("requests")).unwrap_or_default();
    let shot = |name: &str| keep(name, &camera(&Host));
    let start = real.join("start.command");
    let line = format!(
        "#!/bin/bash\n. {0}/env\ncd {0}/project\n{0}/rig\necho \"ended $?\" >{0}/ended\nstty -a >{0}/stty\necho back in the shell\n",
        real.display()
    );
    assert!(fs::write(&start, line).is_ok());
    run(&Host, "/bin/chmod", &["+x", &start.to_string_lossy()]);
    run(
        &Host,
        "/usr/bin/open",
        &["-a", "Terminal", &start.to_string_lossy()],
    );
    let first = long("Rig's window", 90, rigs);
    println!("{first:?}");
    long("Rig in front", 20, || {
        (!["TextEdit", "Terminal"].contains(&in_front().as_str())).then_some(())
    });
    println!("in front: {}", in_front());
    assert_eq!(in_front(), "rig");
    let at = long("the fox", 60, || fox(&camera(&Host)));
    thread::sleep(Duration::from_secs(2));
    shot("61-real-window.png");

    // Typed to whoever is on screen, which is 33.
    work.types("hello from the keyboard");
    thread::sleep(PAUSE);
    shot("62-typed.png");
    work.presses("Return");
    long("the first request", 30, || {
        requests().contains("hello from the keyboard").then_some(())
    });
    thread::sleep(Duration::from_secs(3));
    shot("63-answered.png");

    // A long answer, scrolled.
    work.types("a long one");
    work.presses("Return");
    long("the second request", 30, || {
        requests().contains("a long one").then_some(())
    });
    thread::sleep(Duration::from_secs(5));
    let middle = within(
        first.frame,
        first.frame.size.width / 2.0,
        first.frame.size.height / 3.0,
    );
    shot("64-long.png");
    assert_eq!(lock(&work.input).scroll(middle, -12), Ok(()));
    thread::sleep(PAUSE * 3);
    shot("65-scrolled.png");
    assert_eq!(lock(&work.input).scroll(middle, 40), Ok(()));

    // Written to the fox over the editor.
    run(&Host, "/usr/bin/open", &["-a", "TextEdit"]);
    until("the editor in front", || {
        (in_front() == "TextEdit").then_some(())
    });
    work.click(at);
    long("her line", 10, || boxed(&camera(&Host)).then_some(()));
    work.types("read my note");
    thread::sleep(PAUSE);
    shot("66-her-line.png");
    work.presses("Return");
    long("her request", 30, || {
        requests().contains("read my note").then_some(())
    });
    long("her answer", 15, || boxed(&camera(&Host)).then_some(()));
    thread::sleep(Duration::from_secs(1));
    shot("67-her-answer.png");
    work.types("theirs");
    work.saves("theirs");

    // Reloaded.
    let old = rigs().map(|window| window.pid);
    work.click(within(first.frame, first.frame.size.width / 2.0, 12.0));
    until("Rig in front", || (in_front() != "TextEdit").then_some(()));
    work.types("/reload");
    thread::sleep(PAUSE);
    work.presses("Return");
    let next = long("the next window", 400, || {
        rigs().filter(|window| Some(window.pid) != old)
    });
    println!("{old:?} became {}", next.pid);
    long("the fox again", 60, || fox(&camera(&Host)));
    thread::sleep(Duration::from_secs(3));
    println!("in front after the reload: {}", in_front());
    shot("68-reloaded.png");
    assert_eq!(in_front(), "rig");
    if ["TextEdit", "Terminal"].contains(&in_front().as_str()) {
        println!("NOT IN FRONT after the reload");
        work.click(within(next.frame, next.frame.size.width / 2.0, 12.0));
    }
    work.types("after the reload");
    work.presses("Return");
    long("a request after it", 30, || {
        requests().contains("after the reload").then_some(())
    });

    // And back.
    work.presses("cmd+q");
    long("the launcher's end", 30, || {
        fs::read_to_string(real.join("ended")).ok()
    })
    .lines()
    .for_each(|line| println!("{line}"));
    thread::sleep(Duration::from_secs(1));
    println!("in front at the end: {}", in_front());
    println!(
        "stty: {}",
        fs::read_to_string(real.join("stty")).unwrap_or_default()
    );
    shot("70-back.png");
    assert!(rigs().is_none() && fox(&camera(&Host)).is_none());
    assert_eq!(in_front(), "Terminal");
    run(&Host, "/bin/sh", &["-c", "killall Terminal || true"]);
    work.ends();
}
