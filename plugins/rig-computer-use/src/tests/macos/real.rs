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
    thread::sleep(Duration::from_secs(5));
    println!("in front: {}", in_front());
    if in_front() == "Terminal" {
        println!("NOT IN FRONT at the start");
        work.click(within(first.frame, first.frame.size.width / 2.0, 12.0));
        thread::sleep(PAUSE);
    }
    println!("in front: {}", in_front());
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

/// Whether Rig comes to the front from Terminal, by what its file is called.
#[test]
fn compared_names() {
    let Some(real) = std::env::var_os("REAL").map(PathBuf::from) else {
        return;
    };
    let Some(work) = Work::begin("names") else {
        return;
    };
    let sh = |line: &str| drop(run(&Host, "/bin/sh", &["-c", line]));
    for round in 0..32 {
        let (plain, fresh) = (round % 2 == 0, round / 2 % 2 == 0);
        if fresh {
            sh("killall Terminal || true");
            thread::sleep(Duration::from_secs(1));
        }
        run(&Host, "/usr/bin/open", &["-a", "TextEdit"]);
        until("the editor in front", || {
            (in_front() == "TextEdit").then_some(())
        });
        let start = real.join("names.command");
        let line = format!(
            "#!/bin/bash\n. {0}/env\n{1}cd {0}/project\n{0}/rig\n",
            real.display(),
            if plain {
                "export RIG_SLOT_PLAIN=1\n"
            } else {
                ""
            }
        );
        assert!(fs::write(&start, line).is_ok());
        run(&Host, "/bin/chmod", &["+x", &start.to_string_lossy()]);
        run(
            &Host,
            "/usr/bin/open",
            &["-a", "Terminal", &start.to_string_lossy()],
        );
        let began = Instant::now();
        let mut seen: Vec<(u128, String)> = Vec::new();
        let mut shown = None;
        while shown.is_none_or(|at: Instant| at.elapsed() < Duration::from_secs(5))
            && began.elapsed() < Duration::from_secs(60)
        {
            if shown.is_none() && rigs().is_some() {
                shown = Some(Instant::now());
                seen.push((began.elapsed().as_millis(), "WINDOW".into()));
            }
            let front = in_front();
            if seen
                .iter()
                .rev()
                .find(|(_, name)| name != "WINDOW")
                .is_none_or(|(_, name)| *name != front)
            {
                seen.push((began.elapsed().as_millis(), front));
            }
            thread::sleep(Duration::from_millis(30));
        }
        let last = in_front();
        println!(
            "NAMES {round} plain={plain} fresh={fresh} front={} {last:?} {seen:?}",
            !["Terminal", "TextEdit"].contains(&last.as_str())
        );
        if let Some(window) = rigs() {
            sh(&format!("kill -TERM {} || true", window.pid));
            long("its end", 20, || rigs().is_none().then_some(()));
        }
        thread::sleep(Duration::from_secs(1));
    }
    work.ends();
}
