//! The tab under real keys and clicks, in the Firefox that is installed.

use rig_harness::rig_core::Model;
use rig_harness_test_support::{calls, reply};
use tokio::runtime::Runtime;

use super::*;

/// The tab on a runtime of its own, so that it can end while the session and
/// the links go on, as when Rig is updated.
pub(super) fn open(home: &Path, node: &PairedNode, reach: &Reach) -> (Runtime, Tab) {
    let web = need(Runtime::new().ok(), "no runtime");
    let (node, reach) = (node.clone(), reach.clone());
    let tab = Tab::open(
        home.to_owned(),
        node,
        reach,
        web.handle(),
        Choice::default(),
    );
    (web, need(tab.ok(), "no tab"))
}

/// `web/hands.js` says what it does, and asks for what only Rig can do.
#[test]
#[ignore = "needs Node.js, Firefox, an X server and python3-xlib"]
#[allow(
    clippy::disallowed_methods,
    reason = "a test starts a program that no session owns"
)]
fn the_tab_works_under_the_hands_of_a_person() {
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let home = dir.path().join("node");
    // More than is asked, as a message that gets no answer leaves the conversation.
    let work = calls("same", "act", json!({"how": "work"}));
    let answers = ["finished"].into_iter().chain(["and more"; 60]);
    let model = Model::from_stream_turns([work].into_iter().chain(answers.map(reply)));
    let runs = Runs::default();
    let store = MemoryStore::default();
    let mut running = Running::start(&store, &model, &runs);
    let node = running.runtime.block_on(PairedNode::open(&home, "test"));
    let node = need(node.ok(), "no node");
    let client = running.called(&node.id());
    let reach = Reach::new(node.clone(), client, running.runtime.handle().clone());
    let (web, tab) = open(&home, &node, &reach);
    let mut web = Some(web);
    let mut seat = Seat {
        store,
        node: node.clone(),
        running,
        tab,
        dir,
    };
    let page = home.join("page");
    assert!(fs::create_dir(&page).is_ok());
    let (_, file) = seat.code();

    let child = Command::new("node")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/web/hands.js"))
        .args([&file, &page])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn();
    let mut child = need(child.ok(), "no Node.js");
    let output = BufReader::new(need(child.stdout.take(), "no output"));
    let (send, lines) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in output.lines().map_while(Result::ok) {
            let _ = send.send(line);
        }
    });
    let began = Instant::now();
    let status = loop {
        seat.running.app.update();
        while let Ok(line) = lines.try_recv() {
            let done = match line.as_str() {
                "more" => json!(seat.code().1),
                "built-in" => {
                    assert!(seat.tab.built_in().is_ok());
                    json!(seat.code().1)
                }
                "down" => {
                    if let Some(web) = web.take() {
                        web.shutdown_timeout(Duration::from_secs(2));
                    }
                    Value::Null
                }
                "up" => {
                    let (runtime, tab) = open(&home, &node, &reach);
                    web = Some(runtime);
                    seat.tab = tab;
                    Value::Null
                }
                "long" | "longer" => {
                    seat.running.fill(if line == "long" { 500 } else { 1500 });
                    Value::Null
                }
                _ => {
                    println!("{line}");
                    continue;
                }
            };
            let input = child.stdin.as_mut();
            assert!(input.is_some_and(|input| writeln!(input, "{done}").is_ok()));
        }
        if let Ok(Some(status)) = child.try_wait() {
            break status;
        }
        if began.elapsed() > Duration::from_secs(900) {
            let _ = child.kill();
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    for line in lines.try_iter() {
        println!("{line}");
    }
    assert!(status.success());
}
