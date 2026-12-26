//! Putting the fox on the screen, and hearing what the person does to her.
//!
//! Only a program's first thread may show a window on a Mac, and Rig's is busy with its own, or
//! has none to show. So a small script of the system's `osascript` shows her, for as long as Rig
//! writes to it. The line is a text field of the system's own.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::Duration;

use rig_harness::rig_tools::process::Process;
use serde_json::json;

use crate::computer::release;
use crate::face::Event;
use crate::fox::{Beside, HEAD_AT, Look, MARGIN, Mood, SCALE, SIDE, picture};
use crate::screen::text;

const SCRIPT: &str = include_str!("sign.js");

/// The fox on the person's screen, until it is dropped.
pub struct Sign {
    script: ChildStdin,
    /// The number of each look that shows.
    shown: Receiver<u64>,
    count: u64,
}

impl Sign {
    /// Starts the script, keeping her pictures in `dir`. `tell` is told what the person does, and
    /// when the script ends.
    pub fn appear(dir: &Path, tell: Sender<Event>) -> Result<Self, String> {
        for mood in Mood::ALL {
            let file = png(&picture(mood))?;
            fs::write(dir.join(format!("{mood:?}.png")), file).map_err(text)?;
        }
        let mut command = Command::new("/usr/bin/osascript");
        command
            .args(["-l", "JavaScript", "-e", SCRIPT])
            .arg(dir)
            .args([SIDE / SCALE, MARGIN].map(|side| side.to_string()))
            .args(HEAD_AT.map(|side| side.to_string()))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut process = Process::start_with_stdio(command).map_err(text)?;
        let ends = process.take_stdin().zip(process.take_stdout());
        // It ends by itself, once there is no more to read.
        release(process);
        let (script, said) = ends.ok_or("the script cannot be spoken to")?;
        let (show, shown) = channel();
        thread::Builder::new()
            .name("fox-screen".to_owned())
            .spawn(move || {
                for line in BufReader::new(said).lines().map_while(Result::ok) {
                    if let Some(count) = line.strip_prefix("shown ") {
                        show.send(count.parse().unwrap_or_default()).ok();
                    } else if line == "called" {
                        tell.send(Event::Called).ok();
                    } else if let Ok(wrote) = serde_json::from_str(&line) {
                        tell.send(Event::Wrote(wrote)).ok();
                    }
                }
                tell.send(Event::Over).ok();
            })
            .map_err(text)?;
        Ok(Self {
            script,
            shown,
            count: 0,
        })
    }

    /// Shows her as `look`. When this returns it shows, and if the line closed, whatever had the
    /// keys before has them again.
    pub fn show(&mut self, look: &Look) {
        self.count += 1;
        let said = match &look.beside {
            Beside::Said(said) => said,
            _ => "",
        };
        let look = json!({
            "count": self.count,
            "mood": format!("{:?}", look.mood),
            "hears": look.hears,
            "number": look.number.map(|number| number.to_string()).unwrap_or_default(),
            "line": look.beside == Beside::Line,
            "said": said,
        });
        if writeln!(self.script, "{look}").is_err() {
            return;
        }
        while let Ok(count) = self.shown.recv_timeout(Duration::from_secs(2)) {
            if count == self.count {
                return;
            }
        }
    }
}

/// The fox as a file, its colours no longer multiplied by its alpha.
fn png(pixels: &[u8]) -> Result<Vec<u8>, String> {
    let rgba = pixels.as_chunks::<4>().0.iter().flat_map(|pixel| {
        let [blue, green, red, alpha] = pixel.map(u32::from);
        let whole = |part: u32| (part * 255 / alpha.max(1)).min(255) as u8;
        [whole(red), whole(green), whole(blue), alpha as u8]
    });
    let rgba: Vec<u8> = rgba.collect();
    let mut file = Vec::new();
    let mut encoder = png::Encoder::new(&mut file, SIDE as u32, SIDE as u32);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::AbsoluteColorimetric);
    let mut writer = encoder.write_header().map_err(text)?;
    writer.write_image_data(&rgba).map_err(text)?;
    writer.finish().map_err(text)?;
    Ok(file)
}
