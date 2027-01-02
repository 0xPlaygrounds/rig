//! Putting the fox on the screen.
//!
//! Only a program's first thread may show a window on a Mac, and Rig's is busy with its own, or
//! has none to show. So a small script of the system's `osascript` shows it, for as long as Rig
//! runs and its folder is there.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use rig_harness::rig_tools::process::Process;

use crate::computer::release;
use crate::fox::{MARGIN, Mood, SCALE, SIDE, picture};
use crate::screen::text;

const SCRIPT: &str = include_str!("sign.js");

/// The fox on the person's screen, until it is dropped. Clicks go through it.
pub struct Sign {
    dir: PathBuf,
    mood: Option<Mood>,
}

impl Sign {
    /// Has it appear on the screen `on` with its first mood, keeping its pictures in `dir`.
    pub fn appear(dir: &Path, on: u32) -> Result<Self, String> {
        // Of its own, as the one of another screen ends once its folder is gone.
        let dir = dir.join(format!("fox-{on}"));
        fs::create_dir(&dir).map_err(text)?;
        for mood in Mood::ALL {
            let file = png(&picture(mood))?;
            fs::write(dir.join(format!("{mood:?}.png")), file).map_err(text)?;
        }
        let mut sign = Self { dir, mood: None };
        sign.show(Mood::Looking);
        let mut command = Command::new("/usr/bin/osascript");
        command
            .args(["-l", "JavaScript", "-e", SCRIPT])
            .arg(&sign.dir)
            .arg(std::process::id().to_string())
            .arg((SIDE / SCALE).to_string())
            .arg(MARGIN.to_string())
            .arg(on.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        // It outlives the call that starts it, and ends by itself.
        release(Process::start_with_stdio(command).map_err(text)?);
        Ok(sign)
    }

    pub fn show(&mut self, mood: Mood) {
        if self.mood == Some(mood) {
            return;
        }
        // Whole at once, for the script never to read half a word.
        let new = self.dir.join("mood.new");
        if fs::write(&new, format!("{mood:?}")).is_ok()
            && fs::rename(&new, self.dir.join("mood")).is_ok()
        {
            self.mood = Some(mood);
        }
    }
}

impl Drop for Sign {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.dir).ok();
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
