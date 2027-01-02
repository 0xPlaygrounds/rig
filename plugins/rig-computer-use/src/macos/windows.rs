//! The windows on the person's Mac, wherever they are, and bringing one to the front.

use std::thread;
use std::time::{Duration, Instant};

use objc2_core_foundation::{
    CFArray, CFBoolean, CFDictionary, CFNumber, CFRetained, CFString, CFType, CGPoint, CGRect,
    CGSize,
};
use objc2_core_graphics::{CGWindowListCopyWindowInfo, CGWindowListOption};

use super::element::Element;
use super::monitors;
use crate::desk::{Monitor, Window};

pub struct Windows;

/// What the window server knows of a window.
#[derive(Debug, Clone)]
pub struct Info {
    pub id: u64,
    pub pid: i32,
    app: String,
    title: String,
    /// Its place and size, in points.
    pub frame: CGRect,
    shown: bool,
}

/// All that a person would call a window, in no order to rely on.
pub fn all() -> Vec<Info> {
    list(CGWindowListOption::OptionAll)
}

fn list(which: CGWindowListOption) -> Vec<Info> {
    let which = which | CGWindowListOption::ExcludeDesktopElements;
    let Some(list) = CGWindowListCopyWindowInfo(which, 0) else {
        return Vec::new();
    };
    // SAFETY: it is documented to hold dictionaries with strings for keys.
    let list =
        unsafe { CFRetained::cast_unchecked::<CFArray<CFDictionary<CFString, CFType>>>(list) };
    let known = list.iter().filter_map(|window| info(&window));
    // One that is on another space or minimized is not shown. Neither are the many without a title
    // that programs keep for themselves.
    known
        .filter(|window| window.shown || !window.title.is_empty())
        .collect()
}

fn info(window: &CFDictionary<CFString, CFType>) -> Option<Info> {
    let get = |name| window.get(&CFString::from_static_str(name));
    let number = |name| get(name)?.downcast::<CFNumber>().ok()?.as_f64();
    let text = |name| Some(get(name)?.downcast::<CFString>().ok()?.to_string());
    if number("kCGWindowLayer")? != 0.0 || number("kCGWindowAlpha")? == 0.0 {
        return None;
    }
    let bounds = get("kCGWindowBounds")?.downcast::<CFDictionary>().ok()?;
    // SAFETY: it is documented to hold numbers by their names.
    let bounds = unsafe { CFRetained::cast_unchecked::<CFDictionary<CFString, CFNumber>>(bounds) };
    let side = |name| bounds.get(&CFString::from_static_str(name))?.as_f64();
    let frame = CGRect {
        origin: CGPoint::new(side("X")?, side("Y")?),
        size: CGSize::new(side("Width")?, side("Height")?),
    };
    if frame.size.width < 40.0 || frame.size.height < 40.0 {
        return None;
    }
    let shown = get("kCGWindowIsOnscreen").and_then(|shown| shown.downcast::<CFBoolean>().ok());
    Some(Info {
        id: number("kCGWindowNumber")? as u64,
        pid: number("kCGWindowOwnerPID")? as i32,
        app: text("kCGWindowOwnerName").unwrap_or_default(),
        title: text("kCGWindowName").unwrap_or_default(),
        frame,
        shown: shown.is_some_and(|shown| shown.as_bool()),
    })
}

/// The window keys go to: the first of the program in front.
pub fn in_front() -> Option<u64> {
    // Only those on the screen are listed from front to back.
    let windows = list(CGWindowListOption::OptionOnScreenOnly);
    let mut shown = windows.iter();
    let found = match Element::in_front().and_then(|front| front.pid()) {
        Some(pid) => shown.find(|window| window.pid == pid),
        None => shown.next(),
    };
    found.map(|window| window.id)
}

impl Windows {
    /// The screens there are now.
    pub fn monitors(&mut self) -> Result<Vec<Monitor>, String> {
        monitors()
    }

    pub fn list(&mut self) -> Result<Vec<Window>, String> {
        let monitors = monitors()?;
        let on = |CGRect { origin, size }: CGRect| {
            let middle = [origin.x + size.width / 2.0, origin.y + size.height / 2.0];
            let has = |it: &&Monitor| {
                let mut sides = middle.iter().zip(it.at.iter().zip(it.takes));
                sides.all(|(middle, (at, takes))| {
                    (f64::from(*at)..f64::from(*at + takes)).contains(middle)
                })
            };
            monitors.iter().find(has).map(|it| it.id)
        };
        let mut windows = all();
        let front = in_front();
        // In an order that stays, as their numbers do.
        windows.sort_by_key(|window| window.id);
        let windows = windows.into_iter().map(|window| Window {
            focused: front == Some(window.id),
            on: on(window.frame).into_iter().collect(),
            id: window.id,
            app: window.app,
            title: window.title,
        });
        Ok(windows.collect())
    }

    pub fn focus(&mut self, id: u64) -> Result<(), String> {
        let windows = all();
        let found = windows.iter().find(|window| window.id == id);
        let window = found.ok_or_else(|| format!("there is no window #{id}"))?;
        let app = Element::application(window.pid);
        app.set("AXHidden", false);
        app.set("AXFrontmost", true);
        // The two ways to name a window have no number in common, but its place is its own.
        let near = |a: f64, b: f64| (a - b).abs() < 2.0;
        let same = |element: &Element| {
            element.frame().is_some_and(|frame| {
                near(frame.origin.x, window.frame.origin.x)
                    && near(frame.origin.y, window.frame.origin.y)
                    && near(frame.size.width, window.frame.size.width)
            })
        };
        let titled = |element: &Element| element.text("AXTitle").as_ref() == Some(&window.title);
        let elements = app.elements("AXWindows");
        let found = elements.iter().find(|one| same(one) && titled(one));
        let found = found.or_else(|| elements.iter().find(|one| titled(one)));
        if let Some(element) = found.or_else(|| elements.iter().find(|one| same(one))) {
            element.set("AXMinimized", false);
            element.set("AXMain", true);
            element.perform("AXRaise");
        }
        let begun = Instant::now();
        while in_front() != Some(id) {
            if begun.elapsed() > Duration::from_secs(3) {
                return Err(format!("window #{id} did not come to the front"));
            }
            thread::sleep(Duration::from_millis(50));
        }
        Ok(())
    }
}
