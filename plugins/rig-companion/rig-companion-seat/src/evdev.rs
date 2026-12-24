//! Physical-origin input from `/dev/input/event*`.
//!
//! A device counts as physical only when its canonical sysfs path, reached from the opened
//! descriptor's own device number, descends from a hardware transport and passes through
//! nothing software can fabricate. Key codes never leave this module: the seat reports kinds
//! and times, not what was typed.

use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Read};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};

use rig_companion_proto::seat::{PhysicalKind, TakeoverSource};

/// Pointer travel, in device units, that counts as a person taking over.
pub const DEADBAND_UNITS: u32 = 24;
/// Travel older than this is forgotten, so sensor drift never adds up to a takeover.
pub const DEADBAND_WINDOW_MS: u64 = 300;
/// Two Escape presses within this are the killswitch.
pub const ESCAPE_DOUBLE_MS: u64 = 400;

const EV_SYN: u16 = 0;
const EV_KEY: u16 = 1;
const EV_REL: u16 = 2;
const EV_ABS: u16 = 3;
const SYN_DROPPED: u16 = 3;
const KEY_ESC: u16 = 1;
const RECORD: usize = 24;

/// How a physical device is attached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Usb,
    Bluetooth,
    I8042,
    I2c,
    Spi,
    /// Apple silicon's MTP coprocessor: the built-in keyboard and trackpad of M2 and later
    /// MacBooks sit on a device-tree FIFO, on none of the buses above.
    AppleMtp,
}

/// The physical transport a canonical `/sys/devices/...` path descends from, if any.
pub fn physical_transport(path: &Path) -> Option<Transport> {
    let parts: Vec<&str> = path
        .components()
        .map(|part| match part {
            Component::Normal(name) => name.to_str(),
            Component::RootDir => Some("/"),
            _ => None,
        })
        .collect::<Option<_>>()?;
    let ["/", "sys", "devices", below @ ..] = parts.as_slice() else {
        return None;
    };
    const FORGED: [&str; 6] = ["virtual", "uinput", "uhid", "virtio", "vhci_hcd", "dummy_hcd"];
    if below
        .iter()
        .any(|part| FORGED.iter().any(|forged| part.starts_with(forged)))
    {
        return None;
    }
    let numbered = |part: &str, prefix: &str| {
        part.strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
    };
    // The nearest transport wins: a Bluetooth keyboard behind a USB dongle is Bluetooth.
    below.iter().rev().find_map(|part| {
        if numbered(part, "hci") || *part == "bluetooth" {
            Some(Transport::Bluetooth)
        } else if numbered(part, "usb") {
            Some(Transport::Usb)
        } else if *part == "i8042" {
            Some(Transport::I8042)
        } else if numbered(part, "i2c-") {
            Some(Transport::I2c)
        } else if numbered(part, "spi") {
            Some(Transport::Spi)
        } else if part.starts_with("0019:05AC:") && below.first() == Some(&"platform") {
            Some(Transport::AppleMtp)
        } else {
            None
        }
    })
}

/// What a device can tell us.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Class {
    pub keyboard: bool,
    pub pointer: bool,
}

fn bit(words: &str, bit: usize) -> bool {
    // Space-separated hex words, most significant first, 64 bits each.
    words
        .split_whitespace()
        .rev()
        .nth(bit / 64)
        .and_then(|word| u64::from_str_radix(word, 16).ok())
        .is_some_and(|word| word >> (bit % 64) & 1 == 1)
}

fn class_of(capabilities: &Path) -> Class {
    let read = |name: &str| fs::read_to_string(capabilities.join(name)).unwrap_or_default();
    let (key, rel, abs) = (read("key"), read("rel"), read("abs"));
    Class {
        // KEY_Q and KEY_A: a keyboard, not a power button.
        keyboard: bit(&key, 16) && bit(&key, 30),
        // Relative X with a left button, or absolute X with BTN_TOUCH.
        pointer: (bit(&rel, 0) && bit(&key, 0x110)) || (bit(&abs, 0) && bit(&key, 0x14a)),
    }
}

/// One decoded input event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawEvent {
    pub at_ms: u64,
    pub kind: u16,
    pub code: u16,
    pub value: i32,
}

/// Decodes one 64-bit `struct input_event`.
pub fn decode(record: &[u8; RECORD]) -> RawEvent {
    let [s0, s1, s2, s3, s4, s5, s6, s7, u0, u1, u2, u3, u4, u5, u6, u7, k0, k1, c0, c1, v0, v1, v2, v3] =
        *record;
    let sec = i64::from_ne_bytes([s0, s1, s2, s3, s4, s5, s6, s7]);
    let usec = i64::from_ne_bytes([u0, u1, u2, u3, u4, u5, u6, u7]);
    let ms = sec.saturating_mul(1000).saturating_add(usec / 1000);
    RawEvent {
        at_ms: u64::try_from(ms).unwrap_or(0),
        kind: u16::from_ne_bytes([k0, k1]),
        code: u16::from_ne_bytes([c0, c1]),
        value: i32::from_ne_bytes([v0, v1, v2, v3]),
    }
}

/// Two Escape presses in a row, from evdev or the compositor's global shortcut.
#[derive(Clone, Copy, Debug, Default)]
pub struct DoubleEscape(Option<u64>);

impl DoubleEscape {
    /// Another key broke the sequence.
    pub fn reset(&mut self) {
        self.0 = None;
    }

    /// An Escape press at `at_ms`; whether it completes a double press.
    pub fn press(&mut self, at_ms: u64) -> bool {
        let double = self
            .0
            .is_some_and(|first| at_ms.saturating_sub(first) <= ESCAPE_DOUBLE_MS);
        self.0 = (!double).then_some(at_ms);
        double
    }
}

/// What an event means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Physical {
    pub at_ms: u64,
    pub kind: PhysicalKind,
    /// Set when it is enough to take over from Drive.
    pub takeover: Option<TakeoverSource>,
    /// Set on the second Escape.
    pub escape_double: bool,
}

/// Turns one device's events into [`Physical`] input.
#[derive(Clone, Debug, Default)]
pub struct Interpreter {
    travel: Vec<(u64, u32)>,
    /// Per absolute axis (X, Y, MT X, MT Y): the last value and the units of its range.
    axes: [(Option<i32>, u32); 4],
}

impl Interpreter {
    /// `ranges` holds the size of each absolute axis' range.
    pub fn new(ranges: [u32; 4]) -> Self {
        Self {
            travel: Vec::new(),
            axes: ranges.map(|range| (None, range)),
        }
    }

    fn moved(&mut self, at_ms: u64, units: u32) -> Physical {
        self.travel
            .retain(|&(at, _)| at_ms.saturating_sub(at) <= DEADBAND_WINDOW_MS);
        self.travel.push((at_ms, units));
        let total = self.travel.iter().fold(0u32, |sum, &(_, u)| sum.saturating_add(u));
        let past = total > DEADBAND_UNITS;
        if past {
            self.travel.clear();
        }
        Physical {
            at_ms,
            kind: PhysicalKind::Motion,
            takeover: past.then_some(TakeoverSource::EvdevMotion),
            escape_double: false,
        }
    }

    /// Feeds one event.
    pub fn feed(&mut self, event: RawEvent, escape: &mut DoubleEscape) -> Option<Physical> {
        let RawEvent {
            at_ms,
            kind,
            code,
            value,
        } = event;
        let input = |kind, takeover, escape_double| {
            Some(Physical {
                at_ms,
                kind,
                takeover: Some(takeover),
                escape_double,
            })
        };
        match kind {
            // The kernel dropped events: what the person did is unknown.
            EV_SYN if code == SYN_DROPPED => {
                input(PhysicalKind::Motion, TakeoverSource::EvdevError, false)
            }
            EV_KEY if value == 1 => match code {
                0x110 => input(PhysicalKind::LeftButtonPress, TakeoverSource::EvdevButton, false),
                0x111..=0x117 => input(PhysicalKind::OtherButton, TakeoverSource::EvdevButton, false),
                // Touch and tool contact: a resting palm is not a takeover, moving it is.
                0x118..=0x15f => {
                    self.axes.iter_mut().for_each(|axis| axis.0 = None);
                    None
                }
                KEY_ESC => {
                    let double = escape.press(at_ms);
                    input(PhysicalKind::Key, TakeoverSource::EvdevKey, double)
                }
                _ => {
                    escape.reset();
                    input(PhysicalKind::Key, TakeoverSource::EvdevKey, false)
                }
            },
            // X and Y; wheels move content just as surely, and count a full deadband.
            EV_REL if value != 0 => match code {
                0 | 1 => Some(self.moved(at_ms, value.unsigned_abs())),
                _ => Some(self.moved(at_ms, DEADBAND_UNITS + 1)),
            },
            EV_ABS => {
                let axis = match code {
                    0 | 1 => usize::from(code),
                    0x35 | 0x36 => usize::from(code - 0x35 + 2),
                    _ => return None,
                };
                let (last, range) = self.axes.get_mut(axis)?;
                let from = last.replace(value)?;
                // A thousandth of the pad is one unit, so the deadband is 2.4 % of its size.
                let units = u64::from(from.abs_diff(value)) * 1000 / u64::from((*range).max(1));
                let units = u32::try_from(units).unwrap_or(u32::MAX);
                (units > 0).then(|| self.moved(at_ms, units))
            }
            _ => None,
        }
    }
}

struct Device {
    file: File,
    /// The `/dev` node, or `None` for a replay.
    node: Option<PathBuf>,
    interpreter: Interpreter,
    partial: Vec<u8>,
}

/// Every readable physical keyboard and pointer.
#[derive(Default)]
pub struct Monitor {
    devices: Vec<Device>,
    escape: DoubleEscape,
    /// Whether every physical keyboard and pointer is watched, with at least one of each.
    complete: bool,
    scans: bool,
}

/// What reading a monitor yields.
#[derive(Debug, Default)]
pub struct Drained {
    pub physical: Vec<Physical>,
    /// A device went away or failed: its owner can no longer be heard.
    pub lost: bool,
}

const fn ioc(dir: u64, nr: u64, size: u64) -> u64 {
    dir << 30 | size << 16 | (b'E' as u64) << 8 | nr
}

impl Monitor {
    /// Opens what this user may read.
    pub fn scan() -> Self {
        let mut monitor = Self {
            scans: true,
            ..Self::default()
        };
        monitor.rescan();
        monitor
    }

    /// Whether physical input can be heard for certain.
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    /// Looks for devices plugged in since. Replays never scan.
    pub fn rescan(&mut self) {
        if !self.scans {
            return;
        }
        let nodes = fs::read_dir("/sys/class/input").into_iter().flatten();
        let (mut all, mut seen) = (true, Class::default());
        for entry in nodes.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with("event") {
                continue;
            }
            let class = class_of(&entry.path().join("device/capabilities"));
            let physical = fs::canonicalize(entry.path())
                .is_ok_and(|path| physical_transport(&path).is_some());
            if !physical || class == Class::default() {
                continue;
            }
            let node = Path::new("/dev/input").join(&name);
            let open = self.devices.iter().any(|d| d.node.as_ref() == Some(&node));
            if open || self.open(&node).is_ok() {
                seen.keyboard |= class.keyboard;
                seen.pointer |= class.pointer;
            } else {
                all = false;
            }
        }
        self.complete = all && seen.keyboard && seen.pointer;
    }

    fn open(&mut self, node: &Path) -> io::Result<()> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(node)?;
        // Ancestry of what was opened, not of what the name pointed at a moment ago.
        let rdev = file.metadata()?.rdev();
        let (major, minor) = (libc::major(rdev), libc::minor(rdev));
        let path = fs::canonicalize(format!("/sys/dev/char/{major}:{minor}"))?;
        if major != 13 || physical_transport(&path).is_none() {
            return Err(io::Error::new(ErrorKind::PermissionDenied, "not a physical device"));
        }
        let clock: libc::c_int = libc::CLOCK_MONOTONIC;
        // SAFETY: EVIOCSCLOCKID reads one int from a valid pointer.
        if unsafe { libc::ioctl(file.as_raw_fd(), ioc(1, 0xa0, 4) as _, &clock) } < 0 {
            return Err(io::Error::last_os_error());
        }
        let ranges = [0u64, 1, 0x35, 0x36].map(|axis| {
            let mut info = [0i32; 6];
            // SAFETY: EVIOCGABS writes one 24-byte `input_absinfo` to a valid buffer.
            let got = unsafe {
                libc::ioctl(file.as_raw_fd(), ioc(2, 0x40 + axis, 24) as _, info.as_mut_ptr())
            };
            if got < 0 { 1000 } else { info[2].abs_diff(info[1]).max(1) }
        });
        self.devices.push(Device {
            file,
            node: Some(node.to_owned()),
            interpreter: Interpreter::new(ranges),
            partial: Vec::new(),
        });
        Ok(())
    }

    /// A monitor fed raw `input_event` records from the FIFO or socket at `path`, as the device
    /// at `sysfs`, which must pass the same ancestry check.
    #[cfg(feature = "test-replay")]
    pub fn replay(path: &Path, sysfs: &Path) -> io::Result<Self> {
        let mut monitor = Self::default();
        if physical_transport(sysfs).is_none() {
            return Ok(monitor);
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true) // Keeps a FIFO open across writers.
            .custom_flags(libc::O_NONBLOCK)
            .open(path)?;
        monitor.devices.push(Device {
            file,
            node: None,
            interpreter: Interpreter::new([1000; 4]),
            partial: Vec::new(),
        });
        monitor.complete = true;
        Ok(monitor)
    }

    /// The descriptors to poll.
    pub fn fds(&self) -> impl Iterator<Item = RawFd> + '_ {
        self.devices.iter().map(|device| device.file.as_raw_fd())
    }

    /// Forgets travel so far, as a new act begins.
    pub fn settle(&mut self) {
        for device in &mut self.devices {
            device.interpreter.travel.clear();
        }
    }

    /// Reads everything waiting.
    pub fn drain(&mut self) -> Drained {
        let mut out = Drained::default();
        let escape = &mut self.escape;
        self.devices.retain_mut(|device| {
            let mut buf = [0u8; RECORD * 64];
            loop {
                match device.file.read(&mut buf) {
                    Ok(0) => break true,
                    Ok(n) => device.partial.extend_from_slice(buf.get(..n).unwrap_or_default()),
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break true,
                    Err(_) => {
                        out.lost = true;
                        break false;
                    }
                }
                let (records, rest) = device.partial.as_chunks::<RECORD>();
                for record in records {
                    out.physical
                        .extend(device.interpreter.feed(decode(record), escape));
                }
                device.partial = rest.to_vec();
            }
        });
        if out.lost {
            self.complete = false;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_hardware_ancestry_counts_as_physical() {
        let of = |path: &str| physical_transport(Path::new(path));
        let pci = "/sys/devices/pci0000:00/0000:00:14.0";
        assert_eq!(
            of(&format!("{pci}/usb1/1-2/1-2:1.0/0003:046D:C52B.0001/input/input5/event5")),
            Some(Transport::Usb)
        );
        assert_eq!(
            of(&format!("{pci}/usb1/1-7/bluetooth/hci0/hci0:256/0005:05AC:0265.0003/input/input9/event9")),
            Some(Transport::Bluetooth)
        );
        assert_eq!(
            of("/sys/devices/platform/i8042/serio0/input/input3/event3"),
            Some(Transport::I8042)
        );
        assert_eq!(
            of("/sys/devices/platform/AMDI0010:03/i2c-1/i2c-ELAN0001:00/0018:04F3:31AD.0001/input/input7/event7"),
            Some(Transport::I2c)
        );
        assert_eq!(
            of("/sys/devices/platform/soc/39b10c000.spi/spi_master/spi3/spi3.0/001C:05AC:0281.0001/input/input1/event1"),
            Some(Transport::Spi)
        );
        // This laptop's own trackpad and keyboard, as found on 2026-12-24.
        for built_in in ["0002/input/input0/event0", "0003/input/input2/event2"] {
            let path = format!("/sys/devices/platform/soc/2a9b14000.fifo/2a9b30000.input/0019:05AC:0352.{built_in}");
            assert_eq!(of(&path), Some(Transport::AppleMtp), "{path}");
        }

        for forged in [
            "/sys/devices/virtual/input/input40/event20",
            "/sys/devices/virtual/misc/uhid/0019:05AC:0352.0009/input/input41/event21",
            "/sys/devices/virtual/misc/uhid/0003:046D:C52B.0004/usb1/input/input42/event22",
            "/sys/devices/platform/vhci_hcd.0/usb9/9-1/9-1:1.0/0003:046D:C52B.0002/input/input43/event23",
            "/sys/devices/platform/dummy_hcd.0/usb8/8-1/8-1:1.0/input/input44/event24",
            "/sys/devices/pci0000:00/0000:00:05.0/virtio2/input/input45/event25",
            "/sys/devices/uinput/usb1/input/input46/event26",
            "/sys/devices/platform/soc/2a2400000.smc/macsmc-input/input/input1/event1",
            "/tmp/usb1/input/event1",
            "/sys/devices/../../tmp/usb1/event1",
        ] {
            assert_eq!(of(forged), None, "{forged}");
        }
    }

    fn feed(events: &[(u64, u16, u16, i32)]) -> Vec<Physical> {
        let (mut it, mut esc) = (Interpreter::new([1000; 4]), DoubleEscape::default());
        events
            .iter()
            .filter_map(|&(at_ms, kind, code, value)| {
                let event = RawEvent {
                    at_ms,
                    kind,
                    code,
                    value,
                };
                it.feed(event, &mut esc)
            })
            .collect()
    }

    #[test]
    fn motion_takes_over_only_past_the_deadband_within_its_window() {
        let jitter: Vec<_> = (0..200).map(|i| (i * 400, EV_REL, 0, 3)).collect();
        assert!(feed(&jitter).iter().all(|p| p.takeover.is_none()));
        let exact = [(0, EV_REL, 0, 12), (10, EV_REL, 1, -12)];
        assert!(feed(&exact).iter().all(|p| p.takeover.is_none()));
        let past = [(0, EV_REL, 0, 12), (10, EV_REL, 1, -13)];
        assert_eq!(
            feed(&past).last().and_then(|p| p.takeover),
            Some(TakeoverSource::EvdevMotion)
        );
        // A finger landing elsewhere on a pad is not travel.
        let landing = [
            (0, EV_ABS, 0, 100),
            (5, EV_KEY, 0x14a, 1),
            (6, EV_ABS, 0, 900),
            (7, EV_ABS, 0, 910),
        ];
        assert!(feed(&landing).iter().all(|p| p.takeover.is_none()));
        let swipe = [(0, EV_ABS, 0, 100), (5, EV_ABS, 0, 140)];
        assert!(feed(&swipe).iter().any(|p| p.takeover.is_some()));
    }

    #[test]
    fn keys_take_over_on_press_and_escape_twice_is_the_killswitch() {
        let release = feed(&[(0, EV_KEY, 30, 0), (1, EV_KEY, 30, 2)]);
        assert!(release.is_empty(), "releases and repeats are not presses");
        let double = |events: &[(u64, u16, u16, i32)]| feed(events).iter().any(|p| p.escape_double);
        assert!(double(&[(0, EV_KEY, 1, 1), (400, EV_KEY, 1, 1)]));
        assert!(!double(&[(0, EV_KEY, 1, 1), (401, EV_KEY, 1, 1)]));
        assert!(!double(&[(0, EV_KEY, 1, 1), (9, EV_KEY, 30, 1), (20, EV_KEY, 1, 1)]));
        // Three presses are one double press, not two.
        let three = feed(&[(0, EV_KEY, 1, 1), (100, EV_KEY, 1, 1), (200, EV_KEY, 1, 1)]);
        assert_eq!(three.iter().filter(|p| p.escape_double).count(), 1);
        let dropped = feed(&[(0, EV_SYN, SYN_DROPPED, 0)]);
        assert_eq!(dropped[0].takeover, Some(TakeoverSource::EvdevError));
    }

    #[test]
    fn capability_words_read_most_significant_first() {
        assert!(bit("1 0", 64) && !bit("1 0", 0));
        assert!(bit("10000 0 0 0 0", 0x110));
        assert!(!bit("", 5));
    }
}
