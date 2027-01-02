use rig_harness_test_support::scratch_dir;

use super::*;

/// A computer that is files.
struct Files(PathBuf);

impl Files {
    fn write(&self, file: &str, text: &str) {
        let file = self.0.join(file);
        let made = file.parent().map(fs::create_dir_all);
        assert!(made.is_some_and(|made| made.is_ok()) && fs::write(&file, text).is_ok());
    }

    fn works(&self, worked: u64, idle: u64, program: u64) {
        self.write(
            "proc/stat",
            &format!("cpu  {worked} 0 0 {idle} 0 0 0 0 0 0\ncpu0 1\n"),
        );
        let stat = format!("7 (a (b) c) R 1 1 1 0 -1 0 0 0 0 0 {program} 0 0 0");
        self.write("proc/7/stat", &stat);
        self.write("proc/8/stat", "8 (quiet) S 1 1 1 0 -1 0 0 0 0 0 5 5 0 0");
    }
}

#[test]
fn she_feels_work_memory_heat_and_power() {
    let files = Files(scratch_dir("senses"));
    files.write(
        "proc/meminfo",
        "MemTotal: 1000 kB\nMemFree: 10 kB\nMemAvailable: 100 kB\n",
    );
    files.write("sys/class/thermal/thermal_zone0/temp", "85000\n");
    files.write("sys/class/thermal/thermal_zone1/temp", "-274000\n");
    for (name, text) in [
        ("type", "Battery"),
        ("capacity", "19"),
        ("status", "Discharging"),
    ] {
        files.write(&format!("sys/class/power_supply/b/{name}"), text);
    }
    files.write("sys/class/power_supply/usb/online", "0");
    for (name, text) in [("type", "Battery"), ("scope", "Device"), ("capacity", "99")] {
        files.write(&format!("sys/class/power_supply/mouse/{name}"), text);
    }
    files.works(900, 100, 0);
    let mut computer = Computer::new(files.0.clone());
    let first = computer.feel(&Senses::default());
    assert_eq!(
        (first.cpu, first.memory),
        (0, 90),
        "not since the computer began"
    );
    assert!(first.hot() && first.low() && !first.busy());
    assert_eq!(
        first.news(&Senses::default()),
        None,
        "nothing is new at first"
    );

    files.works(1_800, 200, 400);
    let second = computer.feel(&first);
    assert_eq!(second.cpu, 90);
    assert!(!second.busy(), "it may be over at once");
    files.works(2_700, 300, 1_200);
    let third = computer.feel(&second);
    assert!(third.busy() && !third.is_as(&second));
    assert_eq!(third.news(&second).as_deref(), Some("a (b) c, wow"));

    files.write("sys/class/power_supply/usb/online", "1");
    files.works(3_400, 600, 1_200);
    let fourth = computer.feel(&third);
    assert!(fourth.busy() && fourth.has_power(&third) && fourth.is_urgent(&third));
    assert!(!fourth.low());
    files.works(3_500, 1_500, 1_200);
    let fifth = computer.feel(&fourth);
    assert_eq!((fifth.cpu, fifth.busy()), (10, false));
    fs::remove_dir_all(&files.0).ok();
}

#[test]
fn a_computer_that_tells_nothing_is_no_trouble() {
    let felt = Computer::new(scratch_dir("senses-none")).feel(&Senses::default());
    assert!(!felt.on_battery() && !felt.busy() && !felt.hot());
    assert!(!felt.report().is_empty() && !Senses::default().report().is_empty());
}
