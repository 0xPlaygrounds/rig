"""Measures rig's two windows from outside, the same way for both.

Keys and wheel notches go in through the X server's XTEST extension. What
comes out is read from the framebuffer of a virtual screen, which Xvfb maps to
a file. So no number here is one a window reports about itself. README.md says
what each one means.

Usage: bench.py AGENT SHELL OUT [--quick]
"""
import json
import os
import pathlib
import platform
import random
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import time

import numpy
from PIL import Image
from Xlib import X, XK, display
from Xlib.ext import xtest

HERE = pathlib.Path(__file__).resolve().parent
AGENT, SHELL, OUT = (pathlib.Path(arg).resolve() for arg in sys.argv[1:4])
QUICK = "--quick" in sys.argv
WORK = OUT / "work"
WIDTH, HEIGHT = 1280, 720
FRONTS = ("window", "servo")
SESSION = "1700000000-1"
# A blinking caret changes about 40 pixels, a letter in either window over 60.
LETTER = 60
now = time.monotonic


class Screen:
    """An Xvfb display and its pixels."""

    def __init__(self):
        directory = WORK / "screen"
        directory.mkdir(parents=True)
        self.name = ":87"
        self.server = subprocess.Popen(["Xvfb", self.name, "-screen", "0", f"{WIDTH}x{HEIGHT}x24", "-fbdir", directory, "-nolisten", "tcp"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            time.sleep(0.05)
            try:
                self.display = display.Display(self.name)
                break
            except Exception:
                continue
        self.root = self.display.screen().root
        path = directory / "Xvfb_screen0"
        head = struct.unpack(">25I", path.read_bytes()[:100])
        stride = head[12]
        self.pixels = numpy.memmap(path, numpy.uint32, "r", head[0] + head[19] * 12, (HEIGHT, stride // 4))[:, :WIDTH]

    def shot(self):
        return numpy.array(self.pixels) & 0xFFFFFF

    def changed(self, before):
        return int(numpy.count_nonzero((self.pixels & 0xFFFFFF) != before))

    def window(self):
        for child in self.root.query_tree().children:
            try:
                size, state = child.get_geometry(), child.get_attributes().map_state
            except Exception:
                continue
            if state == X.IsViewable and size.width > 300 and size.height > 300:
                return child
        return None

    def focus(self):
        window = self.window()
        window.configure(x=0, y=0, width=WIDTH, height=HEIGHT)
        window.set_input_focus(X.RevertToParent, X.CurrentTime)
        xtest.fake_input(self.display, X.MotionNotify, x=WIDTH // 2, y=HEIGHT // 2)
        self.display.sync()

    def key(self, name):
        code = self.display.keysym_to_keycode(XK.string_to_keysym(name))
        for kind in (X.KeyPress, X.KeyRelease):
            xtest.fake_input(self.display, kind, code)
        self.display.flush()

    def chord(self, *names):
        codes = [self.display.keysym_to_keycode(XK.string_to_keysym(name)) for name in names]
        for kind, order in ((X.KeyPress, codes), (X.KeyRelease, codes[::-1])):
            for code in order:
                xtest.fake_input(self.display, kind, code)
        self.display.flush()

    def type(self, text):
        for letter in text:
            self.key({" ": "space"}.get(letter, letter))
            time.sleep(0.02)

    def notch(self, button):
        for kind in (X.ButtonPress, X.ButtonRelease):
            xtest.fake_input(self.display, kind, button)
        self.display.flush()

    def settle(self, quiet=1.0, limit=60.0):
        """Waits until nothing but a caret changed for `quiet` seconds."""
        last, since, end = self.shot(), now(), now() + limit
        while now() - since < quiet:
            if now() > end:
                raise TimeoutError("the screen never came to rest")
            time.sleep(0.02)
            if self.changed(last) > LETTER:
                last, since = self.shot(), now()
        return since

    def watch(self, seconds=None, until=None, act=None):
        """When more than a caret changed, for `seconds` or until `until()`. Calls `act(time)` between looks."""
        last, times, began = self.shot(), [], now()
        while (now() - began < seconds) if seconds else not until():
            if act:
                act(now() - began)
            if self.changed(last) > LETTER:
                # A look may fall into the middle of a repaint, which is one.
                if not times or now() - times[-1] > 0.004:
                    times.append(now())
                last = self.shot()
            time.sleep(0.001)
        return times


def tree(root):
    """The process and every one below it."""
    parents = {}
    for path in pathlib.Path("/proc").glob("[0-9]*/stat"):
        try:
            text = path.read_text()
        except OSError:
            continue
        parents.setdefault(int(text.rsplit(")", 1)[1].split()[1]), []).append(int(path.parent.name))
    found, left = [], [root]
    while left:
        at = left.pop()
        found.append(at)
        left += parents.get(at, [])
    return found


def memory(root):
    """Proportional set size of each process of the tree, in MiB."""
    sizes = {}
    for pid in tree(root):
        try:
            name = pathlib.Path(f"/proc/{pid}/comm").read_text().strip()
            rollup = pathlib.Path(f"/proc/{pid}/smaps_rollup").read_text()
        except OSError:
            continue
        pss = next(int(line.split()[1]) for line in rollup.splitlines() if line.startswith("Pss:"))
        sizes[name] = round(sizes.get(name, 0) + pss / 1024, 1)
    return {"total": round(sum(sizes.values()), 1), **sizes}


def cpu(root):
    """Seconds of processor time the tree used."""
    ticks = 0
    for pid in tree(root):
        try:
            fields = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        ticks += int(fields[11]) + int(fields[12])
    return ticks / os.sysconf("SC_CLK_TCK")


def model_log():
    path = WORK / "model.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


class Rig:
    """One run of the agent in one of its windows, on a copy of a recorded home."""

    count = 0

    def __init__(self, screen, front, recorded, home=None, cold=False):
        Rig.count += 1
        self.screen, self.front = screen, front
        self.home = home or WORK / f"run{Rig.count}"
        if not home:
            shutil.copytree(WORK / recorded, self.home)
        if cold:
            subprocess.run("sync; echo 3 | sudo tee /proc/sys/vm/drop_caches", shell=True, check=True, stdout=subprocess.DEVNULL)
        self.log = open(OUT / "logs" / f"{Rig.count}-{front}.txt", "w")
        self.blank = screen.shot()
        self.began = now()
        # What the graphics driver compiled is kept in the user's home, so a
        # warm start has the home of earlier runs and a cold one an empty one.
        env = environment(self.home, screen.name, None if cold else WORK / "users" / front)
        self.process = subprocess.Popen([AGENT, f"--{front}", "-m", "llamacpp/LLaMA_CPP"], env=env,
                                        cwd=self.home / "project", stdin=subprocess.DEVNULL, stdout=self.log, stderr=self.log, start_new_session=True)

    def start(self):
        """Until the window looks as it does at rest. Returns the times that took."""
        frames, last, mapped = [], self.blank, None
        quiet = now()
        while now() - quiet < 1.5 or not frames:
            if self.process.poll() is not None:
                raise RuntimeError(f"rig ended with {self.process.returncode}: see logs/{Rig.count}-{self.front}.txt")
            if now() - self.began > 90:
                raise TimeoutError("no window")
            if mapped is None and self.screen.window():
                mapped = now()
                self.screen.focus()
            if self.screen.changed(last) > LETTER:
                last, quiet = self.screen.shot(), now()
                frames.append((quiet, last))
            time.sleep(0.002)
        final = frames[-1][1]
        complete = next(at for at, frame in frames if numpy.count_nonzero(frame != final) <= 2 * LETTER)
        rows, columns = numpy.nonzero(frames[-2][1] != final) if len(frames) > 1 else ([], [])
        last = [int(it) for it in (columns.min(), rows.min(), columns.max(), rows.max())] if len(rows) else None
        return {"frames": [round(at - self.began, 3) for at, _ in frames], "last_change": last, "mapped": mapped - self.began, "first_pixels": frames[0][0] - self.began, "complete": complete - self.began}

    def stop(self):
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
            self.process.wait(10)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        self.log.close()
        end = now() + 5
        while self.screen.window() and now() < end:
            time.sleep(0.02)
        shutil.rmtree(self.home, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop()


def environment(home, screen=None, user=None):
    kept = {name: os.environ[name] for name in ("PATH", "LANG", "USER") if name in os.environ}
    return {**kept, "HOME": str(user or home / "user"), "RIG_HOME": str(home / "rig"), "RIG_SESSION": SESSION,
            "LLAMACPP_API_BASE_URL": "http://127.0.0.1:8087/v1", "XDG_RUNTIME_DIR": str(home / "runtime"),
            "FAKE_API_KEY": "secret-of-the-bench", "RUST_BACKTRACE": "1", "RIG_SERVO_AGENTS": "2", **({"DISPLAY": screen} if screen else {})}


def record(name, prompts):
    """Makes a session with real turns of the real agent, answered by the scripted model."""
    home = WORK / name
    for part in ("user", "rig/servo", "project"):
        (home / part).mkdir(parents=True)
    (home / "runtime").mkdir(mode=0o700)
    (home / "project/sample.rs").write_text("".join(f"fn line_{n}() -> u32 {{ {n} }}\n" for n in range(40)))
    (home / "rig/servo/rig-servo-shell").symlink_to(SHELL)
    for prompt in prompts:
        done = subprocess.run([AGENT, "-m", "llamacpp/LLaMA_CPP", "-p", prompt], cwd=home / "project", stdin=subprocess.DEVNULL,
                              env=environment(home), capture_output=True, text=True, timeout=600)
        if done.returncode:
            sys.exit(f"could not record {name}: {done.stdout}\n{done.stderr}")
    sessions = home / "rig/sessions" / SESSION
    size = sum(path.stat().st_size for path in sessions.rglob("*") if path.is_file())
    print(f"recorded {name}: {len(prompts)} prompts, {size} bytes", flush=True)
    return size


def picture(screen, name):
    pixels = screen.shot()
    rgb = numpy.stack([pixels >> 16 & 255, pixels >> 8 & 255, pixels & 255], axis=-1).astype(numpy.uint8)
    Image.fromarray(rgb).save(OUT / f"{name}.png")


def answered(screen, act, threshold=LETTER, limit=5.0):
    """Milliseconds from `act` until the screen shows it."""
    before = screen.shot()
    began = now()
    act()
    while screen.changed(before) <= threshold:
        if now() - began > limit:
            return None
        time.sleep(0.0005)
    return (now() - began) * 1000


def gaps(times):
    return [(b - a) * 1000 for a, b in zip(times, times[1:])]


def ask(screen, text):
    screen.type(text)
    time.sleep(0.3)
    screen.key("Return")


def streaming(screen, rig, count, rate):
    before, used = len(model_log()), cpu(rig.process.pid)
    pid, most, look = rig.process.pid, [memory(rig.process.pid)], [0.0]
    ask(screen, f"stream {count} {rate}")
    sent = now()

    def sample(at):
        if at - look[0] > 1:
            look[0] = at
            most.append(memory(pid))

    def over():
        return any(it["event"] in ("end", "cut") for it in model_log()[before:]) or now() - sent > 120

    times = screen.watch(until=over, act=sample)
    log = model_log()[before:]
    start, end = (next((it["at"] for it in log if it["event"] == event), None) for event in ("start", "end"))
    if end is None:
        return {"failed": "the stream was cut"}
    times += screen.watch(seconds=2)
    during = [at for at in times if start <= at <= end]
    after = [at for at in times if at > end]
    return {
        "enter_to_model_ms": (start - sent) * 1000,
        "end_to_last_paint_ms": (max(after) - end) * 1000 if after else 0.0,
        "updates_per_second": len(during) / (end - start),
        "longest_gap_ms": max(gaps(during), default=None),
        "cpu_percent": 100 * (cpu(pid) - used) / (now() - sent),
        "peak_mib": max(most, key=lambda it: it["total"]),
    }


def scrolling(screen, rig, seconds=4, rate=60):
    single = []
    for _ in range(15):
        single.append(answered(screen, lambda: screen.notch(4), threshold=2000))
        time.sleep(0.25)
    used, began, sent = cpu(rig.process.pid), now(), [0]

    def turn(at):
        while sent[0] < at * rate:
            screen.notch(4 if sent[0] % 120 < 90 else 5)
            sent[0] += 1

    times = screen.watch(seconds=seconds, act=turn)
    spent = 100 * (cpu(rig.process.pid) - used) / (now() - began)
    stopped = now()
    late = screen.watch(seconds=1.5)
    return {"notch_ms": single, "updates_per_second": len(times) / seconds, "gap_ms": gaps(times),
            "catch_up_ms": (late[-1] - stopped) * 1000 if late else 0.0, "cpu_percent": spent}


def resting(screen, rig, seconds):
    screen.settle()
    time.sleep(2)
    used, began = cpu(rig.process.pid), now()
    times = screen.watch(seconds=seconds)
    return {"cpu_percent": 100 * (cpu(rig.process.pid) - used) / (now() - began), "updates": len(times), "memory_mib": memory(rig.process.pid)}


def typing(screen):
    times = []
    for n in range(40):
        times.append(answered(screen, lambda: screen.key("wm"[n % 2])))
        time.sleep(random.uniform(0.1, 0.2))
    return times


def switching(screen):
    """From one agent to the other and back. Alt and a digit do it in the Servo window; the native one has no key for it by default."""
    times = []
    for n in range(20):
        times.append(answered(screen, lambda: screen.chord("Alt_L", "21"[n % 2]), threshold=2000))
        screen.settle(0.3)
    return times


# --- editing the interface while it runs, which only the Servo window can do

BROKEN = {
    "syntax error": ("app.js", lambda text: text + "\nconst = 1\n"),
    "throws at start": ("app.js", lambda text: "throw new Error('broken on purpose')\n" + text),
    "endless loop": ("app.js", lambda text: "while (true) {}\n" + text),
    "deaf to Enter": ("app.js", lambda text: text.replace("event.key !== 'Enter'", "true")),
    "hides the answer": ("style.css", lambda text: text + "\n#log { display: none }\n"),
    "missing module": ("app.js", lambda text: text.replace("./markdown.js", "./nowhere.js")),
    "no page": ("index.html", lambda text: ""),
}


def wait(done, limit, what):
    began = now()
    while not done():
        if now() - began > limit:
            raise TimeoutError(what)
        time.sleep(0.005)
    return (now() - began) * 1000


def shells(rig):
    found = []
    for pid in tree(rig.process.pid):
        try:
            command = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if b"rig-servo-shell" in command[0] and b"--rehearse" not in command:
            found.append(pid)
    return found


def recovery(screen, results):
    results |= {"rejected": {}, "accepted_ms": [], "killed_ms": [], "secrets_in_shell": None}
    with Rig(screen, "servo", "long") as rig:
        rig.start()
        ui, report = rig.home / "rig/servo/ui", rig.home / "rig/servo/last-rehearsal.txt"
        shell = shells(rig)
        results["secrets_in_shell"] = b"secret-of-the-bench" in pathlib.Path(f"/proc/{shell[0]}/environ").read_bytes()
        before = len(model_log())
        # The agent works through all of it.
        ask(screen, "stream 3600 30")
        wait(lambda: len(model_log()) > before, 10, "the stream never started")
        for name, (file, edit) in BROKEN.items():
            original = (ui / file).read_text()
            report.unlink(missing_ok=True)
            (ui / file).write_text(edit(original))
            took = wait(report.exists, 60, f"{name}: no verdict")
            time.sleep(0.05)
            verdict = report.read_text().strip()
            drawn = len(screen.watch(seconds=1))
            results["rejected"][name] = {"ms": took, "verdict": verdict, "same_window": shells(rig) == shell, "updates_in_the_next_second": drawn}
            report.unlink(missing_ok=True)
            (ui / file).write_text(original)
            time.sleep(1)
        for n in range(3 if QUICK else 10):
            color = 0x204000 + n * 8
            style = (ui / "style.css").read_text().splitlines()
            (ui / "style.css").write_text("\n".join([*(line for line in style if "/*bench*/" not in line), f"body {{ background: #{color:06x} }} /*bench*/"]))
            shown = lambda: int(numpy.count_nonzero((screen.pixels & 0xFFFFFF) == color)) > 50000
            results["accepted_ms"].append(wait(shown, 60, "the edit never showed"))
        picture(screen, "servo-edited")
        for _ in range(3):
            pid = shells(rig)[0]
            os.kill(pid, signal.SIGKILL)
            wait(lambda: not screen.window(), 10, "the window stayed")
            results["killed_ms"].append(wait(shown, 30, "the window never came back"))
            screen.focus()
            time.sleep(1)
        # Passes its rehearsal, and hangs on what only this conversation says.
        app = (ui / "app.js").read_text()
        report.unlink(missing_ok=True)
        (ui / "app.js").write_text(app.replace("hear[message.t]?.(message)", "{ if (JSON.stringify(message).includes('hangnow')) while (true) {} ; hear[message.t]?.(message) }"))
        wait(lambda: report.exists() and "passed" in report.read_text(), 60, "the trap did not pass")
        time.sleep(1)
        ends = lambda: [it for it in model_log()[before:] if it["event"] in ("end", "cut")]
        results["stream"] = wait(ends, 150, "the stream never ended") and ends()[0]["event"]
        screen.settle()
        screen.type("hangnow")
        screen.key("Return")
        hung, began = shells(rig), now()
        wait(lambda: shells(rig) and shells(rig) != hung, 60, "the hung page stayed")
        results["hung_shell_replaced_ms"] = (now() - began) * 1000
        time.sleep(0.1)  # the old window goes with its process, before the new one draws
        wait(shown, 30, "the window never came back")
        results["hung_page_shown_ms"] = (now() - began) * 1000
        screen.settle()
        picture(screen, "servo-recovered")
        screen.focus()
        results["types_again_ms"] = answered(screen, lambda: screen.key("w"))
        # Neither a word longer than the box nor more lines than it shows may go out of sight.
        results["long_draft_seen"] = sum(answered(screen, lambda: screen.key("w"), limit=1) is not None for _ in range(300))
        picture(screen, "servo-long-draft")
    return results


def summary(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return "-"
    middle = statistics.median(values)
    high = values[min(len(values) - 1, int(len(values) * 0.95))]
    return f"{middle:.1f} ({values[0]:.1f}–{high:.1f}, n={len(values)})"


def report(results):
    lines = ["| Measure | native window | Servo window |", "| --- | --- | --- |"]

    def row(name, pick):
        lines.append(f"| {name} | " + " | ".join(summary(pick(front)) for front in FRONTS) + " |")

    for start in ("cold", "warm"):
        for session in ("short", "long"):
            for part in ("mapped", "complete"):
                row(f"{start} start, {session} session, {part}, ms", lambda front: [it[part] * 1000 for it in results["startup"] if (it["front"], it["start"], it["session"]) == (front, start, session)])
    for session in ("short", "medium", "long", "tail"):
        row(f"key to paint, {session} session, ms", lambda front: [ms for it in results["typing"] if (it["front"], it["session"]) == (front, session) for ms in it["ms"]])
    for part in ("enter_to_model_ms", "end_to_last_paint_ms", "updates_per_second", "longest_gap_ms", "cpu_percent"):
        row(f"streaming, {part}", lambda front: [it.get(part) for it in results["streaming"] if it["front"] == front])
    row("streaming, peak MiB", lambda front: [it["peak_mib"]["total"] for it in results["streaming"] if it["front"] == front and "peak_mib" in it])
    row("one notch to paint, ms", lambda front: [ms for it in results["scrolling"] if it["front"] == front for ms in it["notch_ms"]])
    row("scrolling, gap between paints, ms", lambda front: [ms for it in results["scrolling"] if it["front"] == front for ms in it["gap_ms"]])
    for part in ("updates_per_second", "catch_up_ms", "cpu_percent"):
        row(f"scrolling, {part}", lambda front: [it[part] for it in results["scrolling"] if it["front"] == front])
    lines.append(f"| switching agents, long session, ms | not a default key | {summary([ms for times in results['switching'] for ms in times])} |")
    for session in ("short", "long"):
        row(f"idle, {session} session, processor %", lambda front: [it["cpu_percent"] for it in results["idle"] if (it["front"], it["session"]) == (front, session)])
        row(f"idle, {session} session, MiB", lambda front: [it["memory_mib"]["total"] for it in results["idle"] if (it["front"], it["session"]) == (front, session)])
    return "\n".join(["Median (lowest–95th percentile, samples).", "", *lines, "", "Editing the interface:", "", "```json", json.dumps(results.get("recovery"), indent=1), "```"])


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "logs").mkdir(parents=True)
    for front in FRONTS:
        (WORK / "users" / front).mkdir(parents=True)
    random.seed(1)
    model = subprocess.Popen([sys.executable, HERE / "model.py", "8087", WORK / "model.jsonl"])
    time.sleep(0.5)
    screen = Screen()
    lines = pathlib.Path("/proc/cpuinfo").read_text().splitlines()
    results = {
        "machine": {"cpu": next((line.split(":")[1].strip() for line in lines if line.startswith("model name")), "?"), "cores": os.cpu_count(),
                    "memory_kib": int(pathlib.Path("/proc/meminfo").read_text().split()[1]), "system": platform.platform(),
                    "screen": f"Xvfb {WIDTH}x{HEIGHT}, software OpenGL (llvmpipe) and Vulkan (lavapipe)", "agent_bytes": AGENT.stat().st_size, "shell_bytes": SHELL.stat().st_size},
        "sessions": {"short": record("short", ["hello"]), "medium": record("medium", ["record 25"] * 4), "long": record("long", ["record 25"] * (4 if QUICK else 20))},
        "startup": [], "typing": [], "streaming": [], "scrolling": [], "idle": [], "switching": [],
    }

    def save():
        (OUT / "results.json").write_text(json.dumps(results, indent=1))

    def fronts():
        return random.sample(FRONTS, 2)

    problems = []
    try:
        for front in FRONTS:
            for session in ("short", "long"):
                with Rig(screen, front, session) as rig:
                    rig.start()
        for n in range(2 if QUICK else 10):
            for session in ("short", "long"):
                for start in ("cold", "warm"):
                    for front in fronts():
                        with Rig(screen, front, session, cold=start == "cold") as rig:
                            results["startup"].append({"front": front, "start": start, "session": session, **rig.start()})
                            if n == 0:
                                picture(screen, f"{front}-{session}")
            save()
        print("startup done", flush=True)
        for _ in range(1 if QUICK else 3):
            for session in ("short", "long"):
                for front in fronts():
                    with Rig(screen, front, session) as rig:
                        rig.start()
                        results["idle"].append({"front": front, "session": session, **resting(screen, rig, 5 if QUICK else 20)})
                        results["typing"].append({"front": front, "session": session, "ms": typing(screen)})
                        if (front, session) == ("servo", "long"):
                            # The same conversation, with all but its end left out of the layout.
                            verdict = rig.home / "rig/servo/last-rehearsal.txt"
                            with open(rig.home / "rig/servo/ui/style.css", "a") as style:
                                style.write("\n#log > :nth-last-child(n + 60) { display: none }\n")
                            wait(lambda: verdict.exists() and "passed" in verdict.read_text(), 60, "the shorter page did not pass")
                            time.sleep(1.5)
                            results["typing"].append({"front": front, "session": "tail", "ms": typing(screen)})
            for front in fronts():
                with Rig(screen, front, "medium") as rig:
                    rig.start()
                    results["typing"].append({"front": front, "session": "medium", "ms": typing(screen)})
            save()
        print("idle and typing done", flush=True)
        for _ in range(1 if QUICK else 5):
            for front in fronts():
                with Rig(screen, front, "long") as rig:
                    rig.start()
                    results["streaming"].append({"front": front, **streaming(screen, rig, 300 if QUICK else 900, 60)})
                    picture(screen, f"{front}-streamed")
                    screen.settle()
                    results["scrolling"].append({"front": front, **scrolling(screen, rig)})
                    picture(screen, f"{front}-scrolled")
                    if front == "servo":
                        results["switching"].append(switching(screen))
            save()
        print("streaming and scrolling done", flush=True)
        recovery(screen, results.setdefault("recovery", {}))
    except Exception as error:
        problems.append(repr(error))
        picture(screen, "failed")
        raise
    finally:
        results["problems"] = problems
        save()
        text = report(results)
        (OUT / "summary.md").write_text(text)
        print(text)
        shutil.rmtree(WORK, ignore_errors=True)
        model.kill()
        screen.server.kill()


main()
