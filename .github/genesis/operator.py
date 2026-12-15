"""Public console operator. Python 3.11, POSIX, standard library only."""

import json
import os
import selectors
import subprocess
import sys
import tempfile
import time


MAX = (1 << 64) - 1
LEFT, RIGHT = SIDES = ("left", "right")
TIMEOUT = 15  # Deadlock guard, not a readiness oracle.


class Mismatch(Exception):
    pass


def check(condition, message):
    if not condition:
        raise Mismatch(message)


def short(value):
    return ascii(value)[:480]


def equal(label, got, want):
    # Python equality alone would accept true for 1, or a float for an ID.
    if json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True):
        return
    if isinstance(got, list) and isinstance(want, list):
        for i, (actual, expected) in enumerate(zip(got, want)):
            equal(f"{label}[{i}]", actual, expected)
        equal(label + " length", len(got), len(want))
    elif isinstance(got, dict) and isinstance(want, dict):
        equal(label + " fields", sorted(got), sorted(want))
        for key in want:
            equal(f"{label}.{key}", got[key], want[key])
    raise Mismatch(f"{label}: wanted {short(want)}, got {short(got)}")


class Console:
    def __init__(self):
        self.step = 0
        self.last = "launch"
        self.err = bytearray()
        self.ids = set()
        self.archive = []

    def run(self, binary, cwd, case):
        with selectors.DefaultSelector() as self.io, subprocess.Popen(
            [binary], cwd=cwd, env={"HOME": cwd, "TMPDIR": cwd, "LC_ALL": "C"},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=0,
        ) as p:
            self.p = p
            try:
                for stream in (p.stdout, p.stderr, p.stdin):
                    os.set_blocking(stream.fileno(), False)
                for stream in (p.stdout, p.stderr):
                    self.io.register(stream, selectors.EVENT_READ)
                case(self)
                self.last = "EOF"
                p.stdin.close()
                self.pump(None)
                equal("exit", p.wait(timeout=TIMEOUT), 0)
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=TIMEOUT)

    def pump(self, wire):
        deadline = time.monotonic() + TIMEOUT
        line = bytearray()
        if wire is not None:
            self.io.register(self.p.stdin, selectors.EVENT_WRITE)
        while self.io.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("pipe deadline exceeded")
            for key, _ in self.io.select(remaining):
                if key.fileobj is self.p.stdin:
                    wire = wire[os.write(key.fd, wire):]
                    if not wire:
                        self.io.unregister(key.fd)
                    continue
                block = os.read(key.fd, 8192)
                if not block:
                    self.io.unregister(key.fd)
                    check(wire is None or key.fileobj is self.p.stderr, "early stdout EOF")
                elif key.fileobj is self.p.stderr:
                    self.err.extend(block)
                    check(len(self.err) <= 16384, "stderr exceeded 16 KiB")
                else:
                    check(wire == b"", "unsolicited stdout")
                    line.extend(block)
                    check(len(line) <= 262144, "reply exceeded 256 KiB")
                    if b"\n" in block:
                        check(line.find(b"\n") == len(line) - 1, "extra stdout after reply")
                        return json.loads(line.decode("utf-8"))

    def ask(self, *command, **fields):
        self.step += 1
        self.last = short(command)
        reply = self.pump((json.dumps(command, ensure_ascii=False) + "\n").encode())
        check(isinstance(reply, dict) and "error" not in reply, f"response {short(reply)}")
        for key, want in dict(ok=True, **fields).items():
            equal(key, reply.get(key), want)
        return reply

    def sources(self):
        rows = self.ask("trace").get("sources")
        check(isinstance(rows, list), "missing sources array")
        equal("retired sources", rows[:len(self.archive)], self.archive)
        return rows[len(self.archive):]


class Round:
    """Compare delivered counts to independently observed stream progress."""

    def __init__(self, c, command, request):
        self.c = c
        self.id = c.ask(*command).get("id")
        check(type(self.id) is int and 0 < self.id <= MAX and self.id not in c.ids,
              f"bad or reused round ID: {short(self.id)}")
        c.ids.add(self.id)
        self.request = request
        self.targets = SIDES if command[0] == "say" else ("desk",)
        self.offered = {side: [] for side in self.targets}
        self.delivered = dict.fromkeys(self.targets, 0)
        self.previous = {}
        self.gone = set()
        self.terminal = set()

    def give(self, side, *packets):
        live = side not in self.gone
        self.c.ask("give", self.id, side, *packets, accepted=live)
        if live:
            self.offered[side].extend(packets)
            if packets[-1][0] in ("done", "failed", "eof", "end"):
                self.terminal.add(side)

    def trace(self, pending=False, stopped=False):
        rows = self.c.sources()
        check(all(isinstance(row, dict) for row in rows), "invalid source")
        equal("opens", len(rows), len(self.targets))
        for row in rows:
            side = row.get("target")
            check(side in self.targets, f"unexpected target {short(side)}")
            equal(side + " id", row.get("id"), self.id)
            equal(side + " request", row.get("request"), self.request)
            reads, items = row.get("reads"), row.get("taken")
            check(isinstance(items, list), "missing source delivery log")
            taken, offered = len(items), len(self.offered[side])
            equal(side + " source delivery", items, self.offered[side][:taken])
            n = self.delivered[side]
            detail = f"{side} delivered={n} offered={offered} reads={reads} taken={taken}"
            check(type(reads) is int and n <= taken <= offered and taken <= reads <= taken + 1, detail)
            if side == "desk":
                check(reads <= n + 1, detail)
            else:
                check(taken <= n + 1, detail)
            old = self.previous.get(side)
            if old:
                check(reads >= old["reads"] and taken >= len(old["taken"]), detail)
                if stopped:
                    equal(side + " stop polled", [reads, items], [old["reads"], old["taken"]])
                if old["dropped"]:
                    equal(side + " after drop", row, old)
            consumed_terminal = side in self.terminal and taken == offered
            if consumed_terminal and side != "desk":
                equal(side + " reads after End", reads, taken)
            check(type(row.get("dropped")) is bool, "missing dropped flag")
            if not consumed_terminal or side in self.gone:
                equal(side + " dropped", row["dropped"], side in self.gone)
            waiting = not row["dropped"] and reads > taken
            equal(side + " waiting", row.get("waiting"), waiting)
            if pending and side not in self.gone:
                check(waiting, "no outstanding read: " + detail)
        self.previous = {r["target"]: r for r in rows}
        equal("unique feeds", len(self.previous), len(self.targets))
        if set(self.targets) == self.gone:
            self.c.archive.extend(rows)

    def unchanged(self):
        equal("provider advanced without next", self.c.sources(), list(self.previous.values()))

    def idle(self, service):
        self.c.ask("stop", service)
        self.c.ask("next", service, result="idle")
        equal("unexpected opens", self.c.sources(), [])


def desk_turn(c, instruction, pages, prompt, parts, terminal, *, ready=False):
    request = [["system", instruction]]
    for page in pages:
        request.extend([["user", page["input"]], ["assistant", page["text"]]])
    request.append(["user", prompt])
    r = Round(c, ("write", prompt), request)
    page = dict(input=prompt, text="", state="writing")
    pages.append(page)

    def show(pending=False):
        c.ask("show", "desk", pending=pending, pages=pages)

    def wait():
        c.ask("next", "desk", result="pending")
        r.trace(pending=True)
        show(True)

    show()
    packets = [["text", part] for part in parts]
    cancel = terminal[0] == "stop"
    if not cancel:
        packets.append(terminal)
    if ready:
        r.give("desk", *packets)
        show()
    for packet in packets:
        if not ready:
            wait()
            r.give("desk", packet)
            show(True)
            r.unchanged()
        if packet[0] == "eof":
            result = c.ask("next", "desk").get("result")
            check(isinstance(result, list) and len(result) == 2 and result[0] == "failed"
                  and isinstance(result[1], str), f"truncation: {short(result)}")
        else:
            c.ask("next", "desk", result=packet)
            result = packet
        if result[0] == "text":
            page["text"] += result[1]
        else:
            page["state"] = ["complete", result[1]] if result[0] == "done" else result
            r.gone.add("desk")
        r.delivered["desk"] += 1
        r.trace()
        show()
        if ready and r.delivered["desk"] == 1:
            print("  ready tail:", len(packets) - 1, "reads:", r.previous["desk"]["reads"])
    if cancel:
        wait()
        c.ask("stop", "desk")
        page["state"] = "interrupted"
        r.gone.add("desk")
        r.trace(stopped=True)
        show()
        r.give("desk", *terminal[1:])
    r.idle("desk")
    show()
    print(f"  desk #{r.id} {short(page['state'])} chars={len(page['text'])} dropped")


def pilot(c):
    pages = []
    instruction = "Write simply."
    c.ask("desk", instruction)
    desk_turn(c, instruction, pages, "Write a line about rain.",
              ["Rain", " taps", " twice."], ["done", 4])
    desk_turn(c, instruction, pages, "Make it quieter.", ["Rain", " whispers"],
              ["stop", ["text", " softly."], ["done", 2]])


def pressure(c):
    instruction = "Répète.\n保持空格"
    prompt = "Echo ‘a’\n twice?"
    parts = ["a", " ", "a", "\n\t", "💧", "e", "\u0301"] * 6
    for chunks, ready in ((parts, True), (["".join(parts)], False)):
        c.ask("desk", instruction)
        desk_turn(c, instruction, [], prompt, chunks, ["done", MAX], ready=ready)
    c.ask("desk", instruction)
    desk_turn(c, instruction, [], prompt, ["".join(parts)], ["stop", ["done", MAX]])


def failures(c):
    for end in (["failed", "quota: Δ\nsecond line"], ["eof"]):
        c.ask("desk", "Brief.")
        desk_turn(c, "Brief.", [], "Test", ["partial"], end)


class Contest:
    def __init__(self, c):
        self.c = c
        self.minutes = []
        self.audit = {}

    def show(self, pending=False):
        self.c.ask("show", "contest", minutes=self.minutes, pending=pending)
        for user, attempts in self.audit.items():
            self.c.ask("audit", user, pending=pending, **attempts)

    def say(self, user, said):
        self.user, self.said = user, said
        request = dict(prior=self.minutes.copy(), user=user, said=said)
        self.r = Round(self.c, ("say", user, said), request)
        attempts = self.audit.setdefault(user, {LEFT: [], RIGHT: []})
        self.rows = {}
        for side in SIDES:
            row = dict(said=said, previews=[], seal=None, outcome="live")
            attempts[side].append(row)
            self.rows[side] = row
        self.show()

    def wait(self):
        self.c.ask("next", "contest", result="pending")
        self.r.trace(pending=True)
        self.show(True)

    def gate(self, side, packet):
        self.wait()
        self.r.give(side, packet)
        self.show(True)
        self.r.unchanged()
        self.take(side, packet)

    def take(self, side, packet):
        self.c.ask("next", "contest", result=[side, packet])
        self.r.delivered[side] += 1
        row = self.rows[side]
        kind = packet[0]
        if kind == "preview":
            row["previews"].append(packet[1])
        elif kind == "seal":
            other = RIGHT if side == LEFT else LEFT
            self.rows[other]["outcome"] = "lost"
            self.r.gone.add(other)
            row["seal"] = packet[1:]
        elif kind == "end":
            caption, receipt = row["seal"]
            self.minutes.append(dict(user=self.user, said=self.said,
                                     caption=caption, receipt=receipt))
            row["outcome"] = ["won", packet[1]]
            self.r.gone.add(side)
        else:
            raise ValueError(packet)
        self.r.trace()
        self.show()
        if kind == "end":
            self.finish()

    def cancel(self):
        self.wait()
        self.c.ask("stop", "contest")
        for side, row in self.rows.items():
            if row["outcome"] == "live":
                row["outcome"] = "interrupted"
                self.r.gone.add(side)
        self.r.trace(stopped=True)
        self.show()
        for side, row in self.rows.items():
            if row["outcome"] == "interrupted":
                late = [] if row["seal"] else [["seal", "late", 1]]
                self.r.give(side, *late, ["end", 2])
        self.finish()

    def finish(self):
        self.r.idle("contest")
        self.show()
        print(f"  contest #{self.r.id} user={self.user} minutes={len(self.minutes)}",
              *(f"{side}={row['outcome']}" for side, row in self.rows.items()))


def witness(c):
    t = Contest(c)
    t.say(7, "yes")
    c.ask("audit", 9, pending=False, left=[], right=[])
    for side, text in ((LEFT, "NO"), (RIGHT, "sí"), (LEFT, ""), (RIGHT, "sí")):
        t.gate(side, ["preview", text])
    t.gate(RIGHT, ["seal", "Sí.", 0])
    t.r.give(LEFT, ["seal", "No.", 50], ["end", 51])
    t.gate(RIGHT, ["end", 8])

    t.say(9, "yes")
    t.gate(RIGHT, ["preview", "oui"])
    t.gate(LEFT, ["preview", "ja"])
    t.cancel()

    t.say(9, "yes")
    t.wait()
    seal = ["seal", "Ja!", MAX]
    t.r.give(RIGHT, ["seal", "Oui!", MAX - 1], ["end", 5])
    t.r.give(LEFT, seal)
    t.show(True)
    t.r.unchanged()
    t.take(LEFT, seal)
    t.gate(LEFT, ["end", 0])

    t.say(MAX, "yes\n\u0000🗣")
    t.gate(RIGHT, ["seal", "未発表", 99])
    t.cancel()

    t.say(MAX - 1, "yes\n\u0000🗣")
    # Left's ready preview precedes Right's Seal. A prefetched Seal cannot
    # beat a newly ready Left Seal on the next call either.
    t.r.give(RIGHT, ["seal", "lost", 0])
    t.r.give(LEFT, ["preview", "word?"])
    t.take(LEFT, ["preview", "word?"])
    t.r.give(LEFT, ["seal", " Words.\n", MAX - 1], ["end", MAX])
    t.take(LEFT, ["seal", " Words.\n", MAX - 1])
    t.take(LEFT, ["end", MAX])

    t.say(7, "again")
    t.wait()
    t.r.give(RIGHT, *(["preview", f"unseen {n}"] for n in range(12)))
    t.r.give(LEFT, ["seal", "immediate", 1], ["end", 3])
    t.take(LEFT, ["seal", "immediate", 1])
    t.take(LEFT, ["end", 3])


def main():
    if len(sys.argv) != 3 or not all(map(os.path.isabs, sys.argv[1:])):
        print("usage: python3 -I operator.py /absolute/console /absolute/scratch", file=sys.stderr)
        return 2
    binary, parent = sys.argv[1:]
    for case in (pilot, pressure, failures, witness):
        c = Console()
        try:
            with tempfile.TemporaryDirectory(dir=parent, prefix="operator-") as cwd:
                c.run(binary, cwd, case)
        except Exception as exc:
            category = ("observation" if isinstance(exc, Mismatch) else
                        "transport" if isinstance(exc, (OSError, subprocess.SubprocessError,
                                                         json.JSONDecodeError, UnicodeError)) else
                        "operator")
            print(f"FAIL {case.__name__} [{category}] #{c.step} {c.last}: "
                  f"{type(exc).__name__}: {str(exc)[:1100]} stderr={short(bytes(c.err))}",
                  file=sys.stderr)
            return 1
        print("PASS", case.__name__, f"({c.step} replies)", flush=True)
    print("OPERATOR PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
