#!/usr/bin/env python3
"""Measures the page in Rig's window, on the screen it is on: measure.py WINDOW. Needs a window built with `inspect`.

Keys go through Chromium as those of a keyboard do, from its own first process on. What the desktop
adds before and after that is not in it. Leave mouse and keyboard alone meanwhile, about two minutes."""
import base64
import json
import os
from pathlib import Path
import socket
import statistics
import struct
import subprocess as sp
import sys
import time
import urllib.request

PORT = 9333


class Tool:
    """One target of Chromium's debugging protocol."""
    def __init__(self, url):
        path = url.split(str(PORT), 1)[1]
        self.it = socket.create_connection(('127.0.0.1', PORT), 30)
        self.it.sendall(f'GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
                        f'Sec-WebSocket-Key: {base64.b64encode(os.urandom(16)).decode()}\r\nSec-WebSocket-Version: 13\r\n\r\n'.encode())
        self.wire = self.it.makefile('rb')
        while self.wire.readline().strip():
            pass
        self.count = 0

    def send(self, method, **params):
        self.count += 1
        data = json.dumps({'id': self.count, 'method': method, 'params': params}).encode()
        size = struct.pack('!BH', 254, len(data)) if 125 < len(data) < 65536 else struct.pack('!BQ', 255, len(data)) if len(data) > 125 else bytes([128 | len(data)])
        self.it.sendall(b'\x81' + size + b'\0\0\0\0' + data)
        return self.count

    def ask(self, method, **params):
        mine = self.send(method, **params)
        while True:
            _, size = self.wire.read(2)
            size &= 127
            if size > 125:
                size = struct.unpack('!H', self.wire.read(2))[0] if size == 126 else struct.unpack('!Q', self.wire.read(8))[0]
            said = json.loads(self.wire.read(size))
            if said.get('id') == mine:
                if 'error' in said:
                    raise RuntimeError(said['error'])
                return said['result']

    def run(self, script):
        said = self.ask('Runtime.evaluate', expression=script, awaitPromise=True, returnByValue=True)
        if 'exceptionDetails' in said:
            raise RuntimeError(said['exceptionDetails'])
        return said['result'].get('value')


def targets():
    with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/json', timeout=3) as it:
        return json.load(it)


def until(holds, seconds=40):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            it = holds()
            if it:
                return it
        except (OSError, RuntimeError, IndexError, StopIteration):
            pass
        time.sleep(.02)
    raise TimeoutError(holds)


def tree(root):
    parents = {}
    for it in Path('/proc').iterdir():
        if it.name.isdigit():
            try:
                parents[int(it.name)] = int((it/'stat').read_text().rsplit(')', 1)[1].split()[1])
            except OSError:
                pass
    all = {root}
    while more := {pid for pid, parent in parents.items() if parent in all and pid not in all}:
        all |= more
    return all


def memory(root):
    total = 0
    for pid in tree(root):
        try:
            total += sum(int(line.split()[1]) for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines() if line.startswith('Pss:'))
        except OSError:
            pass
    return round(total/1024)


def ticks(root):
    total = 0
    for pid in tree(root):
        try:
            total += sum(map(int, Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[11:13]))
        except OSError:
            pass
    return total


def spread(values):
    values = sorted(values)
    at = lambda part: round(values[min(len(values) - 1, int(part*len(values)))], 1)
    return f'median {at(.5)}, 95 of 100 below {at(.95)}, most {at(1)} ({len(values)} times)' if values else 'nothing'


def start(window):
    """Starts the window, and gives it, its two targets and how long it took until the conversation was there."""
    began = time.monotonic()
    child = sp.Popen([window], stdout=sp.DEVNULL, stderr=sp.DEVNULL)
    def frame():
        return Tool(next(it for it in targets() if '.localhost' in it['url'])['webSocketDebuggerUrl'])
    page = until(lambda: Tool(next(it for it in targets() if it['type'] == 'page')['webSocketDebuggerUrl']))
    inner = until(frame)
    until(lambda: inner.run("document.querySelectorAll('.chat:not([hidden]) > *').length > 0"))
    inner.run('new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))')
    return child, page, inner, time.monotonic() - began


def look(inner, name):
    inner.run(f"[...document.querySelectorAll('#agents button')].find(it => it.innerText.includes({json.dumps(name)})).click()")
    time.sleep(2.5)


def keys(page, inner, count=120):
    inner.run("""window.took = []; window.pressed ??= addEventListener('keydown', event => {
      const then = event.timeStamp
      requestAnimationFrame(() => { const { port1, port2 } = new MessageChannel(); port1.onmessage = () => took.push(performance.now() - then); port2.postMessage(0) })
    }, true) ?? true; document.querySelector('textarea:not([hidden])').focus()""")
    for i in range(count):
        letter = 'the quick brown fox '[i % 20]
        page.ask('Input.dispatchKeyEvent', type='keyDown', key=letter, text=letter, windowsVirtualKeyCode=ord(letter.upper()))
        page.ask('Input.dispatchKeyEvent', type='keyUp', key=letter, windowsVirtualKeyCode=ord(letter.upper()))
        time.sleep(.09)
    time.sleep(.3)
    took = inner.run('took')
    inner.run("{ const box = document.querySelector('textarea:not([hidden])'); box.value = ''; box.dispatchEvent(new InputEvent('input', { bubbles: true })) }")
    return took


GAPS = """window.gaps = []; window.goes = true; { let last = performance.now(); const next = () => { const now = performance.now(); gaps.push(now - last); last = now; if (goes) requestAnimationFrame(next) }; requestAnimationFrame(next) }"""
DESKTOP = """(async seconds => {
  const canvas = Object.assign(document.createElement('canvas'), { width: 1280, height: 800, style: 'position:fixed;inset:0;width:100%;height:100%;z-index:9' })
  document.body.append(canvas)
  const [made, pen] = [new OffscreenCanvas(1280, 800), canvas.getContext('2d')]
  const draws = made.getContext('2d')
  const pictures = []
  for (let i = 0; i < 30; i++) {
    draws.fillStyle = '#f4f1ea'; draws.fillRect(0, 0, 1280, 800)
    for (let y = 0; y < 48; y++) { draws.fillStyle = y % 7 ? '#333' : '#1a6'; draws.font = '14px monospace'; draws.fillText(`${y + i} const cursor = session.read(after) // what an agent would see on its desktop ${y * i}`, 20, 20 + y * 16) }
    draws.fillStyle = '#c33'; draws.fillRect(40 + i * 38, 300, 160, 120)
    pictures.push(await made.convertToBlob({ type: 'image/jpeg', quality: .8 }))
  }
  let [shown, late, busy] = [0, 0, false]
  const took = []
  const clock = setInterval(async () => {
    if (busy) { late++; return }
    busy = true
    const from = performance.now()
    const picture = await createImageBitmap(pictures[shown % 30])
    pen.drawImage(picture, 0, 0); picture.close()
    took.push(performance.now() - from); shown++; busy = false
  }, 1000 / 30)
  await new Promise(done => setTimeout(done, seconds * 1000))
  clearInterval(clock); canvas.remove()
  return { shown, late, took, size: pictures[0].size }
})"""


def main():
    window = sys.argv[1]
    said = []
    def say(what, value):
        said.append(f'{what}: {value}')
        print(said[-1], flush=True)
    took = []
    for i in range(5):
        child, page, inner, ms = start(window)
        took.append(ms*1000)
        if i < 4:
            page.send('Browser.close')
            child.wait(15)
            time.sleep(1)
    say('start until the conversation is there, ms', spread(took))
    look(inner, 'stock list')
    say('key to paint, short conversation, ms', spread(keys(page, inner)))
    say('memory, short conversation, MB', memory(child.pid))
    look(inner, 'long conversation')
    for _ in range(6):
        inner.run("document.getElementById('log').scrollTop = 0")
        time.sleep(.5)
    inner.run("document.getElementById('log').scrollTop = 1e9")
    time.sleep(1)
    say('rows of the long one that are here', inner.run("document.querySelectorAll('.chat:not([hidden]) > *').length"))
    say('key to paint, long conversation, ms', spread(keys(page, inner)))
    inner.run("{ const box = document.querySelector('textarea:not([hidden])'); box.value = 'a long answer'; box.dispatchEvent(new InputEvent('input', { bubbles: true })); document.getElementById('send').click() }")
    time.sleep(2)
    inner.run(GAPS)
    for i in range(480):
        page.send('Input.dispatchMouseEvent', type='mouseWheel', x=640, y=400, deltaX=0, deltaY=-90 if i % 120 < 60 else 90)
        time.sleep(1/60)
    say('scrolling while it answers, ms between pictures', spread(inner.run('goes = false; gaps')))
    say('memory while it answers, MB', memory(child.pid))
    time.sleep(8)
    inner.run(GAPS)
    before = ticks(child.pid)
    it = inner.run(f'{DESKTOP}(10)')
    used = (ticks(child.pid) - before)/os.sysconf('SC_CLK_TCK')/10*100
    say("an agent's desktop, 1280x800, 30 a second for 10 s", f'{it["shown"]} shown, {it["late"]} left out, {it["size"]//1024} KB each')
    say('  ms to unpack and draw one', spread(it['took']))
    say('  ms between pictures of the screen', spread(inner.run('goes = false; gaps')))
    say('  processor, % of one core', round(used))
    time.sleep(2)
    before = ticks(child.pid)
    time.sleep(10)
    say('processor at rest, % of one core', round((ticks(child.pid) - before)/os.sysconf('SC_CLK_TCK')/10*100, 1))
    say('memory at the end, MB', memory(child.pid))
    say('size of the window, and the scale', inner.run('[parent === window ? 0 : innerWidth, innerHeight, devicePixelRatio].join(" ")'))
    (Path(__file__).resolve().parent/'measured.txt').write_text('\n'.join(said) + '\n')
    page.send('Browser.close')
    child.wait(15)


if __name__ == '__main__':
    main()
