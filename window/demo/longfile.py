#!/usr/bin/env python3
"""Typing and scrolling in Rig's window beside a file of 6000 lines and an answer of much code: longfile.py WINDOW. Needs a window built with `inspect`, and `rig` beside it."""
import json
import os
from pathlib import Path
import sys
import time
import demo
import measure

ROOT = Path(__file__).resolve().parents[2]
SOURCE = '\n'.join(p.read_text() for p in sorted((ROOT/'crates/rig-nodes/src').rglob('*.rs')))
FILE = '\n'.join(SOURCE.split('\n')[:6000])


def main():
    real = demo.sessions
    def sessions():
        all = real()
        read = lambda id, text: demo.row(id, 'tool', text, call=dict(tool='read', arguments=json.dumps(dict(path='src/all.rs')), status='done'))
        all[0].agents[0].rows = [demo.row('1', 'user', 'Read it all'), read('2', FILE)]
        blocks = FILE.split('\n')
        all[2].agents[0].rows = [demo.row(f'a{i}', 'agent', '```rust\n' + '\n'.join(blocks[i*60:i*60 + 60]) + '\n```') for i in range(80)]
        return all
    demo.sessions = sessions
    os.environ.update(demo.ENV) # the window opens the node of this home
    with demo.up():
        child, page, inner, _ = measure.start(sys.argv[1])
        say = lambda what, value: print('SAID', what, value, flush=True)
        for name, where in (('a file of 6000 lines', 'website'), ('80 blocks of 60 lines', 'stock list')):
            measure.look(inner, where)
            inner.run("document.querySelectorAll('.chat:not([hidden]) .whole').forEach(it => it.click())")
            time.sleep(3)
            inner.run("document.querySelectorAll('.chat:not([hidden]) .head[aria-expanded=false]').forEach(it => it.click())")
            time.sleep(4)
            say(f'{name}: letters on the page', inner.run("document.querySelector('.chat:not([hidden])').textContent.length"))
            say(f'{name}: colored pieces', inner.run("[...CSS.highlights.values()].reduce((sum, it) => sum + it.size, 0)"))
            say(f'{name}: key to paint, ms', measure.spread(measure.keys(page, inner, 60)))
            inner.run("document.getElementById('log').scrollTop = 0")
            time.sleep(1)
            inner.run(measure.GAPS)
            for _ in range(240):
                page.send('Input.dispatchMouseEvent', type='mouseWheel', x=640, y=400, deltaX=0, deltaY=240)
                time.sleep(1/60)
            say(f'{name}: scrolling, ms between pictures', measure.spread(inner.run('goes = false; gaps')))
            say(f'{name}: colored pieces after it', inner.run("[...CSS.highlights.values()].reduce((sum, it) => sum + it.size, 0)"))
        say('memory, MB', measure.memory(child.pid))
        page.send('Browser.close')
        child.wait(15)


main()
