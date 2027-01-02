#!/usr/bin/env python3
"""Whether Rig's window takes the place that a tiling desktop gives it, and the page follows: tiled.py WIDTH HEIGHT.

Run it on the desktop of desk.sh, beside a window built with `inspect`."""
import json
import subprocess as sp
import sys
import time
from measure import Tool, targets, until


def sway(*asked):
    return json.loads(sp.run(['swaymsg', '-r', *asked], stdout=sp.PIPE, check=True).stdout)


def window():
    def all(node):
        yield node
        for under in node['nodes'] + node['floating_nodes']:
            yield from all(under)
    return next(it for it in all(sway('-t', 'get_tree')) if it.get('app_id') == 'rig-window')


def main():
    wide, high = map(int, sys.argv[1:])
    page = until(lambda: Tool(next(it for it in targets() if it['type'] == 'page')['webSocketDebuggerUrl']))
    bad = 0
    def says(what, size):
        nonlocal bad
        time.sleep(1.5)
        it = window()
        rect = [it['rect']['width'], it['rect']['height']]
        inner = page.run('[innerWidth, innerHeight]')
        good = it['type'] == 'con' and rect == size and inner == size
        bad += not good
        print('PASS' if good else 'WRONG', f'{what}: {"tiled" if it["type"] == "con" else "floats"}, window {rect}, page {inner}, wanted {size}', flush=True)
    says('alone', [wide, high])
    other = sp.Popen(['foot', 'sleep', '60'], stdout=sp.DEVNULL, stderr=sp.DEVNULL)
    says('beside another', [wide//2, high])
    other.kill()
    says('alone again', [wide, high])
    sway('[app_id="rig-window"] floating enable, resize set 700 500')
    time.sleep(1)
    it = window()
    inner = page.run('[innerWidth, innerHeight]')
    good = inner == [700, 500]
    bad += not good
    print('PASS' if good else 'WRONG', f'made smaller by hand: window {it["rect"]["width"]}x{it["rect"]["height"]}, page {inner}', flush=True)
    sys.exit(bad)


main()
