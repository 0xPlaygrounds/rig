#!/usr/bin/env python3
"""A keyboard on the screen that KWin starts and that only notes what is asked of it.

Notes go to $FINGER/keyboard as JSON lines. It writes what is in $FINGER/write, as [KIND, TEXT...]."""
import json
import mmap
import os
import select
import sys
import time
sys.path.insert(0, os.environ['FINGER'])
from pywayland.client import Display
from proto.wayland import WlCompositor, WlOutput, WlShm
from proto.input_method_unstable_v1 import ZwpInputMethodV1, ZwpInputPanelV1

FOLDER = os.environ['FINGER']
WIDE, HIGH = 1280, int(os.environ.get('KEYS_HIGH', '400'))
out = open(f'{FOLDER}/keyboard', 'a', buffering=1)
note = lambda what, *more: out.write(json.dumps([round(time.time() * 1000), what, *more]) + '\n')
display = Display(); display.connect()
bound, now = {}, dict(context=None, serial=0)


def found(registry, number, name, version):
    for kind in (WlCompositor, WlOutput, WlShm, ZwpInputMethodV1, ZwpInputPanelV1):
        if name == kind.name and name not in bound:
            bound[name] = registry.bind(number, kind, min(version, kind.version))


def shows(it):
    """With a window of its own each time, as a keyboard made with Qt has it."""
    for old in reversed(now.pop('window', ())):
        old.destroy()
    if it:
        surface = bound['wl_compositor'].create_surface()
        now['window'] = [surface]
        bound['zwp_input_panel_v1'].get_input_panel_surface(surface).set_toplevel(bound['wl_output'], 0)
        surface.attach(buffer, 0, 0); surface.damage(0, 0, WIDE, HIGH); surface.commit()


def starts(_, context):
    now.update(context=context, serial=0)
    note('comes')
    shows(True)
    context.dispatcher['commit_state'] = lambda _, serial: now.update(serial=serial)
    context.dispatcher['surrounding_text'] = lambda _, text, cursor, anchor: note('around', text, cursor, anchor)
    context.dispatcher['content_type'] = lambda _, hint, purpose: note('kind', hint, purpose)
    context.dispatcher['reset'] = lambda _: note('reset')


def ends(_, context):
    note('goes')
    shows(False)
    now['context'] = None
    context.destroy()


registry = display.get_registry()
registry.dispatcher['global'] = found
display.roundtrip()
note('bound', sorted(bound))
method = bound['zwp_input_method_v1']
method.dispatcher['activate'], method.dispatcher['deactivate'] = starts, ends
size = WIDE * HIGH * 4
fd = os.memfd_create('keys'); os.ftruncate(fd, size)
mmap.mmap(fd, size)[:] = bytes((200, 120, 60, 255)) * (WIDE * HIGH)
buffer = bound['wl_shm'].create_pool(fd, size).create_buffer(0, WIDE, HIGH, WIDE * 4, WlShm.format.xrgb8888.value)
display.roundtrip()
while True:
    display.flush()
    if select.select([display.get_fd()], [], [], .03)[0]:
        if display.dispatch(block=True) < 0:
            break
    todo = f'{FOLDER}/write'
    if os.path.exists(todo):
        kind, *more = json.load(open(todo)); os.remove(todo)
        context, serial = now['context'], now['serial']
        note('writes' if context else 'cannot write', kind, *more)
        if context and kind == 'text':
            context.commit_string(serial, more[0])
        if context and kind == 'composing':
            context.preedit_cursor(len(more[0].encode()))
            context.preedit_string(serial, more[0], more[0])
        if context and kind == 'deletes':
            context.delete_surrounding_text(-more[0], more[0])
            context.commit_string(serial, '')
        if context and kind == 'key':
            for state in (1, 0):
                context.keysym(serial, round(time.monotonic() * 1000) & 0xffffffff, more[0], state, 0)
