"""The keys and the mouse of an X server, a JSON list per line, and a line back once the server has it.

  ["windows"]                 the ids of the windows one can see
  ["front", id, w, h]         puts a window in front, at the corner, with the keys
  ["keys", names, ...]        presses each list of names together
  ["move", x, y]  ["click"]  ["wheel", notches]   down, or up if negative
"""
import json
import sys

from Xlib import X, XK, display
from Xlib.ext import xtest

screen = display.Display()
root = screen.screen().root


def windows():
    found = []
    for child in root.query_tree().children:
        try:
            size, state = child.get_geometry(), child.get_attributes().map_state
        except Exception:
            continue
        if state == X.IsViewable and size.width > 300 and size.height > 300:
            found.append(child.id)
    return found


def front(window, width, height):
    window = screen.create_resource_object("window", window)
    window.configure(x=0, y=0, width=width, height=height, stack_mode=X.Above)
    window.set_input_focus(X.RevertToParent, X.CurrentTime)


def keys(*chords):
    for names in chords:
        codes = [screen.keysym_to_keycode(XK.string_to_keysym(name)) for name in names]
        if 0 in codes:
            raise ValueError(f"no such key: {names}")
        for kind, order in ((X.KeyPress, codes), (X.KeyRelease, codes[::-1])):
            for code in order:
                xtest.fake_input(screen, kind, code)


def button(number, times=1):
    for _ in range(times):
        for kind in (X.ButtonPress, X.ButtonRelease):
            xtest.fake_input(screen, kind, number)


ACTS = {
    "windows": windows, "front": front, "keys": keys,
    "move": lambda x, y: xtest.fake_input(screen, X.MotionNotify, x=round(x), y=round(y)),
    "click": lambda: button(1),
    "wheel": lambda notches: button(5 if notches > 0 else 4, abs(notches)),
}
for line in sys.stdin:
    try:
        name, *rest = json.loads(line)
        value = ACTS[name](*rest)
        screen.sync()
        answer = {"value": value}
    except Exception as error:
        answer = {"error": str(error)}
    print(json.dumps(answer), flush=True)
