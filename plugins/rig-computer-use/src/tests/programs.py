"""An editor, a calculator and pads for the tests: windows of a common toolkit that hold what they are
given, and write where on them things are. `programs.py editor FILE`, `programs.py calculator FILE` or
`programs.py red FILE`: a pad is all of a screen in its colour, and writes down what is done to it.
"""

import json
import os
import sys
import time

os.environ["GDK_BACKEND"] = "wayland"
import gi

gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import Gdk, GLib, Gtk

kind, file = sys.argv[1:]
# The glow of the fox is told by its colour, which light behind it would hide.
colours = Gtk.CssProvider()
colours.load_from_data(b"* { background: #181818; color: #dddddd; }")
Gtk.StyleContext.add_provider_for_screen(
    Gdk.Screen.get_default(), colours, Gtk.STYLE_PROVIDER_PRIORITY_USER
)
window = Gtk.Window(title=f"{kind} {os.path.basename(file)}")
window.set_decorated(False)
window.connect("destroy", Gtk.main_quit)
parts = {}


def write(path, text):
    with open(path + ".new", "w") as new:
        new.write(text)
    os.rename(path + ".new", path)


def tell():
    # The window too, by whose size a reader knows whether it has yet the one it was given.
    places = {"window": [0, 0, window.get_allocated_width(), window.get_allocated_height()]}
    for name, part in parts.items():
        x, y = part.translate_coordinates(window, 0, 0)
        places[name] = [x, y, part.get_allocated_width(), part.get_allocated_height()]
    write(file + ".places", json.dumps(places))


if kind == "editor":
    text = Gtk.TextView(monospace=True)
    words = text.get_buffer()
    words.set_text(open(file).read())
    parts["text"] = text

    def key(_, event):
        if event.keyval == Gdk.KEY_s and event.state & Gdk.ModifierType.CONTROL_MASK:
            write(file, words.get_text(*words.get_bounds(), True))
            return True
        return False

    text.connect("key-press-event", key)
    inside = Gtk.ScrolledWindow()
    # So that it scrolls at once.
    inside.set_kinetic_scrolling(False)
    parts["text"] = inside
    inside.add(text)
elif kind in ("red", "green"):
    colours.load_from_data(
        b"* { background: linear-gradient(white, white) 0 0 / 200px 200px no-repeat, %s; }" % kind.encode()
    )
    if "PAD_FILLS" in os.environ:
        window.fullscreen()
    inside = Gtk.EventBox(can_focus=True)
    inside.add_events(Gdk.EventMask.ALL_EVENTS_MASK)

    def note(*what):
        with open(file, "a") as notes:
            print(*what, file=notes)
        with open(file + ".times", "a") as times:
            print(time.time(), file=times)

    def at(event):
        return round(event.x), round(event.y)

    inside.connect("button-press-event", lambda _, it: note("down", *at(it)))
    inside.connect("button-release-event", lambda _, it: note("up", *at(it)))
    inside.connect("scroll-event", lambda _, it: note("scroll", *at(it)))
    window.connect("key-press-event", lambda _, it: note("key", it.string))
else:
    shown = Gtk.Label(label="")
    inside = Gtk.Grid(column_homogeneous=True, row_homogeneous=True)
    inside.attach(shown, 0, 0, 4, 1)

    def press(_, name):
        now = shown.get_text()
        if name == "=":
            now = str(eval(now.replace("×", "*")))
        else:
            now = "" if name == "C" else now + name
        shown.set_text(now)
        write(file, now)

    # The + is in the corner where the fox sits.
    for place, name in enumerate("789×456-123=0C.+"):
        button = Gtk.Button(label=name, hexpand=True, vexpand=True)
        button.connect("clicked", press, name)
        inside.attach(button, place % 4, place // 4 + 1, 1, 1)
        parts[name] = button

window.add(inside)
window.connect_after("size-allocate", lambda *_: GLib.idle_add(tell))
window.show_all()
Gtk.main()
