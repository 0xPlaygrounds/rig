#!/bin/sh
# Opens the window on a node of its own with made-up sessions. All of it is in this folder.
cd "$(dirname "$0")" && exec python3 demo.py ./rig-window-cef
