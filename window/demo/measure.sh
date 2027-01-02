#!/bin/sh
# Measures the same for about two minutes. Leave keyboard and mouse alone meanwhile.
cd "$(dirname "$0")" && exec python3 demo.py ./measure.py ./rig-window-measure
