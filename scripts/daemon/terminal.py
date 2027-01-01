"""One operation on the local node, one reply."""
import json
import os
from pathlib import Path
import socket
import sys


def connect(home):
    stream = socket.socket(socket.AF_UNIX)
    stream.settimeout(15)
    stream.connect(str(home/'node/control.sock'))
    return stream


def send(stream, value):
    stream.sendall(json.dumps(value).encode() + b'\n')


def ask(home, value):
    with connect(home) as stream:
        send(stream, value)
        return json.loads(stream.makefile('rb').readline())


if __name__ == '__main__':
    print(json.dumps(ask(Path(os.environ['RIG_HOME']), json.loads(sys.stdin.readline()))))
