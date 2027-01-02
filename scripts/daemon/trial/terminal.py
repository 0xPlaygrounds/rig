"""A controlling PTY, with no display, to observe when the first key is drawn."""
import fcntl
import os
import pty
import select
import struct
import termios
import time


class Terminal:
    def __init__(self, package, *args):
        started = time.monotonic()
        self.pid, self.fd = pty.fork()
        if not self.pid:
            fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack('HHHH', 32, 120, 0, 0))
            os.execve(package / 'run', ['run', *args], {'TERM':'xterm-256color', 'LANG':'C.UTF-8'})
        self.until(b'qwen3')
        self.frame = time.monotonic()-started
        os.write(self.fd,b'Z')
        self.until(b'Z')
        self.ready = time.monotonic()-started
        print('PTY first key ms', round(self.ready*1000), self.pid, flush=True)

    def until(self, marker):
        data=b''
        end=time.monotonic()+35
        while time.monotonic()<end:
            if select.select([self.fd],[],[],.25)[0]:
                try:
                    data += os.read(self.fd,65536)
                except OSError:
                    break
                if marker in data:
                    return
        raise RuntimeError((marker, data[:480], data[-680:]))

    def close(self):
        os.close(self.fd)
        end=time.monotonic()+12
        while time.monotonic()<end:
            if os.waitpid(self.pid,os.WNOHANG)[0]:
                return
            time.sleep(.05)
        raise TimeoutError('launcher after PTY hangup')
