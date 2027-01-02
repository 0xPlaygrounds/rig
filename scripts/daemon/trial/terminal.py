"""A controlling PTY, with no display, to observe when the first key is drawn."""
import fcntl
import os
import pty
import re
import select
import struct
import signal
import subprocess as sp
import termios
import time


class Terminal:
    def __init__(self, package, *args, choose=None, measure=False):
        started = time.monotonic()
        self.pid, self.fd = pty.fork()
        if not self.pid:
            signal.signal(signal.SIGHUP,signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_UNBLOCK,[signal.SIGHUP])
            fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack('HHHH', 32, 120, 0, 0))
            os.execve(package / 'run', ['run', *args], {'TERM':'xterm-256color', 'LANG':'C.UTF-8'})
        os.set_inheritable(self.fd,False)
        if choose is not None:
            choices=self.until(b'Session number:')
            choice=re.search(rb'(?m)^([0-9]+): '+re.escape(choose.encode())+rb'\r?$',choices)
            assert choice, choices
            os.write(self.fd,choice.group(1)+b'\r')
        self.until(b'qwen3')
        if not measure:
            return
        self.frame = time.monotonic()-started
        # The model label can precede the launcher's input-ready mark.
        # Probe at the same cadence in both arms. Never submit the letters.
        for probes in range(1,251):
            os.write(self.fd,b'Z')
            if select.select([self.fd],[],[],.020)[0] and b'Z' in os.read(self.fd,65536):
                break
            time.sleep(max(0,started+self.frame+probes*.020-time.monotonic()))
        else:
            raise RuntimeError('no key painted in five seconds')
        self.ready = time.monotonic()-started
        print('PTY first key ms', round(self.ready*1000), 'frame ms', round(self.frame*1000), 'probes', probes, self.pid, flush=True)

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
                    return data
        raise RuntimeError((marker, data[:480], data[-680:]))

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd=None
        end=time.monotonic()+12
        while time.monotonic()<end:
            if os.waitpid(self.pid,os.WNOHANG)[0]:
                return True
            time.sleep(.05)
        sp.run(['ps','-eo','pid,ppid,pgid,sid,tpgid,tty,stat,pcpu,wchan,comm'])
        return False
