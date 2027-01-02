"""A controlling PTY, with no display, to exercise real hangups and terminal takeover."""
import fcntl
import os
import pty
import select
import struct
import signal
import subprocess as sp
import termios
import time


class Terminal:
    def __init__(self, machine, work, *args):
        self.pid, self.fd = pty.fork()
        if not self.pid:
            signal.signal(signal.SIGHUP,signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_UNBLOCK,[signal.SIGHUP])
            fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack('HHHH', 32, 120, 0, 0))
            os.chdir(work)
            os.execve(machine.env['CROSS_RIG'], ['rig', *args], {**machine.env, 'TERM':'xterm-256color', 'LANG':'C.UTF-8'})
        os.set_inheritable(self.fd,False)
        self.data = b''

    def send(self, text):
        os.write(self.fd, text)

    def until(self, marker):
        data=self.data
        end=time.monotonic()+35
        while time.monotonic()<end:
            if select.select([self.fd],[],[],.25)[0]:
                try:
                    data += os.read(self.fd,65536)
                except OSError:
                    break
                if marker in data:
                    self.data = data
                    return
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
