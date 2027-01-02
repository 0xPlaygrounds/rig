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

    def displayed(self, text):
        # Ratatui writes only cells that changed, even within the status word.
        import pyte
        screen=pyte.Screen(120,32)
        stream=pyte.ByteStream(screen)
        stream.feed(self.data)
        end=time.monotonic()+35
        while time.monotonic()<end:
            if text in '\n'.join(screen.display):
                return
            if select.select([self.fd],[],[],.25)[0]:
                try:
                    chunk=os.read(self.fd,65536)
                except OSError:
                    break
                self.data+=chunk
                stream.feed(chunk)
        raise RuntimeError((text,screen.display))

    def quit(self):
        # The first frame can precede the holder's input-ready signal.
        for count in range(1,101):
            self.send(b'Z')
            if select.select([self.fd],[],[],.1)[0] and b'Z' in os.read(self.fd,65536):
                self.send(b'\x7f'*count)
                break
        else:
            raise RuntimeError('terminal did not accept a key')
        self.send(b'/quit\r')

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
