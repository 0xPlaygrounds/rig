"""Fixed sessions at the same local socket used by a plugin. Real daemons and pairing."""
import base64
import json
import os
import socket
import struct
import subprocess
import threading
import time
import zlib
from pathlib import Path

from lab import LAB, Machine
from terminal import connect, send


def machine(name):
    node = Machine(name)
    # Public test identities only, inside the throwaway loopback lab. The page
    # seeds both the border and helper portraits from the machine identity.
    folder = node.home/'node/self'
    folder.mkdir(parents=True, mode=0o700)
    folder.parent.chmod(0o700)
    key = name.encode().ljust(32, b'.')
    public = subprocess.check_output(['openssl', 'pkey', '-inform', 'der', '-pubout', '-outform', 'der'],
        input=bytes.fromhex('302e020100300506032b657004220420') + key)[-32:]
    for file, data in [('identity', json.dumps(dict(name=name, id=public.hex())).encode()), ('key', key), ('peers', b'[]')]:
        (folder/file).write_bytes(data)
        (folder/file).chmod(0o600)
    node.identity = public.hex()
    return node


def picture():
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind+data))
    pixels = (b'\0' + b'\xff\x80\x20'*40 + b'\x22\x33\x55'*40)*50
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB',80,50,8,2,0,0,0))
    return base64.b64encode(png + chunk(b'IDAT',zlib.compress(pixels)) + chunk(b'IEND',b''))


def start():
    for name in ['lookup','seed/rig/project','seed/rig/target']:
        (LAB/name).mkdir(parents=True)
    (LAB/'seed/rig/settings.toml').touch()
    (LAB/'rig').symlink_to(Path('target/debug/rig').resolve())
    a, b = machine('alpha'), machine('bravo')
    # Fixed pairing IDs too: the remote session's border depends on them.
    for node, peer in [(a,b),(b,a)]:
        pin = dict(id=peer.identity,pairing=peer.identity[:32],added='2027-01-02',complete=True)
        (node.home/'node/self/peers').write_text(json.dumps([[peer.name,pin]]))
        node.start()
    return a, b


def row(i, text, kind='agent', **extra):
    return dict(id=str(i), kind=kind, text=text, **extra)


class Owner:
    def __init__(self, node, old=False):
        self.name, self.old = node.name, old
        self.trace = []
        self.rev = 0
        self.scene('idle', [row(1,'Old owner' if old else 'Ready')])
        self.socket = connect(node.home)
        self.socket.settimeout(None)
        info = dict(id=self.name, start='fixed', incarnation='run', pid=os.getpid(), agents=self.agents)
        flags = {} if old else dict(commands=91|4|512|1024|32, about=True, settings=True, closes=True, continues=True)
        send(self.socket, dict(protocol=1,owner=info,**flags))
        threading.Thread(target=self.serve, daemon=True).start()
        if not old:
            server = socket.socket(socket.AF_UNIX)
            server.bind(str(node.home/f'node/desktop-{os.getpid()}'))
            server.listen()
            threading.Thread(target=self.desktop,args=(server,),daemon=True).start()

    def scene(self, state, rows, helpers=False):
        self.rows = rows
        self.agents = [dict(agent='main',title='Archive' if self.old else 'Atlas',state=state)]
        if helpers:
            self.agents.append(dict(agent='child',title='Scout',state='working'))
        self.rev += 1
        self.stale = self.image = False
        self.question = self.live = self.picker = None

    def desktop(self, server):
        while True:
            with server.accept()[0] as stream:
                request = json.load(stream.makefile('rb'))
                self.trace.append({'Desktop': request})
                if self.image:
                    if request[-1]: time.sleep(.2)
                    try: stream.sendall(struct.pack('<Q',1) + (b'' if request[-1] else picture()))
                    except BrokenPipeError: pass

    def serve(self):
        for data in self.socket.makefile('rb'):
            _, req = json.loads(data)
            self.trace.append(req)
            send(self.socket, self.reply(req['op'], req['target']['agent']))

    def reply(self, op, who):
        if op in ('List','ListAbout'):
            return dict(Agents=dict(session=self.name,agents=self.agents))
        tag, body = next(iter(op.items()))
        if tag == 'Command':
            cmd = body['command']
            what = cmd['op']
            if what == 'answer': self.question = None
            if what == 'run':
                self.picker = dict(id='wood',revision='one',title='Choose a tree',items=[dict(id='ash',label='Ash')])
            if what == 'choose': self.picker = None
            values = dict(status={},terminal=dict(terminal=None),picker=dict(picker=self.picker),choose={},
                image=dict(data=picture().decode(),kind='image/png',more=False),tree=dict(agents=[dict(agent='child',of='main')]), writing=dict(keys={},before=[]),
                work=dict(calls=[self.live] if self.live else [],finished=[]), question=dict(question=self.question),
                commands=dict(commands=[dict(name='/help',args=False,help='List commands')]),
                model_options=dict(model='local/cedar',models=['local/cedar','local/pine']),
                run=dict(notices=[]),answer={})
            return dict(Command=dict(ok=values[what])) if what in values else dict(Rejected='Invalid')
        if tag == 'Settings':
            return dict(Settings=dict(revision='b',sections=[dict(name='View',fields=[dict(path=['theme','size'],value=14)])]))
        if tag == 'Submit':
            self.scene('done', self.rows+[row('sent',body['text'],'user',sent=body['id'])])
            return dict(Accepted=dict(through=dict(run='fixed',at=self.rev)))
        if tag == 'Read':
            if self.stale: return dict(Rejected='Stale')
            rows = self.rows if who=='main' else [row('child','Scouting')]
            cursor = dict(run='fixed',at=self.rev)
            if body.get('after') == cursor:
                return dict(Delta=dict(through=cursor,turn=None,at=len(rows),rows=[]))
            return dict(Snapshot=dict(through=cursor,turn=None,first=0,rows=rows))
        return dict(Rejected='Invalid')
