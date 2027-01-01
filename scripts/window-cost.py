"""Process CPU, thread time and off-interval profiles of idle Rig, without FoxPlugin."""
import collections
import json
import os
from pathlib import Path
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time

home = Path(os.environ['RIG_HOME'])
mode = os.environ['MODE']
backend = sys.argv[1]
root = Path(tempfile.mkdtemp())
probe = mode == 'probe'
rig = 'target/debug/rig'


def read(*args):
    return sp.check_output(args, text=True).strip()


def until(fn):
    end = time.monotonic()+90
    while time.monotonic() < end:
        result = fn()
        if result:
            return result
        if app.poll() not in (None, 0):
            raise RuntimeError(app.returncode)
        time.sleep(.2)
    raise TimeoutError(fn)


def windows():
    def walk(node):
        if node.get('pid') and node.get('name') == 'rig':
            yield node
        for n in node['nodes'] + node['floating_nodes']:
            yield from walk(n)
    return list(walk(json.loads(read('swaymsg', '-t', 'get_tree'))))


def xwindow():
    result = sp.run(['xdotool','search','--onlyvisible','--name','^rig$'],capture_output=True,text=True)
    return result.stdout.splitlines()


def threads():
    data = {}
    for p in (proc/'task').iterdir():
        try:
            data[p.name] = (int((p/'schedstat').read_text().split()[0]), (p/'comm').read_text().strip())
        except FileNotFoundError:
            pass
    return data


def cpu():
    row = (proc/'stat').read_text().rsplit(')',1)[1].split()
    return (int(row[11])+int(row[12])) / os.sysconf('SC_CLK_TCK')


def measure(label):
    time.sleep(4)
    for repeat in range(2):
        start = time.monotonic()
        first = threads()
        c = cpu()
        time.sleep(20)
        used = cpu()-c
        duration = time.monotonic()-start
        groups = collections.Counter()
        for tid,(ns,name) in threads().items():
            if tid in first:
                groups['main' if tid == str(pid) else name] += (ns-first[tid][0])//1000
        print('IDLE',mode,backend,label,repeat,'pid',pid,'cpu%',round(100*used/duration,3),'us',groups.most_common(12),'total',sum(groups.values()))


def profile():
    perf = os.environ.get('PERF')
    if perf:
        recorded = sp.run(['sudo',perf,'record','-o',str(root/'data'),'-p',str(pid),'-e','cpu-clock:u','-F','999','--call-graph','fp','--','sleep','30'])
        if not recorded.returncode:
            stacks = read('sudo',perf,'script','-i',str(root/'data'))
            hits = collections.Counter()
            for stack in stacks.split('\n\n'):
                for name in ['bevy_app::app::App::update','bevy_app::sub_app::SubApp::extract','bevy_render::renderer','bevy_render::extract','bevy_ecs::schedule','bevy_tasks::','rig_tui::','rig_harness::','rig_ecs::','winit::','bevy_winit::','bevy_ui::','bevy_asset::','bevy_text::','bevy_render::','bevy_picking::','bevy_terminal_ratatui::','rayon_core::','libvulkan','libLLVM','tokio::']:
                    if name in stack:
                        hits[name] += 1
            print('STACKS',mode,len(stacks.split('\n\n')),hits)
            for kind in ['--no-children','--children']:
                print('PERF',mode,kind)
                lines = read('sudo',perf,'report','-i',str(root/'data'),'--stdio',kind,'--sort','symbol','-g','none','--percent-limit','0.5')
                print('\n'.join(x[:240] for x in lines.splitlines()[:55]))
    print('TRACE',mode)
    sp.run(['sudo','timeout','-s','INT','10','strace','-qq','-f','-c','-p',str(pid)])


if probe:
    channel,agent = socket.socketpair()
    channel.sendall(b'\0')
    app = sp.Popen(['target/debug/examples/life','--window'],stdin=agent,env=dict(os.environ,RIG_LIFE=str(root),RIG_WINDOW_CONTROL='1'))
    agent.close()
else:
    app = sp.Popen([rig,'--window'],stdin=sp.DEVNULL)
try:
    if backend == 'sway':
        win = until(windows)[0]
        pid = win['pid']
        print('VISIBLE',win['visible'],win['rect'])
        assert win['visible']
    else:
        wid = until(xwindow)[0]
        pid = int(read('xdotool','getwindowpid',wid))
        print('VISIBLE',read('xprop','-id',wid,'WM_STATE'))
    proc = Path(f'/proc/{pid}')
    print('AGENT',pid,os.readlink(proc/'exe'))
    measure('open')
    if backend == 'x11':
        sp.run(['xdotool','windowminimize','--sync',wid],check=True,timeout=10)
        state = until(lambda: 'Iconic' in read('xprop','-id',wid,'WM_STATE'))
        print('MINIMIZED',read('xprop','-id',wid,'WM_STATE'))
        measure('minimized')
        assert 'Iconic' in read('xprop','-id',wid,'WM_STATE')
    elif mode == 'main':
        print(read('swaymsg',f'[con_id={win["id"]}] move scratchpad'))
        until(lambda: any(not w['visible'] for w in windows()))
        measure('scratchpad')
    else:
        print(read('swaymsg',f'[con_id={win["id"]}] kill'))
        until(lambda: not windows())
        if probe:
            channel.settimeout(10)
            assert channel.recv(1) == b'-'
        else:
            assert read(rig,'node','status') == 'running'
        measure('closed')
        profile()
finally:
    if mode == 'frozen':
        sp.run([rig,'node','stop','--yes'],timeout=45)
    elif app.poll() is None:
        app.send_signal(signal.SIGTERM)
    try:
        app.wait(timeout=10)
    except sp.TimeoutExpired:
        app.kill()
        app.wait()
