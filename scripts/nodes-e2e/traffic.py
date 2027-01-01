"""Compare identical real paired links on loopback, then under Linux netem."""

import os
import subprocess as sp
import sys


def sample(name):
    ns = 'rig-' + name
    env = ['env', '-i']
    command = ['sudo', '-n', 'ip', 'netns', 'exec', ns]
    user = ['setpriv', '--reuid', str(os.getuid()), '--regid', str(os.getgid()), '--clear-groups']
    test = [os.path.abspath(sys.argv[1]), '--ignored', '--nocapture', 'paired_idle_cost_and_loss']
    sp.run(['sudo', '-n', 'ip', 'netns', 'add', ns], check=True)
    try:
        sp.run(command + ['ip', 'link', 'set', 'lo', 'up'], check=True)
        with sp.Popen(command + user + env + test, stdin=sp.PIPE, stdout=sp.PIPE,
                      stderr=sp.STDOUT, text=True) as runner:
            armed = False
            for line in runner.stdout:
                print(name, line.rstrip(), flush=True)
                if line.rstrip().endswith('apply netem'):
                    result = sp.run(command + ['tc', 'qdisc', 'add', 'dev', 'lo', 'root',
                                               'netem', 'delay', '500ms', 'loss', '5%'])
                    result.check_returncode()
                    armed = True
                    print('ready', file=runner.stdin, flush=True)
            stats = sp.check_output(command + ['tc', '-s', 'qdisc', 'show', 'dev', 'lo'], text=True)
            print(name, stats, flush=True)
            return armed and runner.wait() == 0
    finally:
        sp.run(['sudo', '-n', 'ip', 'netns', 'delete', ns], check=True)


if not sample('watched'):
    sys.exit('A link dropped or netem failed. See measurements above.')
