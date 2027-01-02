"""Two copies of one frozen package, each retaining its own previous pairing."""
import fcntl
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from playwright.sync_api import sync_playwright, expect

sys.path.insert(0,os.environ['PRODUCT']+'/scripts/daemon')
from lab import LAB, pair, wait
from terminal import ask


swap=sys.argv[1:]==['swap']


class Machine:
    def __init__(self, name, port):
        self.name=name
        self.root=LAB/name/'next'
        self.old=self.root.parent/'rig-nodes-trial'
        self.home=self.old/'home'
        self.home.mkdir(parents=True)
        (self.old/'commit').write_text('cf2aded7da4a6551b64dc0b14b910e44e153027a\n')
        self.env=dict(os.environ, CROSS_LOOKUP=str(LAB/'lookup'),CROSS_NAME=name,CROSS_PORT=str(port+10 if swap else port))
        self.before=sp.Popen([LAB/'old','node','serve'],env=dict(self.env,RIG_HOME=str(self.home)),stdin=sp.DEVNULL)
        wait(lambda:(self.home/'node/control.sock').exists(),20)

    def run(self,*args):
        env={k:v for k,v in self.env.items() if k not in ('WAYLAND_DISPLAY','DISPLAY')}
        return sp.check_output([self.root/'run',*args],env=env,text=True,timeout=40).strip()

    def adopt(self):
        before=ask(self.home,{'status':True})
        trial=self.root/'adopt'
        assert sp.run([trial],env=self.env).returncode!=0
        ask(self.home,{'shutdown':True})
        assert self.before.wait(15)==0
        sp.run([trial],env=self.env,check=True)
        self.stopped=self.run('node','status')
        assert self.stopped.startswith('Stopped. ') and ': disconnected, added ' in self.stopped
        if swap:
            self.old.rename(self.old.with_name('rig-nodes-before-ink'))
            self.root=self.root.rename(self.old)
        self.home=self.root/'home'
        assert not (self.home/'auth').exists()
        assert json.loads(self.run('node','json','list'))==[]
        after=ask(self.home,{'status':True})
        assert after['id']==before['id'] and after['peers']==before['peers'] and len(after['peers'])==1


def page_test():
    page=browser.new_page(viewport={'width':1280,'height':800})
    url=thor.run('node','open')
    page.goto(url,wait_until='commit')
    frame=page.frame_locator('iframe.shown')
    page.wait_for_selector('#machine option',state='attached')
    if not page.locator('#launch').is_visible():
        page.keyboard.press('Control+b')
        expect(page.locator('#commands')).to_be_visible()
        page.keyboard.press('n')
    page.select_option('#machine',label='laptop')
    page.fill('#folder','laptop')
    page.click('#launch button')
    expect(page.locator('#launch')).to_be_hidden(timeout=60000)
    active=frame.locator('#agents button[aria-current=true]')
    expect(active).to_contain_text('laptop · new',timeout=15000)
    expect(active).to_have_attribute('data-state','Idle',timeout=15000)
    row,=ask(laptop.home,{'call':dict(node='local',session='',agent='',op='Sessions')})['Sessions']
    genes=row['fox']['genes']
    # Compare the actual pixels to a fresh drawing from the remote daemon's genes.
    expect(frame.locator('#fox')).to_be_visible()
    assert active.evaluate('''async (button, code) => {
        const { genesOf, head, fox } = await import(new URL('ink.js', document.baseURI).href)
        const g = genesOf(code), expected = document.createElement('canvas')
        head(expected, g, '#000000', '#ffffff', false)
        if (expected.toDataURL() !== button.firstChild.toDataURL()) return false
        fox(expected, g, [['#ffffff','#7d818c'], ['#ffffff','#f08a4b'], ['#c9ccd4','#7d818c']])
        return expected.toDataURL() === document.getElementById('fox').toDataURL()
    }''',genes)
    print('PASS remote session fox matches the tab and empty page')
    active.click()
    page.keyboard.press('Control+b')
    expect(page.locator('#commands')).to_be_visible()
    page.keyboard.press('v')
    wait(lambda:(ask(thor.home,{'pick':True}).get('target') or {}).get('node')==peer)
    box=frame.locator('textarea:visible')
    box.fill('Across the room')
    box.press('Enter')
    log=frame.locator('#log .chat:not([hidden])')
    expect(log).to_contain_text('I heard: Across the room',timeout=30000)
    assert frame.locator('#agents').bounding_box()['y']>700
    print('PASS paired identity reused, bottom tabs, remote start, pin and echo')
    page.close()


def ink_test():
    lock=Path(os.environ['XDG_RUNTIME_DIR'])/'rig-fox.lock'
    with lock.open('a') as taken:
        fcntl.flock(taken,fcntl.LOCK_EX|fcntl.LOCK_NB)
        inode=lock.stat().st_ino
        failure=sp.run([thor.root/'run','ink'],env=thor.env,text=True,capture_output=True,timeout=5)
        assert failure.returncode and 'Another Rig' in failure.stderr and lock.stat().st_ino==inode
    print('PASS existing fox not displaced')
    ink=sp.Popen([thor.root/'run','ink'],env=thor.env,stdin=sp.DEVNULL)
    try:
        def ready():
            assert ink.poll() is None, ink.returncode
            return (thor.home/'node/companion.sock').is_socket()
        wait(ready,50)
        time.sleep(3)
        with sp.Popen([LAB/'rig-companion','hand'],text=True,stdin=sp.PIPE,stdout=sp.PIPE) as hand:
            def do(action):
                hand.stdin.write(action+'\n');hand.stdin.flush()
                assert hand.stdout.readline()=='done\n'
            time.sleep(.5)
            do('click 1244 684')
            time.sleep(1)
            do('text Take a note Silver was here')
            do('key Return')
            hand.stdin.close()
        notes=laptop.root/'work/notes'
        wait(lambda:any(notes.glob('*.txt')),45)
        note,=notes.glob('*.txt')
        assert note.read_text().strip()=='Silver was here'
        assert not any((thor.root/'work/notes').glob('*.txt'))
        print('PASS real Ink typed on sway with tab closed; one note on paired laptop only')
    finally:
        ink.terminate()
        assert ink.wait(15)==0


laptop=Machine('laptop',42221)
thor=Machine('thor',42222)
pair(laptop,thor)
for machine in (laptop,thor):
    machine.adopt()
peer=ask(thor.home,{'status':True})['peers'][0][0]
if swap:
    print('PASS both folders swapped with identities and peer registries intact')
else:
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        page_test()
        browser.close()
    ink_test()
for machine in (laptop,thor):
    machine.run('stop-all')
    assert machine.run('node','status')==machine.stopped
print('PASS stopped cleanly without unpairing')
