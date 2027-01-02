"""Two unpacked role archives, with real PTYs and loopback Iroh discovery only in CI."""
import json
import os
from pathlib import Path
import subprocess as sp
import time
import pexpect
from playwright.sync_api import sync_playwright, expect
from view import Terminal

lab = Path(os.environ['LAB'])
assert os.environ['GITHUB_ACTIONS']=='true' and lab.parent==Path('/tmp')


class Machine:
    def __init__(self, name, port):
        self.root = lab/name
        self.env = dict(os.environ, CROSS_RIG=str(self.root/'run'), CROSS_NAME=name,
                        CROSS_PORT=str(port), CROSS_LOOKUP=str(lab/'lookup'))

    def run(self, *args):
        return sp.check_output([self.root/'run',*args], env=self.env, text=True, timeout=40).strip()

    def tty(self, verb):
        return pexpect.spawn(str(self.root/'run'), ['node',verb], env=self.env, timeout=30, echo=False)


def pair():
    invite = laptop.tty('invite')
    accept = host.tty('pair')
    try:
        invite.expect(rb'with rig node pair:\r?\n([^\r\n]{64})')
        accept.expect_exact(b'not shown as you type')
        time.sleep(1)
        accept.sendline(invite.match.group(1))
        accept.expect(rb'Compare on the other machine: (host: [a-z]+ [a-z]+)\r?\n')
        invite.expect_exact(accept.match.group(1))
        invite.expect_exact(b'Same name and words?')
        invite.sendline(b'y')
        for client in (invite,accept):
            client.expect(pexpect.EOF)
            client.close()
            assert client.exitstatus==0
    except pexpect.ExceptionPexpect as error:
        # A PTY buffer can contain the invitation.
        raise RuntimeError('pairing failed: '+type(error).__name__) from None
    print('PASS paired from two empty homes through the terminal with matching words')


def wait(test, seconds=50):
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        if test():
            return
        time.sleep(.25)
    raise TimeoutError(test)


def open_tab():
    page = browser.new_page()
    page.goto(laptop.run('node','open'),wait_until='commit')
    page.wait_for_selector('#machine option',state='attached')
    return page,page.frame_locator('iframe.shown')


def pick(title):
    frame.locator('#agents button').filter(has_text=title).first.click()


def send(text):
    box=frame.locator('textarea:visible')
    box.fill(text)
    box.press('Enter')


def start(machine, folder):
    page.click('#new')
    page.select_option('#machine',label=machine)
    page.fill('#folder',folder)
    page.click('#launch button')
    expect(page.locator('#launch')).to_be_hidden(timeout=50000)
    pick(folder+' · new')


def seen(text):
    expect(frame.locator('#log .chat:not([hidden])')).to_contain_text(text,timeout=40000)


laptop,host = Machine('laptop',42111),Machine('host',42112)
pair()
with sync_playwright() as playwright:
    browser=playwright.chromium.launch(headless=True)
    page,frame=open_tab()
    start('This machine','laptop')
    send('stamp')
    seen('No shell on this machine.')
    start('host','host')
    frame.locator('#talk').click()
    send('hello')
    seen('Turn 1: hello')
    pick('laptop · stamp')
    expect(frame.locator('#agents')).to_contain_text('host · hello (fox)')
    send('blue panel')
    page.get_by_text('Change to it',exact=True).click(timeout=45000)
    expect(frame.locator('#agents')).to_have_css('background-color','rgb(22, 75, 154)',timeout=30000)
    verdict=laptop.root/'home/node/page-verdict.txt'
    previous=verdict.read_text().splitlines()[0]
    send('broken panel')
    def refused():
        digest,why,*_=verdict.read_text().splitlines()
        return digest!=previous and not why.startswith(('Not checked','It works'))
    wait(refused)
    expect(frame.locator('#agents')).to_have_css('background-color','rgb(22, 75, 154)')
    print('PASS promoted rehearsed panel, broken edit refused, remote pick unchanged')
    pick('host · hello')
    send('stamp')
    work=host.root/'work/host'
    wait(lambda:(work/'starts').exists())
    page.close()
    laptop.run('node','shutdown')
    wait(lambda:(work/'stamps').exists())
    cli=('node','json','--node','host')
    def back():
        try:
            return len(json.loads(laptop.run(*cli,'list')))==1
        except sp.CalledProcessError:
            return False
    wait(back)
    view=Terminal(laptop,laptop.root,'node','attach','--node','host','host · hello')
    view.displayed('Stamp complete.')
    assert view.close()
    page,frame=open_tab()
    pick('host · hello')
    seen('Stamp complete.')
    assert (work/'starts').read_text().splitlines()==['started']
    assert (work/'stamps').read_text().splitlines()==['stamped']
    print('PASS remote-only shell finished once across laptop daemon shutdown, terminal and page return')
    send('stamp')
    wait(lambda:len((work/'starts').read_text().splitlines())==2)
    start('host','fresh')
    frame.locator('#talk').click()
    send('fresh hello')
    seen('Turn 1: fresh hello')
    expect(frame.locator('#log .chat:not([hidden])')).not_to_contain_text('Stamp complete.')
    wait(lambda:len((work/'stamps').read_text().splitlines())==2)
    print('PASS new companion target began with empty history, previous work continued')
    browser.close()
laptop.run('node','unpair','host')
assert 'host:' not in laptop.run('node','status')
for machine in (host,laptop):
    machine.run('stop-all')
    assert 'Stopped.' in machine.run('node','status')
print('PASS unpaired and stopped both homes')
