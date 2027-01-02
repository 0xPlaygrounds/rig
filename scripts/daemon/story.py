"""The brief in one trace. Run with bash scripts/daemon/story.sh."""
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from companion import Fox, failed, sessions
from lab import Machine, pair, wait
from model import offers, requests, serve, writes
from view import Terminal


def open_tab():
    tab = browser.new_page()
    tab.goto(Path(a.ask({'open':'current'})).as_uri(),wait_until='commit')
    tab.wait_for_selector('#machine option',state='attached')
    return tab,tab.frame_locator('iframe.shown')


def show(title):
    frame.locator('#agents button').filter(has_text=title).first.click()


def start(node, folder):
    page.keyboard.press('Control+b')
    page.keyboard.press('n')
    page.select_option('#machine',node)
    page.fill('#folder',folder)
    page.click('#launch button')
    expect(page.locator('#launch')).to_be_hidden(timeout=450000)
    show(folder+' · new')
    row,=sessions(a,node)
    return dict(node=node,session=row['id'],agent=row['agents'][0]['agent'])


def send(text):
    box=frame.locator('textarea:visible')
    box.fill(text)
    box.press('Enter')


def seen(text):
    expect(frame.locator('#log .chat:not([hidden])')).to_contain_text('Answered '+text,timeout=40000)


def line(text):
    at=fox.write(text)
    assert fox.until('answer',lambda s:'Answered '+text in (s['said'] or ''),40,at)
    assert not failed,failed


def history(target,kind='user'):
    reply=a.ask({'call':{**target,'op':{'Read':{'after':None}}}})
    rows=reply.get('Snapshot',{}).get('rows',[])
    return [r['text'] for r in rows if r['kind']==kind]


def ledger(count):
    return (work/'effects').exists() and (work/'effects').read_text().splitlines()==['done']*count


def panels():
    directory=a.home/'node/page'
    css=Path('crates/rig-cli/web/ui/style.css').read_text()
    writes['Blue panel']=dict(path=str(directory/'style.css'),content=css+'\n#agents {background:#164b9a !important;}')
    writes['Break panel']=dict(path=str(directory/'app.js'),content='throw new Error("broken panel")')
    send('Blue panel')
    page.get_by_text('Change to it',exact=True).click(timeout=45000)
    expect(frame.locator('#agents')).to_have_css('background-color','rgb(22, 75, 154)',timeout=30000)
    verdict=directory.parent/'page-verdict.txt'
    previous=verdict.read_text().splitlines()[0]
    send('Break panel')
    def refused():
        digest,why,*_=verdict.read_text().splitlines()
        return digest!=previous and not why.startswith(('Not checked','It works'))
    wait(refused)
    expect(frame.locator('#agents')).to_have_css('background-color','rgb(22, 75, 154)')
    assert 'shell' not in offers['Blue panel']
    print('PASS local agent edited its panel, rehearsal accepted one edit and rejected the next')


def story():
    global page,frame,fox
    pair(a,b)
    peer=a.ask({'status':True})['peers'][0][0]
    page,frame=open_tab()
    local=start('local','laptop')
    remote=start(peer,'server')
    fox=Fox(a)
    assert fox.until('first',lambda s:s['pick']==local,60)
    frame.locator('#talk').click()
    assert fox.until('remote',lambda s:s['pick']==remote)
    line('Fox-one')
    seen('Fox-one')
    send('Page-two')
    seen('Page-two')
    show('laptop · new')
    line('Fox-three')
    assert history(remote)==['Fox-one','Page-two','Fox-three'] and not history(local)
    print('PASS fox and page once in one remote conversation; watching local did not retarget')
    panels()
    page.close()
    line('No-tab')
    assert history(remote)[-1]=='No-tab'
    page,frame=open_tab()
    show('server · Fox-one')
    send('PleaseRun-cut')
    wait(lambda:(work/'began').exists())
    assert 'shell' in offers['PleaseRun-cut']
    page.close()
    a.proc.kill(); a.proc.wait(10)
    (work/'release').touch()
    wait(lambda:ledger(1))
    a.start()
    wait(lambda:len(sessions(a,peer))==1)
    terminal=Terminal(a,a.work,'node','attach','--node','bravo','server · Fox-one')
    terminal.displayed('Answered PleaseRun-cut')
    assert terminal.close()
    page,frame=open_tab()
    show('server · Fox-one')
    seen('PleaseRun-cut')
    assert history(remote,'agent').count('Answered PleaseRun-cut')==1 and ledger(1)
    print('PASS GUI closed, fox continued, remote-only tool survived cut, one answer on return')
    (work/'release').unlink()
    send('PleaseRun-old')
    wait(lambda:len((work/'began').read_text().splitlines())==2)
    at=fox.write('/fresh')
    hit=fox.until('fresh',lambda s:s['pick'] and s['pick']['agent'].startswith('fresh-'),30,at)
    fresh=hit['pick']
    assert fresh['session']==remote['session'] and fresh['node']==peer
    line('New-only')
    assert history(fresh)==['New-only'] and ['New-only'] in requests
    assert ledger(1)
    (work/'release').touch()
    wait(lambda:ledger(2) and 'Answered PleaseRun-old' in history(remote,'agent'))
    assert history(fresh,'agent')==['Answered New-only']
    assert (work/'began').read_text().splitlines()==[str(work)]*2
    print('PASS fresh agent started empty; old work finished in old conversation')


serve()
a,b=Machine('alpha'),Machine('bravo')
(a.work/'laptop').mkdir()
work=b.work/'server'
work.mkdir()
for machine in (a,b):
    with (machine.home/'settings.toml').open('a') as settings:
        if machine is a:
            settings.write('disable = ["rig_basics::coding_tools::ShellTool"]\n')
        settings.write('[tools]\npatience_secs = 1200\n')
    machine.start()
fox=None
try:
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        story()
        browser.close()
finally:
    (work/'release').touch()
    if fox:
        fox.proc.terminate()
    for machine in (a,b):
        machine.proc.terminate()
        machine.proc.wait(10)
