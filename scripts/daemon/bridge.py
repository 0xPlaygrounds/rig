"""Use the packaged plugin combination from a paired browser, with both bridge protocols."""
from pathlib import Path
import shutil
import subprocess as sp
from playwright.sync_api import expect, sync_playwright
from lab import LAB, Machine, pair, wait


def scenario(browser):
    pair(a,b)
    peer=a.ask({'status':True})['peers'][0][0]
    def sessions():
        return a.ask({'call':dict(node=peer,session='',agent='',op='Sessions')}).get('Sessions')
    wait(lambda:sessions()==[])
    page=browser.new_page()
    page.goto(Path(a.ask({'open':'current'})).as_uri(),wait_until='commit')
    frame=page.frame_locator('iframe.shown')
    page.wait_for_selector('#machine option',state='attached')
    for name,model in [('Claude','claude-code/claude-test'),('Codex','codex/codex-test')]:
        (b.work/name).mkdir()
        if not page.locator('#launch').is_visible():
            page.keyboard.press('Control+b')
            expect(page.locator('#commands')).to_be_visible()
            page.keyboard.press('n')
        page.select_option('#machine',peer)
        if name=='Codex':
            expect(page.locator('#model option').filter(has_text=model)).to_have_count(1)
            page.select_option('#model',model)
        page.fill('#folder',name)
        page.click('#launch button')
        expect(page.locator('#launch')).to_be_hidden(timeout=450000)
        frame.locator('#agents button').filter(has_text=name+' · new').first.click()
        row=next(s for s in sessions() if s['folder']==str(b.work/name))
        box=frame.locator('textarea:visible')
        box.fill('from the other machine')
        box.press('Enter')
        expect(frame.locator('#log .chat:not([hidden])')).to_contain_text(name+' bridge answered',timeout=40000)
        print('PASS paired window through',model,'with local protocol peer')
    for row in sessions():
        sp.run([a.env['CROSS_RIG'],'node','json','--node','bravo','stop',row['id'],'--yes'],env=a.env,check=True)
    wait(lambda:sessions()==[])


a,b=Machine('alpha'),Machine('bravo')
shutil.copy2(LAB/'seed/rig/built/debug/rig-harness-agent',b.home/'target/debug')
for program in ('claude','codex'):
    destination=LAB/program
    destination.write_bytes(Path(__file__).with_name('bridge_program.py').read_bytes())
    destination.chmod(0o700)
with (b.home/'settings.toml').open('a') as config:
    config.write(f'\n[bridge]\nclaude = "{LAB}/claude"\ncodex = "{LAB}/codex"\n')
a.start(); b.start()
try:
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(headless=True)
        scenario(browser)
        browser.close()
finally:
    for m in (a,b):
        m.proc.terminate()
        m.proc.wait(5)
