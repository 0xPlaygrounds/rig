"""Operate the ordinary Firefox tab opened by Rig, including its visible frame."""

import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

from selenium import webdriver
from selenium.common.exceptions import NoSuchElementException, StaleElementReferenceException, TimeoutException, WebDriverException
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait


UNREACHABLE = 'The agent you talk to cannot be reached now'


class Tab:
    def __init__(self, machine):
        self.machine = machine
        self.agent = None
        # Use the documented fallback, without giving Rig a GUI or a browser profile.
        # The one-use file is navigated to, never read by the driver.
        command = [machine.launcher, 'node', 'open']
        result = sp.run(command, cwd=machine.cwd, env=dict(machine.env, PATH=''),
                        text=True, capture_output=True, timeout=15)
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
        path = Path(result.stdout.strip().splitlines()[-1])
        if not path.is_absolute() or not path.is_file():
            raise RuntimeError('rig node open did not give a file')
        options = webdriver.FirefoxOptions()
        options.binary_location = shutil.which('firefox')
        options.set_preference('network.captive-portal-service.enabled', False)
        options.set_preference('network.connectivity-service.enabled', False)
        options.set_preference('network.trr.mode', 5)
        env = dict(HOME=str(machine.home.parent), PATH=os.environ['PATH'],
                   DISPLAY=os.environ['DISPLAY'], LANG='C.UTF-8')
        if 'XAUTHORITY' in os.environ:
            env['XAUTHORITY'] = os.environ['XAUTHORITY']
        service = Service(executable_path=shutil.which('geckodriver'), env=env)
        self.browser = webdriver.Firefox(service=service, options=options)
        self.wait = WebDriverWait(self.browser, 40, poll_frequency=.1,
                                  ignored_exceptions=(StaleElementReferenceException,))
        try:
            self.browser.set_window_size(1520, 1100)
            self.browser.get(path.as_uri())
            self.wait.until(lambda _: self.frame().find_elements(By.CSS_SELECTOR, '#agents button'))
        except Exception:
            self.browser.quit()
            raise

    def frame(self):
        self.browser.switch_to.default_content()
        frame = self.browser.find_element(By.CSS_SELECTOR, 'iframe.shown')
        self.browser.switch_to.frame(frame)
        return self.browser

    def selection(self, phase, choice=None):
        lab = Path(os.environ['LAB'])
        tablet = lab.name in ('removed', 'repaired') and self.machine.name == 'tablet'
        if not tablet and lab.name != 'unpair':
            return
        # Keep the actual displayed list, including any old selection that
        # survives unpair. No internal page keys are available to the person.
        frame = self.browser if choice is not None else self.frame()
        buttons = frame.find_elements(By.CSS_SELECTOR, '#agents button')
        rows = [(item.text, item.get_dom_attribute('aria-current')) for item in buttons]
        clicked = buttons.index(choice) if choice in buttons else None
        stem = f'choices-{time.monotonic_ns()}-{phase}'
        print(stem, 'buttons:', rows, 'click index:', clicked, file=sys.stderr)
        # Gecko takes screenshots from the top-level browsing context.
        self.browser.switch_to.default_content()
        try:
            self.browser.save_screenshot(str(lab / (stem + '.png')))
        except WebDriverException as error:
            print('screenshot unavailable:', error, file=sys.stderr)
        finally:
            self.frame()

    def watch(self, agent, *, showing=None):
        def button(_):
            choices = self.frame().find_elements(By.CSS_SELECTOR, '#agents button')
            return next((item for item in choices if item.text.startswith(agent['node'] + ' / ')
                         and (showing is None or showing in item.text)), None)

        def selected(_):
            choice = button(None)
            return choice and choice.get_dom_attribute('aria-current') == 'true'

        try:
            def choose(_):
                choice = button(None)
                if not choice:
                    return False
                self.selection('before', choice)
                choice.click()
                return True
            self.wait.until(choose)
            try:
                WebDriverWait(self.browser, 4, poll_frequency=.1,
                              ignored_exceptions=(StaleElementReferenceException,)).until(selected)
            except TimeoutException:
                # Opening can replace a frame during a click. Only selection
                # is idempotent here, never a prompt, stop or recording.
                print('selection not shown after click:', agent, self.text(), file=sys.stderr)
                choice = self.wait.until(button)
                if choice.get_dom_attribute('aria-current') != 'true':
                    self.selection('again', choice)
                    choice.click()
                self.wait.until(selected)
            self.selection('selected')
        except TimeoutException as error:
            self.selection('timeout')
            raise TimeoutError(f'cannot select {agent} on {self.machine.name}: {self.text()}') from error
        self.agent = agent

    def banner(self):
        self.browser.switch_to.default_content()
        return self.browser.find_element(By.ID, 'bar').text

    def text(self):
        # All laid-out text in the host and in the page the person sees.
        self.browser.switch_to.default_content()
        host = self.browser.find_element(By.TAG_NAME, 'body').get_property('innerText')
        try:
            page = self.frame().find_element(By.TAG_NAME, 'body').get_property('innerText')
        except (NoSuchElementException, StaleElementReferenceException):
            return host
        return host + '\n' + page

    def whole(self):
        def expanded(_):
            controls = self.frame().find_elements(By.CSS_SELECTOR, '#older, .whole')
            for button in controls:
                if button.is_displayed():
                    if button.is_enabled() and not button.text.startswith('Fetching'):
                        button.click()
                    return False
            return True
        self.wait.until(expanded)
        return self.text()

    def in_chat(self, text):
        return text in self.frame().find_element(By.ID, 'log').text

    def talk(self, machine):
        self.watch({'node': machine.name, 'name': 'main'})
        self.frame().find_element(By.ID, 'talk').click()
        self.wait.until(lambda _: any(button.text.startswith(machine.name + ' / ')
                                      and '(fox)' in button.text
                                      for button in self.frame().find_elements(By.CSS_SELECTOR, '#agents button')))
        assert UNREACHABLE not in self.text(), 'reachable companion marked unreachable'

    def draft(self):
        return self.frame().find_element(By.ID, 'input').get_property('value')

    def type(self, text, key='Enter'):
        if key == 'Tab':
            self.wait.until(lambda _: self.frame().find_element(By.ID, 'stop').is_displayed())
        box = self.frame().find_element(By.ID, 'input')
        box.click()
        if text:
            box.send_keys(text)
        if key:
            box.send_keys({'Enter': Keys.ENTER, 'Tab': Keys.TAB}[key])

    def key(self, key):
        if key != 'Escape':
            raise ValueError(key)
        self.frame().find_element(By.ID, 'stop').click()

    def exited(self):
        return not self.browser.window_handles

    def detach(self):
        self.browser.quit()
