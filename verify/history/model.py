"""Generate stateful histories independently of the operating-system driver."""
from dataclasses import dataclass
from random import Random


class Violation(Exception):
    def __init__(self, rule, expected, actual):
        self.rule = rule
        super().__init__(f'{rule}: expected {expected!r}, saw {actual!r}')


class Invalid(Exception):
    """A shrunk history without a necessary precondition."""


def require(condition):
    if not condition:
        raise Invalid()


def check(rule, expected, actual):
    if expected != actual:
        raise Violation(rule, expected, actual)


@dataclass
class Model:
    generation: int = 0
    owner: int = 0
    current: int = 0
    ready: bool = False
    writer: str = ''
    text: bytes = b''
    pending_stop: int = 0

    def start(self, session):
        require(not self.owner)
        self.generation += 1
        self.owner = self.generation
        self.writer = session
        self.text = b''

    def present(self):
        require(self.owner)
        self.current += 1

    def send(self, view, atom, complete=True):
        require(self.owner)
        if complete and self.ready and view and view == self.current:
            self.text += atom

    def end(self):
        self.owner = self.current = 0
        self.ready = False
        self.writer = ''
        self.text = b''

    @property
    def status(self):
        if not self.owner:
            return 'none'
        return 'running' if self.ready else 'starting'


KEYS = [b'q', b'\r', b'\x1b[A', b'\x1bOD', '犬'.encode(), '🦊'.encode(), b'\x1b[1;5C']
PASTE = b'\x1b[200~first\rsecond\nlast\x1b[201~'
ATOMS = KEYS + [PASTE]
FAMILIES = ('life', 'handoff', 'gate', 'epoch', 'mark', 'ordinary', 'race', 'disk',
            'cut', 'split', 'late', 'reload', 'debris', 'crash', 'pause', 'homes', 'stale', 'transition', 'fallback', 'program')


def generate(seed):
    r = Random(seed)
    family = FAMILIES[seed % len(FAMILIES)]
    pick = r.choice
    steps = []

    def add(op, *args, home=0):
        steps.append([home, op, *args])

    def start(home=0, **options):
        add('start', options.get('attached', bool(r.getrandbits(1))),
            pick(['', '1', '2', 'oak', 'elm', 'oak tree']), options.get('gate', ''), home=home)

    def input_step(home=0):
        add('input', r.randrange(len(ATOMS)), home=home)

    if family == 'ordinary':
        add('ordinary')
        add('return', pick([0, 1, 2]), pick([1, 10, 1024]))
        return steps
    if family == 'race':
        add('race', pick(['', '1', 'elm']), bool(r.getrandbits(1)))
    elif family in ('mark', 'disk'):
        start(gate=pick(['before-screen', 'before-ready']))
        add('deny', 'space' if family == 'disk' else 'access')
        add('release')
        add('restore')
    elif family == 'stale' and seed % 3:
        add('stale', 'agent')
        return steps
    elif family == 'fallback':
        add('fallback')
        for _ in range(r.randint(1, 3)):
            add('input', r.randrange(len(ATOMS)))
            add(pick(['close', 'open']))
        add('input', r.randrange(len(ATOMS)))
        add('stop')
        return steps
    elif family == 'gate':
        start(gate='gate')
        op=pick(['status', 'status', 'stop-building', 'interrupt'])
        add(op)
        if op!='status':
            return steps
        add('release')
    elif family == 'epoch':
        start(gate=pick(['before-ready', 'early-mode']), attached=True)
        add('input', pick([0, 1, 2, 4, 7]))
        add('release')
    else:
        if family == 'debris':
            add('old', pick(['pid', 'socket', 'lock']))
            add('unknown', pick(['Oak', 'ELM', 'oak  tree', 'tree', 'oa']))
        start()
    if family == 'stale':
        add('stale', 'launcher')
        return steps
    if family == 'program':
        add('program', r.randrange(len(ATOMS)), bool(r.getrandbits(1)))
        input_step()
    if family == 'transition':
        add('transition', r.randrange(1,7), pick([25,150,300]))
    if family in ('handoff', 'cut', 'split', 'life'):
        add('open')
        if family in ('split','cut'):
            key = pick([2, 3, 4, 5, 6, 7, 7, 7])
            n = r.randrange(1, len(ATOMS[key]))
            if key == 7 and r.random() < .5:
                n = r.randint(1, 6)
            add('part', key, n, pick([5, 35, 140, 300]),
                pick(['die', 'move']) if family == 'cut' else 'finish')
        elif family == 'handoff':
            input_step()
            add('open')
            input_step()
    elif family == 'pause':
        add('pause', pick(['agent', 'launcher', 'holder', 'view']))
    elif family == 'homes':
        start(1)
        add('open', home=1)
        input_step(1)
        add('stop', home=pick([0, 1]))
        add('status', home=0)
        add('status', home=1)
        return steps
    elif family == 'late':
        add('ask')
        add('stop')
        start()
        add('answer', 'y')
    elif family == 'reload':
        add('restart', pick(['reload', 'update', 'switch']))
    elif family == 'crash':
        add('kill', pick(['agent', 'holder', 'launcher', 'view']))
        return steps
    for _ in range(r.randint(2, 7)):
        op = pick(['open', 'close', 'input', 'input', 'resize', 'refuse', 'status', 'restart', 'flood', 'twin'])
        if op == 'input':
            input_step()
        elif op == 'flood':
            add(op, r.choice([3000, 20000, 120000]))
        elif op == 'refuse':
            add(op, pick(['n', 'yesterday', 'yes', '', 'no']))
        elif op == 'resize':
            add(op, r.randint(15, 55), r.randint(60, 145))
        elif op == 'restart':
            add(op, pick(['reload','switch','update']))
        else:
            add(op)
    add('stop')
    return steps


def shrink(steps, reproduces, budget=18):
    width = max(1, len(steps)//2)
    while width and budget:
        pos = len(steps)-width
        while pos >= 0 and budget:
            candidate = steps[:pos] + steps[pos+width:]
            budget -= 1
            if candidate and reproduces(candidate):
                steps = candidate
            pos -= 1
        width //= 2
    return steps
