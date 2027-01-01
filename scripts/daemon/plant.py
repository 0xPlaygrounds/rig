"""Plants one fault in the crossing, for a run that has to reject it."""
import sys

FAULTS = {
    # Words that are sent again are dispatched again.
    'duplicate': ('plugins/rig-node/src/lib.rs',
                  '(taken.peer == peer && taken.id == id).then_some(taken.asked)',
                  '(taken.peer == peer && taken.id == id && false).then_some(taken.asked)'),
    # Who was let in as the words came is taken to be let in still.
    'cached': ('plugins/rig-node/src/queue.rs',
               'Some(known.iter().any(|known| known == peer))',
               'Some(known.iter().any(|known| known == peer) || !peer.is_empty())'),
    # A reader gets the rows of whichever session comes first.
    'foreign': ('crates/rig-nodes/examples/router.rs',
                '        ensure!(req.target.node == self.node.id(), "wrong node");\n',
                '        ensure!(req.target.node == self.node.id(), "wrong node");\n'
                '        let mut req = req;\n'
                '        if matches!(req.op, Op::Read { .. })\n'
                '            && let Some((id, owner)) = self.owners.lock().await.iter().next()\n'
                '            && let Some(agent) = owner.row.agents.first()\n'
                '        {\n'
                '            req.target.session = id.clone();\n'
                '            req.target.agent = agent.agent.clone();\n'
                '        }\n'),
    # No fault, but what the design asks for: an OS session of its own for each owner.
    'apart': ('crates/rig-nodes/examples/router.rs',
              'let mut cmd = Command::new(env::var_os("CROSS_RIG").context("launcher")?);\n'
              '        cmd.current_dir(work)\n            .process_group(0)\n',
              'let mut cmd = Command::new("setsid");\n'
              '        cmd.arg(env::var_os("CROSS_RIG").context("launcher")?);\n'
              '        cmd.current_dir(work)\n'),
}
for fault in sys.argv[1].split('+'):
    path, old, new = FAULTS[fault]
    text = open(path).read()
    assert text.count(old) == 1, text.count(old)
    open(path, 'w').write(text.replace(old, new))
    print('planted', fault)
