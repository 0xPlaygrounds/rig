"""Plants one fault in the product, for a run that has to find it. Never for a run
that measures the product."""
import sys
LIB, ROWS = 'plugins/rig-node/src/lib.rs', 'plugins/rig-node/src/rows.rs'
FAULTS = {
    # What a removed machine has waiting is not dropped.
    'removal': (LIB, '    if !removed.is_empty() {\n        unasked.forget(', '    if !removed.is_empty() && false {\n        unasked.forget('),
    # A message that is sent again is taken again.
    'receipt': (LIB, "        (taken.peer == peer && taken.id == id).then_some(taken.asked)", "        (taken.peer == peer && taken.id == id && false).then_some(taken.asked)"),
    # What was accepted is not on the disk yet.
    'barrier': (LIB, 'self.log.as_ref().is_some_and(|log| log.sync().is_ok())', 'self.log.is_some()'),
    # What is queued joins the turn that runs.
    'queue': (LIB, '                    true => DeliveryMode::Queue,', '                    true => DeliveryMode::Steer,'),
    # A reader is told of the newest change alone.
    'cursor': (LIB, 'let first = later.map(|(_, row)| *row).min()', 'let first = later.map(|(_, row)| *row).max()'),
}
name = sys.argv[1]
path, old, new = FAULTS[name]
text = open(path).read()
assert text.count(old) == 1, (name, text.count(old))
open(path, 'w').write(text.replace(old, new))
print('planted', name)
