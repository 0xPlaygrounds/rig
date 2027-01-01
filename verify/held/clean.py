"""Only the current isolated CI lab. Preserve Cargo caches between trials."""
import os, signal, shutil, time
from pathlib import Path
lab=Path(os.environ['LAB'])
assert lab.parent==Path('/tmp') and lab.name.startswith('h.')
for _ in range(2):
    for process in Path('/proc').glob('[0-9]*'):
        try:
            if f'HOME={lab}'.encode() in (process/'environ').read_bytes().split(b'\0'):
                os.kill(int(process.name),signal.SIGKILL)
        except (OSError,ValueError): pass
    time.sleep(.2)
for folder,keep in [(lab,{'rig','cargo'}),(lab/'rig',{'target','project'})]:
    for entry in folder.iterdir():
        if entry.name not in keep:
            if entry.is_dir() and not entry.is_symlink(): shutil.rmtree(entry)
            else: entry.unlink()
