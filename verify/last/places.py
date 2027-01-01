"""List the product functions a diff touches, and shuffle them by place."""
import random, re, subprocess, sys
A,B='0a38f7c13','ef7f61408'
git=lambda *a: subprocess.check_output(['git',*a],text=True)
T=re.compile(r'plugins/rig-workspaces/|crates/rig-cli/src/(node|locks)\.rs|plugins/rig-tui/src/(input|terminal)\.rs')
term,win=[],[]
for f in git('diff','--name-only',A,B,'--','*.rs').split():
    if '/src/' not in f or re.search(r'/tests?(/|\.rs)|test_support|/examples/',f): continue
    src=git('show',f'{B}:{f}').splitlines(); start=None; spans=[]
    for i,l in enumerate(src,1):
        m=re.match(r'(\s*)(?:pub(?:\([^)]*\))? )?(?:const |async |unsafe )*fn (\w+)',l)
        if m: start=(i,m[2],len(m[1]))
        if start and l==' '*start[2]+'}': spans.append((start[0],i,start[1])); start=None
    hit=set()
    for h in re.finditer(r'^@@ -\S+ \+(\d+)(?:,(\d+))? @@',git('diff','-U0',A,B,'--',f),re.M):
        a=int(h[1]); n=int(h[2] or 1)
        hit|={(s,name) for s,e,name in spans if a<=e and a+max(n,1)-1>=s}
    (term if T.match(f) else win).extend(f'{f}:{s}:{n}' for s,n in sorted(hit))
r=random.Random(20270102)
for name,l in(('terminal',term),('window',win)):
    l.sort(); r.shuffle(l)
    for i,x in enumerate(l,1): print(name,i,x,sep='\t')
