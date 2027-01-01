"""Scores of the exam from the CI results and the judgements below."""
import glob, json, math, sys
from pathlib import Path
# Red 3/3, but the failing line shows another symptom than the fault's harm. Same rule as in the second draw.
OLD_INCIDENTAL={'j07','j13','j19','j20','kB2'}
# The right Rig was not found; no wrong one was there to be shown.
MODEL_INCIDENTAL={'hA2','hA3','hA5R'}
root=Path(sys.argv[1]); sev={}
for l in (Path(__file__).parent/'draw.tsv').read_text().splitlines():
    k,s,*_=l.split('\t'); sev[k]=s
red={}
for p in root.glob('old-*/results.tsv'):
    for l in p.read_text().splitlines():
        k,s,t,rc,_=l.split('\t')
        if k in sev: red.setdefault(k,{}).setdefault(s,[]).append(rc!='0')
assert red.keys()==sev.keys()
old_any={k for k,v in red.items() if any(len(x)==3 and all(x) for x in v.values())}
got={}
for p in root.glob('model-*/model.jsonl'):
    for l in p.read_text().splitlines():
        x=json.loads(l); got[x['fault']]=x['found']
assert got.keys()==sev.keys()
model_any={k for k,v in got.items() if v}
def w(k,n):
    z=1.959964;p=k/n;c=(k+z*z/2)/(n+z*z);h=z*math.sqrt(n*p*(1-p)+z*z/4)/(n+z*z)
    return f'{k}/{n} {100*p:.1f}% ({100*(c-h):.1f}-{100*(c+h):.1f})'
old=old_any-OLD_INCIDENTAL; model=model_any-MODEL_INCIDENTAL
for name,o,m in (('strict',old,model),('every stable red',old_any,model_any)):
    for s in ('serious','all'):
        K={k for k in sev if s=='all' or sev[k]==s}
        print(name,s,'| old',w(len(o&K),len(K)),'| model',w(len(m&K),len(K)),'| both',w(len((o|m)&K),len(K)))
print('model adds',sorted(model-old)); print('left serious',sorted(k for k in sev if sev[k]=='serious' and k not in old|model)); print('left minor',sorted(k for k in sev if sev[k]!='serious' and k not in old|model))
print(len(model_any),'raw; first four shards',sum(1 for p in root.glob('model-[0-3]/model.jsonl') for l in p.read_text().splitlines() if json.loads(l)['found']),sum(1 for p in root.glob('model-[0-3]/model.jsonl') for l in p.read_text().splitlines()))
