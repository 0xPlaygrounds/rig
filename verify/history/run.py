"""Replay with fresh labs, exact actions and independent input and liveness oracles."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

from model import generate, FAMILIES, Invalid, Violation, shrink
from terminal import Terminal


def play(steps):
    labs={}
    index=-1
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='ht-') as tmp:
        try:
            for index,(home,op,*args) in enumerate(steps):
                if home not in labs:
                    disk=None
                    if any(step[1:]==['deny','space'] for step in steps):
                        disk=Path(os.environ['DISK'])
                    labs[home]=Terminal(Path(tmp)/str(home),disk)
                labs[home].advance(op,*args)
                for lab in labs.values():
                    lab.verify()
        except Invalid:
            return 'invalid',index,''
        except Violation as issue:
            return issue.rule,index,str(issue)[:1000]
        except (OSError,subprocess.TimeoutExpired,ValueError,AttributeError) as error:
            return 'driver',index,traceback.format_exc()[-900:]
        finally:
            for lab in labs.values():
                lab.cleanup()
    return 'pass',index,''


def main(first,count,shards,shard):
    seen=set()
    with (Path(os.environ['EVIDENCE'])/'traces.jsonl').open('w') as out:
        for seed in range(first+shard,first+count,shards):
            start=time.monotonic()
            steps=generate(seed)
            rule,index,detail=play(steps)
            family=FAMILIES[seed%len(FAMILIES)]
            record=dict(seed=seed,family=family,steps=steps,index=index,rule=rule,detail=detail)
            signature=(family,rule)
            if steps[index][1]=='part':
                signature+=(steps[index][2],)
            if rule not in ('pass','invalid','driver') and signature not in seen:
                seen.add(signature)
                record['replays']=[play(steps) for _ in range(2)]
                if all(trial[0]==rule for trial in record['replays']):
                    small=shrink(steps[:index+1],lambda candidate:play(candidate)[0]==rule)
                    record['small']=small
                    record['proof']=[play(small) for _ in range(3)]
            record['seconds']=round(time.monotonic()-start,3)
            print(json.dumps(record),file=out,flush=True)
            print(seed,family,rule,index,record['seconds'],detail[:140],flush=True)


if __name__=='__main__':
    main(*map(int,sys.argv[1:]))
