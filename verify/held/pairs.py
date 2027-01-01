"""Show proof signatures and reject incomplete evidence. Run on downloaded witness artifacts."""
from pathlib import Path
import sys
base,finish=map(Path,sys.argv[1:])
v=Path(__file__).parent
results={}
for item in (v/'witnesses.tsv').read_text().splitlines():
    area,key,*rest=item.split('\t')
    d=finish/('finish-'+area) if area in ('sessions','marker') else base/('pair-'+area)
    rows=[line.split('\t') for line in (d/'results.tsv').read_text().splitlines() if line.startswith(key+'\t')]
    if key!='alias':
        assert rows.pop(0)==[key,'control','0'],key
    signatures=[]
    for i in range(1,4):
        assert rows.pop(0)==[key,str(i),'101' if rest else '1'],key
        log=(d/f'{key}-{i}.log').read_text()
        text='hold_existing()).is_none()' if key=='hB1' else 'WITNESS '+key
        signatures.append(next(line for line in log.splitlines() if text in line and 'raise AssertionError' not in line))
    assert not rows
    print(key,len(signatures),signatures[0])
    results[key]=signatures
for row in (v/'adjudicated.tsv').read_text().splitlines():
    key,verdict,why=row.split('\t')
    if verdict=='survived': assert key in results,key
