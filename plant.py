import json,sys
for path,old,new in json.load(open("faults.json"))[sys.argv[1]]:
    text=open(path).read()
    assert text.count(old)==1,(path,old)
    open(path,"w").write(text.replace(old,new))
