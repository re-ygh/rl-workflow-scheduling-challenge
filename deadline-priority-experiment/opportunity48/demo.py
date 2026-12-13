"""Build the offline interactive defense from checked run evidence."""
from pathlib import Path
import gzip,json,csv,sys
from .analyze48 import read,DOC
def generate(out):
    data={}
    for folder,label in (("analysis","Fixed protocol"),("exploratory","Exploratory")):
        data[label]=[x for x in read(DOC/folder/"groups.csv") if x["arm"]=="full"]
    data["Experiment 47"]=[x for x in read(DOC/"analysis/groups.csv") if x["arm"]=="archive47"]
    trace=[]
    with gzip.open(out/"official/full/traces/CyberShake_1000__seed42.jsonl.gz","rt") as f:
        for a in map(json.loads,f):
            k=a["without_forecast"]
            win=a["scores"].index(max(a["scores"]))
            def pair(i):
                t,v=divmod(i,len(a["free"]))
                return [a["ready"][t],a["free"][v],a["scores"][i],a["release"][i],a["spill"][i]]
            trace.append([a["time"],a["count"],a["weights"],pair(win),pair(k),win!=k])
    template=Path(__file__).with_name("defense.html").read_text(encoding="utf8")
    (DOC/"demo.html").write_text(template.replace("/*DATA*/",json.dumps(data)).replace("/*TRACE*/",json.dumps(trace)),encoding="utf8")
if __name__=="__main__":
    generate(Path(sys.argv[1]))
