"""Package a single 45-schedule deployment, with a separate reproducibility archive."""
import argparse,hashlib,zipfile
from pathlib import Path
from .policy import ROOT,PRIOR,ARMS

def archive(target,items):
    files={}
    for source,dest in items:
        if not source.exists():
            raise FileNotFoundError(source)
        if source.is_file():
            files[dest]=source
        else:
            for p in sorted(source.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    files[dest+"/"+p.relative_to(source).as_posix()]=p
    sums=[]
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name,path in sorted(files.items()):
            data=path.read_bytes()
            sums.append(hashlib.sha256(data).hexdigest()+"  "+name)
            z.writestr(name,data,compress_type=zipfile.ZIP_STORED if name.endswith(".gz") else zipfile.ZIP_DEFLATED)
        z.writestr("SHA256SUMS","\n".join(sums)+"\n")
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        print(target,len(z.namelist()),target.stat().st_size)
    target.with_suffix(".sha256").write_text(hashlib.sha256(target.read_bytes()).hexdigest()+"  "+target.name+"\n")

def main(out):
    doc=ROOT/"docs/experiments/48-opportunity"
    engine=ROOT/"deadline-priority-experiment"
    src=[engine/s for s in ["opportunity48","benchmark","data","deadlines","rlsched/__init__.py","rlsched/fastfork.py",
                             "rlsched/baselines/__init__.py","rlsched/baselines/mineft.py"]]
    src.extend(PRIOR.parent/s for s in ("prior.json","actor.py","develop.py","development"))
    src.extend(PRIOR.parents[1]/"42-montage-causal-prior"/s for s in ("train.py","idle_search.py"))
    src.extend([doc,ROOT/"docs/course/BENCHMARK_PROTOCOL.md",ROOT/"docs/course/RELEASE_SHA256.csv"])
    main_items=[(p,p.relative_to(ROOT).as_posix()) for p in src]
    main_items.extend([(doc/n,n) for n in ("README.md","manuscript.pdf","demo.html")])
    main_items.extend([(out/"official/full"/n,"primary/full/"+n) for n in ("models","records","training","audit.csv","validated_metrics.csv")])
    main_items.extend([(out/"exploratory/full"/n,"submission/"+n) for n in ("schedules","models","records","traces","audit.csv","validated_metrics.csv")])
    main_items.extend([(out/"exploratory-input/selection.csv","submission/selection.csv"),(out/"reload-check.txt","reload-check.txt")])
    main_items=[(p,n) for p,n in main_items if p!=doc]+[(p,p.relative_to(ROOT).as_posix()) for p in doc.iterdir()
        if p.name not in ("README.md","manuscript.pdf","demo.html","defense-fa.md")]
    assert len(list((out/"exploratory/full/schedules").glob("*.csv")))==45
    archive(out/"Workflow-48.zip",main_items)
    with zipfile.ZipFile(out/"Workflow-48.zip") as z:
        assert len([n for n in z.namelist() if "/schedules/" in n])==45
    for arm in ARMS:
        assert (out/"official"/arm/"audit.csv").exists()
    archive(out/"Workflow-48-evidence.zip",[(out/k,k) for k in ("official","dev","fresh","run.log","reload-check.txt")])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    main(p.parse_args().out)
