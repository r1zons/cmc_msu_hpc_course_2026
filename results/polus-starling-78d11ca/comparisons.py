from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys
from summarize import ROOT,read,write

def same_case(rows,platform,n,l,mode,rank=None,threads=None):
    return [r for r in rows if r["cluster"]==platform and int(r["n"])==n and float(r["length"])==l
            and r["mode"]==mode and (rank is None or int(r["ranks"])==rank)
            and (threads is None or int(r["threads"])==threads)]


def compare(rows):
    ratios=[]
    for n in (512,1000):
        for r64,q64,r96,q96 in ((64,1,96,1),(16,4,24,4)):
            left=same_case(rows,"Starling",n,1.,f"{r64}x{q64}")
            right=same_case(rows,"Starling",n,1.,f"{r96}x{q96}")
            if left and right:
                a,b=left[0],right[0]
                assert a["steps"]==b["steps"] and a["hosts"]==b["hosts"]=="pg5,pg6"
                assert float(a["tau"])==float(b["tau"])
                ratios.append(dict(n=n,length=1,steps=a["steps"],tau=a["tau"],
                                   ranks64=r64,threads64=q64,ranks96=r96,threads96=q96,
                                   job64=a["job_ids"],job96=b["job_ids"],
                                   **{f"{t}_{mode}":value
                                      for t in ("solve","full")
                                      for mode,value in (("64",a[f"{t}_median_s"]),("96",b[f"{t}_median_s"]),
                                      ("64_over_96",float(a[f"{t}_median_s"])/float(b[f"{t}_median_s"])))}))
    write(ROOT/"starling-64-to-96.csv",ratios)

    gpu=[]
    for l in (1., float("3.141592653589793")):
        a=same_case(rows,"Polus",1000,l,"gpu1")[0]
        b=same_case(rows,"Polus",1000,l,"gpu2")[0]
        assert a["steps"]==b["steps"] and a["tau"]==b["tau"] and a["hosts"]==b["hosts"]
        gpu.append(dict(n=1000,length=l,steps=a["steps"],tau=a["tau"],hosts=a["hosts"],
                        gpu1_job=a["job_ids"],gpu2_job=b["job_ids"],
                        **{f"{t}_{label}":value for t in ("solve","full")
                           for label,value in (("1gpu",a[f"{t}_median_s"]),("2gpu",b[f"{t}_median_s"]),
                           ("1gpu_over_2gpu",float(a[f"{t}_median_s"])/float(b[f"{t}_median_s"])),
                           ("serial_over_1gpu",a[f"speedup_{t}"]),("serial_over_2gpu",b[f"speedup_{t}"]))}))
    write(ROOT/"polus-p100-scaling.csv",gpu)

    old=read(ROOT/"historical/starling/layouts-64-O3.csv")
    comparison=[]
    for layout in ("64x1","16x4","4x16"):
        for n in (128,512):
            item=same_case(rows,"Starling",n,1.,layout)[0]
            candidates=[r for r in old if int(r["n"])==n and
                        f'{r["ranks"]}x{r["threads"]}'==layout and r["hosts"]==item["hosts"] and r["dims"]==item["dims"]]
            assert len(candidates)==5,(layout,n)
            comparison.append(dict(n=n,layout=layout,hosts=item["hosts"],dims=item["dims"],new_job=item["job_ids"],
                              historical_job=" ".join(sorted({r["job_id"] for r in candidates})),
                              **{f"{timer}_{label}":result for timer,field in (("solve","solve_wall_seconds"),
                                  ("full","full_run_seconds"))
                                  for label,result in (("historical",median(float(r[field]) for r in candidates)),
                                                       ("current",item[f"{timer}_median_s"]))}))
    write(ROOT/"starling-historical-comparison.csv",comparison)


def memory(evidence):
    rows=[]
    for file in sorted(evidence.glob("gpu-peak.*.csv")):
        jid=file.name.split(".")[1]
        data=defaultdict(list)
        with file.open(newline="") as stream:
            for stamp,pci,amount in list(csv.reader(stream,skipinitialspace=True))[1:]:
                data[pci].append(int(amount.split()[0]))
        for pci, vals in sorted(data.items()):
            if max(vals)>min(vals):
                rows.append(dict(job=jid,pci=pci,minimum_mib=min(vals),peak_mib=max(vals),total_mib=16280))
    write(ROOT/"polus-device-memory.csv",rows)

if __name__=="__main__":
    compare(read(ROOT/"medians.csv"))
    memory(Path(sys.argv[1]))
