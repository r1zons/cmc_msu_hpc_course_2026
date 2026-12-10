from collections import defaultdict
from itertools import product
import math
from summarize import ROOT,read,write

LENGTHS=(1.,math.pi)
GRIDS=(128,256,512)
POLUS_STANDARD=(("serial",1,1),*(("MPI",r,1) for r in (1,4,8,16,32)),
                *(("hybrid",r,4) for r in (1,2,4,8)),
                *(("OpenMP",1,q) for q in (1,4,8,10,16,20)))
POLUS_LARGE=(("serial",1,1),("OpenMP",1,20),("MPI",20,1),("hybrid",20,8),("gpu1",1,0),("gpu2",2,0))
STARLING_STANDARD=(("serial",1,1),*((f"{r}x{q}",r,q) for r,q in ((64,1),(32,2),(16,4),(8,8),(4,16))))
STARLING_LARGE=(("serial",1,1),*((f"{r}x{q}",r,q) for r,q in ((64,1),(32,2),(4,16),(16,4))))
STARLING_96=(("96x1",96,1),("24x4",24,4))

def coverage(rows):
    by_key=defaultdict(list)
    for r in rows:
        key=(r["cluster"],r["phase"],int(r["n"]),float(r["length"]),r["mode"],int(r["ranks"]),int(r["threads"]))
        by_key[key].append(r)
    specs=(
        ("Polus","standard",GRIDS,LENGTHS,POLUS_STANDARD),
        ("Polus","large",(1000,),LENGTHS,POLUS_LARGE),
        ("Starling","standard",GRIDS,LENGTHS,STARLING_STANDARD),
        ("Starling","large",(1000,),LENGTHS,STARLING_LARGE),
        ("Starling","96",(512,1000),(1.,),STARLING_96),
    )
    result=[]
    for cluster,phase,grids,lengths,layouts in specs:
        for n,l,(mode,p,q) in product(grids,lengths,layouts):
            # At 10 threads the separate reused split is an extra measurement.
            # The required one-socket case has its own masks and five valid rows.
            rows=by_key[cluster,phase,n,l,mode,p,q]
            rep=max((int(r["repeats"]) for r in rows),default=0)
            threshold=5 if cluster=="Starling" and phase=="standard" and n==512 and l==1 and p>1 else 3
            if rows:
                assert rep>=threshold, (cluster,phase,n,l,mode,p,q,rep)
                expected_k=18 if n==1000 else 20
                assert all(int(r["steps"])==expected_k for r in rows)
                assert all(math.isclose(float(r["tau"]),0.5*l/(math.sqrt(3)*n),rel_tol=1e-13) for r in rows)
                assert all(int(r["physical_cores"]) == p*q for r in rows if cluster=="Starling")
            result.append(dict(cluster=cluster,phase=phase,n=n,length=l,mode=mode,ranks=p,threads=q,
                               min_repeats=threshold,valid_repeats=rep,state="complete" if rows else "missing",
                               jobs=" ".join(dict.fromkeys(r["job_ids"] for r in rows))))
    return result

if __name__=="__main__":
    result=coverage(read(ROOT/"medians.csv"))
    write(ROOT/"coverage.csv",result)
    for platform,phase in dict.fromkeys((r["cluster"],r["phase"]) for r in result):
        sub=[r for r in result if (r["cluster"],r["phase"])==(platform,phase)]
        print(platform,phase,sum(r["state"]=="complete" for r in sub),len(sub))
