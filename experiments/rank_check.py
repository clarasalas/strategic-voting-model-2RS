"""Quick check on the core set: is rank's difference from margin only that rank sees nobody as safe?

Compares rank (top 3) with margin when deserters may also go to safe candidates. Exploratory.
"""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from multiprocessing import Pool
import config_0_1 as c, numpy as np, pandas as pd
from runoff.simulate import settle, runoff_pair
from runoff.outcomes import outcomes
A=[('rank 3',c.Rank(3),'contention')]+[(f'margin {d} {n}',c.Margin(d),k) for d in (3,6) for n,k in (('safe included','can_qualify'),('default','contention'))]
def job(it):
    g,i,s=it; b=outcomes(s,s.favourite); out=[]
    for n,r,k in A:
        for sd in range(20):
            o=outcomes(s,settle(s,r,'desertion',.1,sd,destination=k)[2])
            out.append((n,g,o['favourite'],100*((o['first'],o['second'])!=(b['first'],b['second'])),o['acceptable_finalist']-b['acceptable_finalist']))
    return out
if __name__=='__main__':
    with Pool() as p: d=pd.DataFrame([x for r in p.map(job,c.core_set(20261225,.4)) for x in r],columns=['model','case','favourite','flip','gain'])
    print(d.pivot_table(index='model',columns='case',values=['favourite','flip','gain'],sort=False).round(1).to_string())
