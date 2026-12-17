import pandas as pd, numpy as np
d = pd.read_parquet('data/daily_selected.parquet')
d = d[d.date <= '2026-09-28']
P = d.pivot_table(index='date', columns='city', values='price').asfreq('D')
P = P.ffill(limit=3)
L = np.log(P)
# 7-day log change, sampled daily
R = L.diff(7)
roles = d.drop_duplicates('city').set_index('city').role
prods = [c for c in P if roles[c]=='producer']; cons = [c for c in P if roles[c]=='consumer']
rows=[]
for p in prods:
    for c in cons:
        best=None
        cc={}
        for k in range(0,22):  # days
            x = R[p]; y = R[c].shift(-k)
            m = x.notna() & y.notna()
            if m.sum()<200: continue
            cc[k]=np.corrcoef(x[m], y[m])[0,1]
        if not cc: continue
        k=max(cc,key=cc.get)
        rows.append(dict(producer=p, consumer=c, best_lag_days=k, corr_at_best=round(cc[k],3), corr_lag0=round(cc[0],3)))
ll=pd.DataFrame(rows)
ll.to_csv('data/leadlag_pairs.csv', index=False)
print(ll.sort_values(['consumer','corr_at_best'],ascending=[True,False]).groupby('consumer').head(3).to_string(index=False))
# reverse direction check: does consumer lead producer?
rev=[]
for p in prods:
    for c in cons:
        cc={}
        for k in range(1,22):
            x=R[c]; y=R[p].shift(-k); m=x.notna()&y.notna()
            if m.sum()<200: continue
            cc[k]=np.corrcoef(x[m],y[m])[0,1]
        if cc: rev.append(max(cc.values()))
print('mean best corr prod->cons', ll.corr_at_best.mean().round(3), ' cons->prod', np.mean(rev).round(3))
