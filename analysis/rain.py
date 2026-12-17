import pandas as pd, numpy as np
r = pd.read_parquet('data/rain_weekly.parquet')
HUBS = {'South hub (Kolar–Chittoor belt)':['Kolar','Chikkaballapura','Annamayya','Chittoor'], 'West hub (Nashik–Pune)':['Nashik','Pune']}
rows=[]
for _,x in r[r.district.isin(sum(HUBS.values(),[]))].iterrows():
    days=pd.date_range(x.start,x.end); n=len(days)
    for dd in days: rows.append((dd,x.district,x.actual/n if x.actual is not None else np.nan,x.normal/n if x.normal is not None else np.nan))
D=pd.DataFrame(rows,columns=['date','district','act','norm'])
hub={}
for h,ds in HUBS.items():
    g=D[D.district.isin(ds)].groupby('date')[['act','norm']].mean().resample('W-SUN').sum()
    g['excess_mm']=g.act-g.norm; g['dev_pct']=100*(g.act-g.norm)/g.norm.replace(0,np.nan)
    hub[h]=g
    g.to_csv(f"data/rain_{'south' if 'South' in h else 'west'}.csv")
w = pd.read_parquet('data/weekly_selected.parquet'); w=w[w.date<='2026-09-28']
P = w.pivot(index='date',columns='city',values='price'); A=w.pivot(index='date',columns='city',values='arr')
south=['Kolar','Chintamani','Madanapalli','Punganur','Palamaner']; west=['Pimpalgaon Baswant','Narayangaon','Nashik']
for h,mk in [('South hub (Kolar–Chittoor belt)',south),('West hub (Nashik–Pune)',west)]:
    g=hub[h].reindex(P.index)
    lp=np.log(P[mk]).mean(axis=1); la=np.log(A[mk].sum(axis=1,min_count=1))
    ex4=g.act.rolling(4).sum()-g.norm.rolling(4).sum()   # 4-week rainfall excess (mm)
    print('\n',h)
    res=[]
    for k in range(0,11):
        fut=lp.shift(-k)-lp   # price change next k weeks
        fa=la.shift(-k)-la
        m=ex4.notna()&fut.notna()
        res.append((k, round(np.corrcoef(ex4[m],fut[m])[0,1],3) if k>0 else None, round(np.corrcoef(ex4[m&fa.notna()],fa[m&fa.notna()])[0,1],3) if k>0 else None))
    print(pd.DataFrame(res,columns=['weeks_ahead','corr(rain_excess, price change)','corr(rain_excess, arrivals change)']).to_string(index=False))
    # level relation: price level vs rain 4-8 weeks earlier
    for lag in [0,2,4,6,8]:
        m=ex4.shift(lag).notna()&lp.notna()
        print(' lag',lag,'corr(rain excess lagged, log price level)=',round(np.corrcoef(ex4.shift(lag)[m],lp[m])[0,1],3))
