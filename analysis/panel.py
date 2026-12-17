import pandas as pd, numpy as np
t = pd.read_parquet('data/tomato_norm.parquet')
SEL = {
 # producer hubs
 'Kolar':('Kolar','producer'), 'Chintamani':('Chintamani','producer'), 'Madanapalli':('Madanapalli','producer'),
 'Punganur':('Punganur','producer'), 'Palamaner':('Palamaner','producer'), 'Mulakalacheruvu':('Mulakalacheruvu','producer'),
 'Pimpalgaon Baswant':('Pimpalgaon Baswant','producer'), 'Junnar(Narayangaon)':('Narayangaon','producer'), 'Nasik':('Nashik','producer'),
 # consumer cities
 'Binny Mill (F&V), Bengaluru':('Bengaluru','consumer'), 'Bowenpally':('Hyderabad','consumer'),
 'Mumbai':('Mumbai','consumer'), 'Pune':('Pune','consumer'), 'Ernakulam Market':('Kochi','consumer'),
 'Chala Market':('Thiruvananthapuram','consumer'), 'RSPuram(Uzhavar Sandhai )':('Coimbatore','consumer'),
 'Anna nagar(Uzhavar Sandhai )':('Madurai','consumer'), 'Nagpur':('Nagpur','consumer'),
}
alias = {'APMC Mumbai':'Mumbai','APMC Pimpalgaon Baswant':'Pimpalgaon Baswant','Junnar(Narayangaon)':'Junnar(Narayangaon)',
         'Binny Mill (FF&V) Bengaluru':'Binny Mill (F&V), Bengaluru','APMC Pune':'Pune','APMC Nasik':'Nasik'}
t['mkt2'] = t['mkt'].replace(alias)
s = t[t.mkt2.isin(SEL)].copy()
print(s.groupby(['mkt2','district','state']).agg(n=('date','count'), a=('date','min'), b=('date','max')).to_string())
s['city'] = s.mkt2.map(lambda m: SEL[m][0]); s['role'] = s.mkt2.map(lambda m: SEL[m][1])
# daily dedupe (renamed duplicates on same day -> mean)
dd = s.groupby(['city','role','state','district','date']).agg(price=('price_kg','mean'), arr=('arrivals_tonnes','sum')).reset_index()
dd.to_parquet('data/daily_selected.parquet')
w = dd.set_index('date').groupby(['city','role','state','district']).resample('W-SUN').agg({'price':'mean','arr':'sum'}).reset_index()
w.loc[w.arr==0,'arr']=np.nan
w.to_parquet('data/weekly_selected.parquet')
cov = w.groupby('city').price.apply(lambda x: x.notna().mean()).sort_values()
print(cov)
P = w.pivot(index='date', columns='city', values='price')
print(P.index.min(), P.index.max(), len(P))
# overall spike periods: median across all tomato markets weekly
allw = t.set_index('date').groupby('mkt').price_kg.resample('W-SUN').mean().reset_index()
med = allw.groupby('date').price_kg.median()
med.to_csv('data/allmarket_median_weekly.csv')
print(med.resample('ME').mean().round(1).to_string())
