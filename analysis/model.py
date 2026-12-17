import pandas as pd, numpy as np, json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
w = pd.read_parquet('data/weekly_selected.parquet'); w=w[(w.date<='2026-09-27')]
P = w.pivot(index='date',columns='city',values='price').ffill(limit=2)
A = w.pivot(index='date',columns='city',values='arr')
rs = pd.read_csv('data/rain_south.csv',index_col=0,parse_dates=True).reindex(P.index)
rw = pd.read_csv('data/rain_west.csv',index_col=0,parse_dates=True).reindex(P.index)
south=['Kolar','Chintamani','Madanapalli','Punganur','Palamaner']; west=['Pimpalgaon Baswant','Narayangaon','Nashik']
CONS={'Bengaluru':'S','Hyderabad':'S','Kochi':'S','Thiruvananthapuram':'S','Coimbatore':'S','Madurai':'S','Nagpur':'S','Mumbai':'W','Pune':'W'}
hub={}
for k,mk,rr in [('S',south,rs),('W',west,rw)]:
    lp=np.log(P[mk]).mean(axis=1); la=np.log(A[mk].sum(axis=1,min_count=1))
    ex=rr.act-rr.norm
    hub[k]=pd.DataFrame({'hub_chg1':lp.diff(1),'hub_chg2':lp.diff(2),'hub_vs_med':lp-lp.rolling(12,min_periods=6).median().shift(1),
        'hub_arr_chg':la-la.rolling(4,min_periods=2).mean().shift(1),
        'rain_recent4':ex.rolling(4).sum(),'rain_lag6_4':ex.rolling(4).sum().shift(6)})
rows=[]
for c,h in CONS.items():
    lp=np.log(P[c])
    f=pd.DataFrame({'own_chg1':lp.diff(1),'own_chg2':lp.diff(2),'own_vs_med':lp-lp.rolling(12,min_periods=6).median().shift(1)})
    f=f.join(hub[h])
    fut=pd.concat([lp.shift(-k) for k in range(1,5)],axis=1).max(axis=1)
    f['y']=((fut-lp)>=np.log(1.3)).astype(float); f.loc[fut.isna()|lp.isna(),'y']=np.nan
    f['city']=c; f['price']=P[c]
    rows.append(f.reset_index())
DALL=pd.concat(rows).rename(columns={'index':'date'})
D=DALL.dropna(subset=['y'])
FEAT=['own_chg1','own_chg2','own_vs_med','hub_chg1','hub_chg2','hub_vs_med','hub_arr_chg','rain_recent4','rain_lag6_4']
D=D.dropna(subset=FEAT)
split=pd.Timestamp('2025-09-30')
tr=D[D.date<=split]; te=D[D.date>split]
print('train',len(tr),'test',len(te),'base rate train',tr.y.mean().round(3),'test',te.y.mean().round(3), te.date.min().date(), te.date.max().date())
models={
 'Baseline: own price momentum only': (['own_chg1','own_chg2','own_vs_med'], make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))),
 'SabziRadar (logistic, + hubs + rain)': (FEAT, make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=0.5))),
 'SabziRadar (gradient boosting)': (FEAT, GradientBoostingClassifier(n_estimators=150,max_depth=2,learning_rate=0.05,subsample=0.8,random_state=0)),
}
res=[]; preds={}
for name,(fs,m) in models.items():
    m.fit(tr[fs],tr.y); ptr=m.predict_proba(tr[fs])[:,1]; pte=m.predict_proba(te[fs])[:,1]
    # threshold maximizing F1 on train
    ths=np.linspace(0.05,0.8,76); f1s=[f1_score(tr.y,ptr>=t,zero_division=0) for t in ths]; th=ths[int(np.argmax(f1s))]
    yh=pte>=th
    res.append(dict(model=name, AUC=round(roc_auc_score(te.y,pte),3), threshold=round(th,2), precision=round(precision_score(te.y,yh,zero_division=0),3),
                    recall=round(recall_score(te.y,yh,zero_division=0),3), F1=round(f1_score(te.y,yh,zero_division=0),3), share_flagged=round(yh.mean(),3), false_alarm_rate=round(((yh)&(te.y.values==0)).sum()/(te.y==0).sum(),3)))
    preds[name]=(pte,th,m,fs)
R=pd.DataFrame(res); print(R.to_string(index=False)); R.to_csv('data/model_results.csv',index=False)
# coefficients
lr=preds['SabziRadar (logistic, + hubs + rain)'][2]
coef=pd.Series(lr[-1].coef_[0],index=FEAT).sort_values(); print(coef.round(3)); coef.to_csv('data/model_coefs.csv')
# lead time on test episodes: onset week = first week price >=1.3x 12wk median... use episodes.csv onsets
E=pd.read_csv('data/episodes.csv',parse_dates=['onset'])
best='SabziRadar (logistic, + hubs + rain)'
te=te.copy(); te['p']=preds[best][0]; th=preds[best][1]
te['p_base']=preds['Baseline: own price momentum only'][0]; thb=preds['Baseline: own price momentum only'][1]
lt=[]
for ep in ['Dec 2025','May 2026']:
    for c in CONS:
        o=E[(E.episode==ep)&(E.city==c)].onset
        if o.empty or pd.isna(o.iloc[0]): continue
        o=o.iloc[0]; g=te[(te.city==c)&(te.date<o)&(te.date>=o-pd.Timedelta(weeks=8))]
        a=g[g.p>=th]; b=g[g.p_base>=thb]
        lt.append(dict(episode=ep,city=c,onset=o.date(),warn_weeks_model=round((o-a.date.min()).days/7,1) if len(a) else 0,
                       warn_weeks_baseline=round((o-b.date.min()).days/7,1) if len(b) else 0))
LT=pd.DataFrame(lt); print(LT.to_string(index=False)); print(LT[['warn_weeks_model','warn_weeks_baseline']].describe().round(2))
print('cities warned >=1 wk ahead: model',(LT.warn_weeks_model>=1).sum(),'/',len(LT),' baseline',(LT.warn_weeks_baseline>=1).sum())
LT.to_csv('data/lead_times.csv',index=False)
te[['date','city','price','y','p']].to_csv('data/test_predictions.csv',index=False)
json.dump({'threshold':float(th),'features':FEAT,'coef':lr[-1].coef_[0].tolist(),'intercept':float(lr[-1].intercept_[0]),
           'mean':lr[0].mean_.tolist(),'scale':lr[0].scale_.tolist()},open('data/model.json','w'))
# fit-all predictions for dashboard: latest risk per city using model trained on train only
D['p']=lr.predict_proba(D[FEAT])[:,1]; D.to_csv('data/all_predictions.csv',index=False)

DA=DALL.dropna(subset=FEAT).copy(); DA['p']=lr.predict_proba(DA[FEAT])[:,1]
DA[['date','city','price','y','p']+FEAT].to_csv('data/risk_all_weeks.csv',index=False)
print('risk_all_weeks last date', DA.date.max())
