import warnings; warnings.filterwarnings('ignore')
import inspect, numpy as np, pandas as pd
import features as F
from cluster import *
df=pd.read_parquet('clean.parquet'); raw=pd.read_pickle('raw.pkl'); fl=pd.read_parquet('final_labels.parquet'); fin=fl.label.values; r=fl.raw.values
f=F.build(df); X,_=prepare(f)
km=lambda X,s=42,n=100: KMeans(K,n_init=n,random_state=s).fit(X)
P=lambda *a: print(*a,flush=True)
P('seeds',[round(adjusted_rand_score(km(X,s).labels_,r),4) for s in range(10)])
fit=lambda f,T: smooth(km(prepare(f)[0]).labels_,T)
for th in (.5,.7,.8,.9,.95):
    d=df.copy(); d['WedgePosition']=(raw.WedgePosition>=th).astype(float); P('threshold',th,round(adjusted_rand_score(fit(F.build(d),d.Time),fin),3))
keep=~raw.Time.duplicated().values; d=df[keep].reset_index(drop=True); P('drop dups',round(adjusted_rand_score(fit(F.build(d),d.Time),fin[keep]),4))
Xp=np.c_[X,StandardScaler().fit_transform(np.log1p(f[['pressure']]))]; P('with pressure',round(adjusted_rand_score(smooth(km(Xp).labels_,df.Time),fin),3))
g=f.copy(); d=df.copy(); d['Turn_rotor']=raw.Turn_rotor.astype(float).abs(); P('abs neg rotor',round(adjusted_rand_score(fit(F.build(d),df.Time),fin),3))
src=inspect.getsource(F.chunk_features)
for name,k in (('half',.5),('x0.75',.75),('x1.5',1.5),('double',2)):
    s=src
    for w in ('10min','15min','2min','5min'): s=s.replace(f'"{w}"',f'"{int(int(w[:-3])*60*k)}s"')
    ns=dict(vars(F)); exec(s,ns); ff=pd.concat([ns['chunk_features'](q) for _,q in df.groupby('chunk')],ignore_index=True)
    l=fit(ff,df.Time); P('windows',name,round(adjusted_rand_score(l,fin),3),segments_stats(l,df.Time))
rows=[]
for nm,w,ms in [('без','0s',0),('1 мин','30s',60),('2 мин','60s',120),('5 мин','120s',300),('10 мин','300s',600)]:
    l=r if ms==0 else smooth(r,df.Time,w,ms); n,md=segments_stats(l,df.Time); rows.append([nm,n,round((l!=r).mean()*100,2),md,len(set(l))]+[round(v,3) for v in internal_metrics(X,l)])
S=pd.DataFrame(rows,columns=['min','seg','chg','med','classes','sil','db']); S.to_csv('smoothing.csv',index=False); P(S.to_string())
t=(df.Time-df.Time.iloc[0]).dt.total_seconds().values
c=np.r_[0,np.flatnonzero(np.diff(r))+1]; en=np.r_[c[1:],len(r)]; du=t[en-1]-t[c]+1; sh=np.flatnonzero(du<120)
P('short segs',len(sh),'of',len(c),'pts%',round((en-c)[sh].sum()/len(r)*100,2),'median s',np.median(du[sh]),'ABA',sum(0<k<len(c)-1 and r[c[k-1]]==r[c[k+1]] for k in sh))
mp=pd.Series(fin).groupby(r).agg(lambda s:s.mode()[0]); P('short by class',pd.Series(mp[r[c[sh]]].values).value_counts().sort_index().to_dict())
dt=df.Time.diff().dt.total_seconds().fillna(0); dt=dt.where(dt<=300,0); dd=df.Time.dt.strftime('%d.%m')
P((dt.groupby([dd,fin]).sum().unstack(fill_value=0)/3600).round(1).to_string())
for a in range(1,10): P(a,np.percentile(df.BitPosition[fin==a],[5,25,50,75,95]).round(1), 'depth from surface',np.percentile((df.Depth-df.BitPosition)[fin==a],[5,50,95]).round(0))
x=raw.Turn_rotor.astype(float); P('neg rotor values',x[x<-1].round(1).value_counts().head(5).to_dict(),'by day',dd[x<-1].value_counts().to_dict(),'flow',raw.InletFlow[x<-1].median())
def zoom(a,b):
    k=(df.Time>=a)&(df.Time<b); q=fin[k]; T=df.Time[k].reset_index(drop=True); c=np.r_[0,np.flatnonzero(np.diff(q))+1]; P([(str(T[i])[11:19],int(q[i])) for i in c])
zoom('2026-05-09 06:00','2026-05-09 09:00'); zoom('2026-05-13 05:30','2026-05-13 08:30')
