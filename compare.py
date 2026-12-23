import numpy as np, pandas as pd, time
from cluster import *
df=pd.read_parquet('clean.parquet'); feat=pd.read_parquet('features.parquet')
X,cols=prepare(feat); print(cols)
print(pd.DataFrame(X,columns=cols).corr().round(2))
res={}
t=time.time(); km=fit_kmeans(X); res['KMeans']=km.labels_; print('km',time.time()-t)
t=time.time(); gm=fit_gmm(X); res['GMM']=gm.predict(X); print('gmm',time.time()-t)
t=time.time(); hmm,L=max((fit_hmm(X,df.chunk.values,KMeans(K,n_init=10,random_state=s).fit(X).cluster_centers_) for s in (0,1,2,3,4,42)),key=lambda h:h[0].score(X,h[1])); res['HMM']=hmm.predict(X,L); print('hmm',time.time()-t)
rows=[]
for name,lab in list(res.items()):
    sm=smooth(lab,df.Time)
    res[name+'+smooth']=sm
for name,lab in res.items():
    sil,db=internal_metrics(X,lab); nseg,md=segments_stats(lab,df.Time)
    rows.append([name,round(sil,3),round(db,3),nseg,md,np.bincount(lab,minlength=9).min()])
print(pd.DataFrame(rows,columns=['method','silhouette','DB','n_segments','median_seg_s','min_class_size']).to_string())
a=fit_kmeans(X,1).labels_; b=fit_kmeans(X,2).labels_; print('KMeans seed ARI',adjusted_rand_score(a,b))
print('ARI between methods', {f'{p}-{q}':round(adjusted_rand_score(res[p],res[q]),3) for p,q in [('KMeans','GMM'),('KMeans','HMM'),('GMM','HMM')]})
pd.DataFrame({k:v for k,v in res.items()}).to_parquet('labels_cmp.parquet')
