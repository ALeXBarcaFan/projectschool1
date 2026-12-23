import numpy as np, pandas as pd
from plotstyle import *
df=pd.read_parquet('clean.parquet'); raw=pd.read_pickle('raw.pkl')
cls=pd.read_csv('classes.csv')

d=raw.Time.diff().dt.total_seconds()
cats={'5 с':(d==5).sum(),'1 с':(d==1).sum(),'2–4 и 6–10 с':((d>1)&(d<=10)&(d!=5)).sum(),'11–21 с':((d>10)&(d<=300)).sum(),'дубли (0 с)':(d==0).sum(),'разрывы > 5 мин':(d>300).sum()}
fig,ax=plt.subplots(figsize=(7,3.2))
y=list(cats)[::-1]; v=[cats[k] for k in y]
ax.barh(y,v,color=PAL[0],height=0.6); ax.set_xscale('log'); ax.grid(axis='y',visible=False)
for yi,vi in zip(y,v): ax.text(vi*1.15,yi,f'{vi:,}'.replace(',',' '),va='center',color='#191919')
ax.set_title('Шаг между соседними записями: 180 900 интервалов (лог. шкала)',loc='left'); ax.set_xlim(1,1e6)
fig.savefig('fig/s_sampling.png'); plt.close(fig)

sm=pd.read_csv('smoothing.csv')
fig,ax=plt.subplots(1,2,figsize=(10,3.2))
ax[0].bar(sm['min'],sm.seg,color=[PAL[0] if s!='2 мин' else PAL[1] for s in sm['min']],width=0.6); ax[0].set_title('Число сегментов',loc='left')
ax[1].bar(sm['min'],sm.chg,color=[PAL[0] if s!='2 мин' else PAL[1] for s in sm['min']],width=0.6); ax[1].set_title('Изменено точек, %',loc='left')
for a,col in zip(ax,['seg','chg']):
    a.grid(axis='x',visible=False); a.set_xlabel('минимальная длина сегмента')
    for x,v in zip(sm['min'],sm[col]): a.text(x,v*1.02+0.05,f'{v:g}',ha='center',color='#191919')
fig.savefig('fig/s_smoothing.png'); plt.close(fig)

cols=[('drill_rate','Проходка,\nм/ч'),('flow','Расход'),('rotor','Ротор,\nоб/мин'),('block_speed','Скорость\nблока'),('trip_rate','Спуск (+)\nподъём (-)'),('slips_open','Клинья\nоткрыты'),('hook_empty','Крюк\nпуст'),('bit_height','Высота\nнад забоем')]
M=cls[[c for c,_ in cols]].copy(); M['bit_height']=np.log1p(M['bit_height'])
N=(M-M.min())/(M.max()-M.min())
N['trip_rate']=M['trip_rate']/M['trip_rate'].abs().max()
from matplotlib.colors import LinearSegmentedColormap
seq=LinearSegmentedColormap.from_list('b',['#f4f8fd','#cce3fd','#84b9f3','#338ced','#1b64be','#0e3d7e'])
fig,ax=plt.subplots(figsize=(11,5))
show=N.copy(); show['trip_rate']=show['trip_rate'].abs()
ax.imshow(show.values,cmap=seq,aspect='auto',vmin=0,vmax=1)
labels={'drill_rate':'{:.1f}','flow':'{:.1f}','rotor':'{:.0f}','block_speed':'{:.1f}','trip_rate':'{:+.1f}','slips_open':'{:.2f}','hook_empty':'{:.2f}','bit_height':'{:.0f} м'}
for i in range(len(cls)):
    for j,(c,_) in enumerate(cols):
        v=cls[c].iloc[i]; ax.text(j,i,labels[c].format(v),ha='center',va='center',fontsize=9,color='white' if show.iloc[i,j]>0.55 else '#191919')
ax.set_xticks(range(len(cols))); ax.set_xticklabels([n for _,n in cols],fontsize=11,fontweight='bold',color='#1F3A5F'); ax.xaxis.tick_top(); ax.tick_params(axis='x',length=0,pad=8)
ax.set_yticks(range(len(cls))); ax.set_yticklabels([f'{l}. {n}' for l,n in zip(cls.label,cls.name)])
ax.grid(False); [s.set_visible(False) for s in ax.spines.values()]
fig.savefig('fig/s_class_profile.png'); plt.close(fig)

fig,ax=plt.subplots(figsize=(8,4))
y=[f'{l}. {n}' for l,n in zip(cls.label,cls.name)][::-1]; h=cls.hours.values[::-1]
ax.barh(y,h,color=PAL[:9][::-1],height=0.65); ax.grid(axis='y',visible=False)
for yi,hi,sh in zip(y,h,cls['share_%'].values[::-1]): ax.text(hi+0.5,yi,f'{hi:.0f} ч ({sh:.0f}%)',va='center',color='#191919')
ax.set_xlim(0,max(h)*1.25); ax.set_title('Суммарная длительность операций',loc='left')
fig.savefig('fig/s_class_hours.png'); plt.close(fig)
