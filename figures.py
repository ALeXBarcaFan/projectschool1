import numpy as np, pandas as pd
from plotstyle import *
from run import NAMES, ORDER
df=pd.read_parquet('clean.parquet'); fl=pd.read_parquet('final_labels.parquet'); lab=fl.label.values
names=[f'{i+1}. {NAMES[k]}' for i,k in enumerate(ORDER)]
CL={i+1:PAL[i] for i in range(9)}

def strip(ax,t,l):
    ch=np.r_[0,np.flatnonzero(np.diff(l))+1]; en=np.r_[ch[1:],len(l)]
    for s,e in zip(ch,en):
        tt=t.iloc[s:e]; g=np.flatnonzero(tt.diff().dt.total_seconds().values>300)
        for a,b in zip(np.r_[0,g],np.r_[g,len(tt)]):
            end=tt.iloc[b-1]
            if b==len(tt) and e<len(t) and (t.iloc[e]-end).total_seconds()<=300: end=t.iloc[e]
            ax.axvspan(tt.iloc[a],end,color=CL[l[s]],lw=0)
    ax.set_yticks([]); ax.grid(False)
def legend(fig):
    from matplotlib.patches import Patch
    fig.legend([Patch(color=CL[i+1]) for i in range(9)],names,ncol=3,loc='lower center',bbox_to_anchor=(0.5,-0.02),frameon=False,fontsize=10)

fig,ax=plt.subplots(3,1,figsize=(12,7),sharex=True,gridspec_kw={'height_ratios':[3,2,0.8]})
s=df.iloc[::10].copy(); s.loc[s.Time.diff().dt.total_seconds()>1000,['Depth','BitPosition','InletFlow']]=np.nan
ax[0].plot(s.Time,s.Depth-s.BitPosition,color='#191919',lw=1); ax[0].invert_yaxis(); ax[0].set_title('Глубина долота от устья, м',loc='left')
ax[0].plot(s.Time,s.Depth,color='#999999',lw=1,ls='--'); ax[0].text(s.Time.iloc[-1],s.Depth.iloc[-1],' забой',color='#666666',va='center')
ax[1].plot(s.Time,s.InletFlow,color='#191919',lw=0.6); ax[1].set_title('Расход раствора',loc='left')
strip(ax[2],df.Time,lab); ax[2].set_title('Классы операций',loc='left')
import matplotlib.dates as md; ax[2].xaxis.set_major_formatter(md.DateFormatter('%d.%m')); ax[2].text(pd.Timestamp('2026-05-11 01:00'),0.5,'нет\nзаписи',ha='center',va='center',fontsize=9,color='#444444')
fig.subplots_adjust(bottom=0.2); legend(fig); fig.savefig('fig/timeline_classes.png'); plt.close(fig)

def zoomc(t0,h,out,title):
    t0=pd.Timestamp(t0); m=(df.Time>=t0)&(df.Time<t0+pd.Timedelta(hours=h)); w=df[m]; l=lab[m.values]
    cols=[('BitPosition','Высота долота над забоем, м'),('TravelingBlockPosition','Талевый блок, м'),('HL','Вес на крюке (HL)'),('InletFlow','Расход'),('Turn_rotor','Ротор, об/мин'),('WedgePosition','Клинья (0 = на клиньях)')]
    fig,ax=plt.subplots(len(cols)+1,1,figsize=(16,8.6),sharex=True,gridspec_kw={'height_ratios':[1]*len(cols)+[0.6]})
    for a,(c,tt) in zip(ax,cols): a.plot(w.Time,w[c],color='#191919',lw=0.9); a.set_title(tt,loc='left',fontsize=12)
    strip(ax[-1],w.Time,l); ax[-1].set_title('Классы',loc='left',fontsize=9); import matplotlib.dates as md; ax[-1].xaxis.set_major_formatter(md.DateFormatter('%H:%M'))
    fig.subplots_adjust(hspace=0.6,right=0.78)
    from matplotlib.patches import Patch
    present=sorted(set(l))
    fig.legend([Patch(color=CL[i]) for i in present],[names[i-1] for i in present],loc='center left',bbox_to_anchor=(0.79,0.5),frameon=False,fontsize=13)
    fig.savefig(out); plt.close(fig)
zoomc('2026-05-09 06:00',3,'fig/zoom_drilling.png','Пример: бурение, проработка, наращивание')
zoomc('2026-05-13 05:30',3,'fig/zoom_tripout.png','Пример: подъём инструмента')
zoomc('2026-05-07 15:00',3,'fig/zoom_tripin.png','Пример: спуск инструмента')
zoomc('2026-05-15 08:00',4,'fig/zoom_mixed.png','Пример: смешанный участок')

raw=pd.read_pickle('raw.pkl'); r=df.iloc[::10].copy(); r['WedgePosition']=pd.to_numeric(raw.WedgePosition).iloc[::10]; r['Turn_rotor']=pd.to_numeric(raw.Turn_rotor).iloc[::10]
cols=[('BitPosition','Высота долота над забоем, м'),('HL','Вес на крюке (HL)'),('InletFlow','Расход раствора'),('Turn_rotor','Обороты ротора'),('WedgePosition','Клинья (0 = на клиньях)')]
r.loc[r.Time.diff().dt.total_seconds()>1000,[c for c,_ in cols]]=np.nan
fig,ax=plt.subplots(len(cols),1,figsize=(16,8.2),sharex=True)
import matplotlib.dates as md
for a,(c,t) in zip(ax,cols): a.plot(r.Time,r[c],color=PAL[0],lw=0.6); a.set_title(t,loc='left',fontsize=12)
ax[-1].xaxis.set_major_formatter(md.DateFormatter('%d.%m')); fig.subplots_adjust(hspace=0.55); fig.savefig('fig/raw_overview.png'); plt.close(fig)
