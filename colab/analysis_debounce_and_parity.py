import pandas as pd, numpy as np, re, sys, json
from sklearn.metrics import f1_score, confusion_matrix
h=open('../wokwi/model_params.h').read()
g=lambda n:np.array([float(v.strip().rstrip('f')) for v in re.search(n+r'\[\d+\] = \{(.*?)\}',h).group(1).split(',')])
mu,sd,W1,b1,W2,b2,W3,b3=[g(n) for n in ['SCALER_MEAN','SCALER_STD','W1','B1','W2','B2','W3','B3']]
W1=W1.reshape(16,6);W2=W2.reshape(8,16);THR=float(re.search(r'FIRE_THRESHOLD ([\d.]+)',h).group(1))
raw=pd.read_csv(sys.argv[1]); raw=raw.drop(columns=[c for c in raw.columns if c.startswith('Unnamed')])
L='Fire Alarm'; raw['session']=(raw.CNT.diff()<0).cumsum(); raw['t']=raw.groupby('session').cumcount()
df=raw[raw.session.isin([0,2,3])].reset_index(drop=True)
F=["Humidity[%]","TVOC[ppb]","eCO2[ppm]","Raw H2","Raw Ethanol","PM2.5"]; LM=np.array([0,1,1,0,0,1])==1
base=df.groupby("session")[F].apply(lambda g:g.iloc[:30].median()); B=base.loc[df.session].to_numpy(np.float32); X0=df[F].to_numpy(np.float32)
X=X0-B; X[:,LM]=np.log1p(np.maximum(X0[:,LM],0))-np.log1p(np.maximum(B[:,LM],0))
y=df[L].to_numpy(np.int32); s=df.session.to_numpy(); t=df.t.to_numpy()
BLOCK,PURGE=600,60
def blocked_split(mask, seed, frac=(0.70,0.15,0.15)):
    idx=np.flatnonzero(mask); blk=s[idx]*100000+t[idx]//BLOCK; ub=np.unique(blk)
    fire_blk=pd.Series(y[idx]).groupby(blk).mean().reindex(ub).to_numpy()>=0.5
    rng=np.random.default_rng(seed); role={}
    for grp in (ub[fire_blk],ub[~fire_blk]):
        gg=grp.copy(); rng.shuffle(gg)
        n_te=max(1,int(round(len(gg)*frac[2]))) if frac[2]>0 else 0; n_va=max(1,int(round(len(gg)*frac[1])))
        role.update({b:2 for b in gg[:n_te]}); role.update({b:1 for b in gg[n_te:n_te+n_va]})
    r=np.array([role.get(b,0) for b in blk]); pos=t[idx]%BLOCK
    pr=np.array([role.get(b-1,0) for b in blk]); nr=np.array([role.get(b+1,0) for b in blk])
    near=((pos<PURGE)&(pr!=r))|((pos>=BLOCK-PURGE)&(nr!=r))
    return idx[(r==0)&~near], idx[r==1], idx[r==2], blk, r
tr,va,te,blk,role=blocked_split(np.ones(len(y),bool),42)
Z=(X-mu)/sd; p=1/(1+np.exp(-(np.maximum(np.maximum(Z@W1.T+b1,0)@W2.T+b2,0)@W3+b3[0])))
print('reproduced test n',len(te),'F1',round(f1_score(y[te],p[te]>=THR),4),'(colab 0.9207)')
# state machine per contiguous test block
def debounce(pp,on=3,off=10):
    st=0;pc=nc=0;out=[]
    for q in pp:
        if q>=THR: pc+=1;nc=0
        else: nc+=1;pc=0
        if pc>=on: st=1
        elif st==1 and nc>=off: st=0
        out.append(st)
    return np.array(out)
alarm=np.zeros(len(y),int); events_fp=0; neg_blocks=0; neg_blocks_fp=0
for b in np.unique(blk[te]):
    ii=te[blk[te]==b]; ii=ii[np.argsort(t[ii])]
    a=debounce(p[ii]); alarm[ii]=a
    if y[ii].mean()<.5:
        neg_blocks+=1; e=int(((np.diff(np.r_[0,a])==1)&(y[ii]==0)).sum()); events_fp+=e; neg_blocks_fp+=e>0
raw_pred=(p[te]>=THR).astype(int)
def far(yt,pr):
    tn,fp,fn,tp=confusion_matrix(yt,pr,labels=[0,1]).ravel(); return fp/(fp+tn), fn/(fn+tp), f1_score(yt,pr)
r1=far(y[te],raw_pred); r2=far(y[te],alarm[te])
print('per-sample   FAR %.3f MISS %.3f F1 %.3f'%r1); print('debounced    FAR %.3f MISS %.3f F1 %.3f'%r2)
print('fire-free test blocks',neg_blocks,'with >=1 false alarm event',neg_blocks_fp,'events',events_fp)
# where are the false positives?
fp=te[(raw_pred==1)&(y[te]==0)]; print('FP by session',pd.Series(s[fp]).value_counts().to_dict(),' negatives in test by session',pd.Series(s[te][y[te]==0]).value_counts().to_dict())
json.dump(dict(per_sample=dict(zip(['FAR','MISS','F1'],r1)),debounced=dict(zip(['FAR','MISS','F1'],r2)),neg_blocks=neg_blocks,neg_blocks_fp=int(neg_blocks_fp),fp_events=events_fp),open('debounce_result.json','w'),indent=1)
for b in np.unique(blk[te]):
    ii=te[blk[te]==b]
    if y[ii].mean()<.5: print('neg block session',s[ii][0],'t',t[ii].min(),'-',t[ii].max(),'FP share',round((p[ii]>=THR).mean(),3),'median p',round(float(np.median(p[ii])),3))
print('S0 fire onset t=', int(t[(s==0)&(y==1)].min()))
