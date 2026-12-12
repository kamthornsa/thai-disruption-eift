"""EXP03 (method B, quick): LLM-synthesized minority-event augmentation.
Synthetic Thai news (synth_pos.tsv / synth_neg.tsv) written in-session by the assistant LLM under rules:
generic themes only, no dates/years, no named post-2022 events/people; 25 pos + 25 matched hard-neg per type M/E/F/O.
Synthetic rows are added to TRAIN only (<=2022Q4). Test 2023Q1-2025Q4 untouched."""
import re, numpy as np, pandas as pd, warnings, os
warnings.filterwarnings('ignore')
src=open('exp01_tfidf_masking.py').read().split('# ---------------- E1 temporal')[0]
g={'__file__':os.path.abspath('exp01_tfidf_masking.py')}; exec(src,g)
df,COVID,fit_predict,metrics,boot=g['df'],g['COVID'],g['fit_predict'],g['metrics'],g['boot']
from thai_prep import prep
APRIORI=r'(?i)น้ำท่วม|อุทกภัย|น้ำป่า|\S*พายุ\S*|\S*ไต้ฝุ่น|ภัยแล้ง|รัสเซีย|ยูเครน|\S*ฝุ่น\S*|pm2\.5'
evt=lambda s:re.sub(APRIORI,' EVT ',re.sub(COVID,' EVT ',s))
S=pd.concat([pd.read_csv(f,sep='\t',header=None,names=['type','y','theme','text']) for f in ['synth_pos.tsv','synth_neg.tsv']],ignore_index=True)
S['tok']=S.text.map(prep); S['q']='SYN'; S['id']=['S%03d'%i for i in range(len(S))]
print('synthetic:',S.groupby(['type','y']).size().unstack().to_string())
tr=df[df.q<='2022Q4'].copy(); te=df[df.q>'2022Q4'].copy(); y=te.y.values
def aug(sub,mask=False):
    a=pd.concat([tr,sub[['id','tok','q','y','type']]],ignore_index=True)
    a['c']=a.tok.map(evt) if mask else a.tok
    return a
te['c']=te.tok; te_m=te.copy(); te_m['c']=te.tok.map(evt)
strict=S[~S.theme.isin(['tariff','quake'])]
V={'base':(aug(S.iloc[:0]),te),
   '+pos':(aug(S[S.y==1]),te),
   '+pos+neg':(aug(S),te),
   '+pos+neg_strict':(aug(strict),te),
   '+neg_only':(aug(S[S.y==0]),te),
   'EVT_base':(aug(S.iloc[:0],True),te_m),
   'EVT+pos+neg':(aug(S,True),te_m)}
P={}
for k,(a,t) in V.items(): P[k]=fit_predict(a,t,'c')[:2]
R=pd.DataFrame({k:metrics(y,p,t) for k,(p,t) in P.items()}).T
bs=boot(y,P)
for k in V:
    R.loc[k,'pr_lo'],R.loc[k,'pr_hi']=np.percentile(bs[k][:,0],[2.5,97.5])
    if k!='base':
        d=bs[k]-bs['base']; R.loc[k,'dPR']=d[:,0].mean(); R.loc[k,'P(dPR>0)']=(d[:,0]>0).mean(); R.loc[k,'dF1']=d[:,1].mean(); R.loc[k,'P(dF1>0)']=(d[:,1]>0).mean()
print(R.round(3).to_string()); R.to_csv('exp03_synth_aug.csv')
# recall by type (positives only) at chosen threshold
rec={k:te.assign(hit=(p>t)).query('y==1').groupby('type').hit.mean() for k,(p,t) in P.items()}
RT=pd.DataFrame(rec).T; RT['n_pos']=None; print('\nrecall by type (test n:',te.query('y==1').type.value_counts().to_dict(),')'); print(RT.drop(columns='n_pos').round(2).to_string())
RT.to_csv('exp03_recall_by_type.csv')
# false positives by type of negatives? just count
print('\nFP count:',{k:int(((p>t)&(y==0)).sum()) for k,(p,t) in P.items()})
