"""EXP02: robustness of event masking. Lexicon restricted to terms knowable from training period (<=2022);
replace-with-EVT vs delete. Temporal split only."""
import re, numpy as np, pandas as pd, warnings, importlib.util
warnings.filterwarnings('ignore')
spec=importlib.util.spec_from_file_location('e1','exp01_tfidf_masking.py')
src=open('exp01_tfidf_masking.py').read().split('# ---------------- E1 temporal')[0]
g={'__file__':__import__('os').path.abspath('exp01_tfidf_masking.py')}; exec(src,g)
df,COVID,fit_predict,metrics,boot=g['df'],g['COVID'],g['fit_predict'],g['metrics'],g['boot']
APRIORI=r'(?i)น้ำท่วม|อุทกภัย|น้ำป่า|\S*พายุ\S*|\S*ไต้ฝุ่น|ภัยแล้ง|รัสเซีย|ยูเครน|\S*ฝุ่น\S*|pm2\.5'   # no ทรัมป์ / แผ่นดินไหว
FULL=APRIORI+r'|ทรัมป์|แผ่นดินไหว'
V={'none':lambda s:s,
   'all_full_EVT':lambda s:re.sub(FULL,' EVT ',re.sub(COVID,' EVT ',s)),
   'all_apriori_EVT':lambda s:re.sub(APRIORI,' EVT ',re.sub(COVID,' EVT ',s)),
   'all_apriori_DROP':lambda s:re.sub(APRIORI,' ',re.sub(COVID,' ',s)),
   'all_apriori_TYPED':lambda s:re.sub(APRIORI,' EVT_NAT ',re.sub(COVID,' EVT_PAN ',s))}
for k,f in V.items(): df['v_'+k]=df.tok.map(f)
tr=df[df.q<='2022Q4']; te=df[df.q>'2022Q4']; y=te.y.values
P={k:fit_predict(tr,te,'v_'+k)[:2] for k in V}
R=pd.DataFrame({k:metrics(y,p,t) for k,(p,t) in P.items()}).T
bs=boot(y,P)
for k in V:
    R.loc[k,'pr_lo'],R.loc[k,'pr_hi']=np.percentile(bs[k][:,0],[2.5,97.5])
    if k!='none':
        d=bs[k]-bs['none']; R.loc[k,'dPR']=d[:,0].mean(); R.loc[k,'P(dPR>0)']=(d[:,0]>0).mean(); R.loc[k,'dF1']=d[:,1].mean(); R.loc[k,'P(dF1>0)']=(d[:,1]>0).mean()
print(R.round(3).to_string()); R.to_csv('exp02_mask_robustness.csv')
