"""EXP01: TF-IDF + LR baselines vs event masking.
E1 temporal split (train <=2022Q4, test 2023Q1-2025Q4); E2 leave-one-event-type-out."""
import re, json, numpy as np, pandas as pd, warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
warnings.filterwarnings('ignore'); RNG=42
D='/'.join(__file__.split('/')[:-2])
tx=pd.read_parquet(f'{D}/../data/D1_preprocessed.parquet').reset_index(drop=True)
tx['id']=['N%04d'%i for i in range(len(tx))]
lab=pd.read_csv(f'{D}/D1_labels_v2_reviewed.csv',dtype=str)
df=tx[['id','tokens_str','quarter_str']].merge(lab[['id','disruption','ประเภท_ตรวจแล้ว','label เดิมตามไตรมาส (D4)']],on='id')
df.columns=['id','tok','q','y','type','d4']; df['y']=df.y.astype(int); df['tok']=df.tok.fillna('')
TYPE={'โรคระบาด':'P','น้ำท่วม/ภัยธรรมชาติทางน้ำ':'F','พลังงาน':'E','การเงิน':'M','อื่นๆ':'O','ไม่มี':'N'}; df['type']=df.type.map(TYPE)
COVID=r'(?i)\S*covid\S*|โควิด|โคโรน่า|ไวรัส|ศบค\.?|วัคซีน|ATK|กักตัว|สายพันธุ์|\S*ติดเชื้อ|\S*ระบาด|เคอร์ฟิว|แซนด์\S*|โอ มิ ครอน|ล็อก ดาวน์|ล็อค ดาวน์|ล็อกดาวน์'
OTHER=r'(?i)น้ำท่วม|อุทกภัย|น้ำป่า|\S*พายุ\S*|\S*ไต้ฝุ่น|ภัยแล้ง|แผ่นดินไหว|ทรัมป์|รัสเซีย|ยูเครน|\S*ฝุ่น\S*|pm2\.5'
def mask(s,which):
    if which in('covid','all'): s=re.sub(COVID,' EVT ',s)
    if which=='all': s=re.sub(OTHER,' EVT ',s)
    return s
for m in ['none','covid','all']: df['t_'+m]=df.tok.map(lambda s:mask(s,m))
KW=r'ผลกระทบ|กระทบ|วิกฤต\S*|เยียวยา|ขาดทุน|หยุดชะงัก|ปิดกิจการ|เลิกจ้าง|หนี้เสีย|ขาดแคลน|ท่วม|เสียหาย|ชะลอตัว|หดตัว|ร่วง|พุ่ง|แพง|ผิดนัด|ฟื้นฟู'
df['kw']=df.tok.str.count(KW)/(df.tok.str.split().str.len()+1)
def model(): return LogisticRegression(C=4.0,class_weight='balanced',max_iter=2000,solver='liblinear')
def vec(): return TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,ngram_range=(1,2),min_df=2,sublinear_tf=True)
def fit_predict(tr,te,col,ycol='y'):
    v=vec(); Xtr=v.fit_transform(tr[col]); Xte=v.transform(te[col]); ytr=tr[ycol].values
    oof=cross_val_predict(model(),Xtr,ytr,cv=StratifiedKFold(5,shuffle=True,random_state=RNG),method='predict_proba')[:,1]
    ths=np.linspace(.05,.95,91); thr=ths[np.argmax([f1_score(tr.y,oof>t) for t in ths])] if ycol=='y' else .5
    p=model().fit(Xtr,ytr).predict_proba(Xte)[:,1]
    return p,thr,v,model().fit(Xtr,ytr)
def metrics(y,p,thr):
    yp=p>thr
    return dict(pr_auc=average_precision_score(y,p),roc_auc=roc_auc_score(y,p),f1=f1_score(y,yp),prec=precision_score(y,yp,zero_division=0),rec=recall_score(y,yp),thr=thr)
def boot(y,ps,B=2000,seed=0):
    rs=np.random.RandomState(seed); n=len(y); out={k:[] for k in ps}
    for _ in range(B):
        i=rs.randint(0,n,n)
        if y[i].sum()==0: continue
        for k,(p,t) in ps.items(): out[k].append((average_precision_score(y[i],p[i]),f1_score(y[i],p[i]>t)))
    return {k:np.array(v) for k,v in out.items()}
log={}
# ---------------- E1 temporal
tr=df[df.q<='2022Q4'].copy(); te=df[df.q>'2022Q4'].copy(); y=te.y.values
tr['yw']=tr.d4.astype(float).astype(int)
print(f'E1 train n={len(tr)} pos={tr.y.sum()} | test n={len(te)} pos={y.sum()}')
P={}
P['majority (all 0)']=(np.zeros(len(te)),.5)
P['keyword density']=(te.kw.values,np.quantile(tr.kw,1-tr.y.mean()))
p,t,_,_=fit_predict(tr,te,'t_none','yw'); P['TF-IDF+LR, weak label (D4)']=(p,t)
for m in ['none','covid','all']:
    p,t,v,mdl=fit_predict(tr,te,'t_'+m); P[f'TF-IDF+LR, content label, mask={m}']=(p,t)
    if m in('none','all'):
        fn=np.array(v.get_feature_names_out()); c=mdl.coef_[0]; log[f'top_pos_{m}']=fn[np.argsort(-c)[:25]].tolist()
rows=[]
for k,(p,t) in P.items():
    r=metrics(y,p,t) if p.std()>0 else dict(pr_auc=y.mean(),roc_auc=.5,f1=0,prec=0,rec=0,thr=t); r['model']=k; rows.append(r)
R=pd.DataFrame(rows).set_index('model')
bs=boot(y,{k:v for k,v in P.items() if v[0].std()>0})
for k,a in bs.items():
    R.loc[k,'pr_auc_lo'],R.loc[k,'pr_auc_hi']=np.percentile(a[:,0],[2.5,97.5]); R.loc[k,'f1_lo'],R.loc[k,'f1_hi']=np.percentile(a[:,1],[2.5,97.5])
base='TF-IDF+LR, content label, mask=none'
for k in bs:
    if k==base: continue
    dd=bs[k]-bs[base]; R.loc[k,'dPR_vs_nomask']=dd[:,0].mean(); R.loc[k,'P(dPR>0)']=(dd[:,0]>0).mean(); R.loc[k,'dF1_vs_nomask']=dd[:,1].mean(); R.loc[k,'P(dF1>0)']=(dd[:,1]>0).mean()
print(R.round(3).to_string())
# per-type recall in test
pt=te.assign(**{k:(P[k][0]>P[k][1]) for k in P if 'content' in k})
print('\nrecall by event type in test:'); print(pt[pt.y==1].groupby('type')[[k for k in P if 'content' in k]].mean().round(2).assign(n=pt[pt.y==1].groupby('type').size()).to_string())
R.to_csv(f'{D}/experiments/exp01_E1_temporal.csv')
# ---------------- E2 leave-one-event-type-out
res=[]
for T in ['P','F','O','M','E']:
    for s in range(10):
        rs=np.random.RandomState(100+s); neg=df[df.y==0]; hold=neg.sample(frac=.25,random_state=rs)
        te2=pd.concat([df[(df.type==T)],hold]); tr2=df.drop(te2.index)
        for m in ['none','covid','all']:
            v=vec(); X=v.fit_transform(tr2['t_'+m]); p=model().fit(X,tr2.y).predict_proba(v.transform(te2['t_'+m]))[:,1]
            res.append(dict(type=T,seed=s,mask=m,n_pos=int(te2.y.sum()),pr_auc=average_precision_score(te2.y,p),roc_auc=roc_auc_score(te2.y,p),prev=te2.y.mean()))
E2=pd.DataFrame(res); S=E2.groupby(['type','mask']).agg(n_pos=('n_pos','first'),prev=('prev','mean'),pr_auc=('pr_auc','mean'),pr_sd=('pr_auc','std'),roc_auc=('roc_auc','mean')).round(3)
print('\nE2 leave-one-event-type-out (10 negative splits):'); print(S.to_string())
w=E2.pivot_table(index=['type','seed'],columns='mask',values='pr_auc'); print('\nwins mask=all vs none per type:',((w['all']>w['none']).groupby('type').mean()).round(2).to_dict())
S.to_csv(f'{D}/experiments/exp01_E2_loeo.csv')
print('\ntop + features (no mask):',log['top_pos_none'][:20]); print('top + features (mask all):',log['top_pos_all'][:20])
json.dump(log,open(f'{D}/experiments/exp01_features.json','w'),ensure_ascii=False,indent=1)
