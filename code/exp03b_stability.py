"""EXP03b: stability (random 50% subsets of synthetic set, stratified by type x label, 20 reps) + leakage check (max TF-IDF cosine synth->test vs synth->train)."""
exec(open('exp03_synth_aug.py').read().split("P={}")[0])
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
out=[]
for r in range(20):
    sub=S.groupby(['type','y'],group_keys=False).apply(lambda x:x.sample(frac=.5,random_state=r))
    p,t=fit_predict(aug(sub),te,'c')[:2]; m=metrics(y,p,t); out.append((m['pr_auc'],m['f1'],m['rec']))
o=np.array(out); print('50%% subsets pos+neg (n=%d each): PR-AUC mean %.3f sd %.3f min %.3f | F1 mean %.3f sd %.3f | rec %.3f'%(len(sub),o[:,0].mean(),o[:,0].std(),o[:,0].min(),o[:,1].mean(),o[:,1].std(),o[:,2].mean()))
v=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False).fit(pd.concat([tr.tok,te.tok,S.tok]))
Xs=v.transform(S.tok); st=cosine_similarity(Xs,v.transform(te.tok)).max(1); sr=cosine_similarity(Xs,v.transform(tr.tok)).max(1)
print('max cosine synth->test: median %.2f p95 %.2f max %.2f | synth->train: median %.2f p95 %.2f max %.2f'%(np.median(st),np.percentile(st,95),st.max(),np.median(sr),np.percentile(sr,95),sr.max()))
print('synth items closer to test than train:',int((st>sr).sum()),'/',len(S))
