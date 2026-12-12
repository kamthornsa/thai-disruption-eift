"""Run after annotator #2 returns the file:  python3 compute_agreement.py annotator2_blind_test830_DONE.xlsx
Outputs Cohen's kappa (binary + type), confusion, per-type agreement, disagreement list for adjudication."""
import sys, pandas as pd, numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix
a=pd.read_excel(sys.argv[1],sheet_name='ติดป้าย').rename(columns={'disruption (0/1)':'a2','ประเภท':'a2_type','ความมั่นใจ (1-3)':'a2_conf'})
k=pd.read_csv('blind_key_DO_NOT_SHARE.csv'); m=k.merge(a[['blind_id','a2','a2_type','a2_conf','หมายเหตุ','พาดหัว']],on='blind_id')
done=m[m.a2.notna()].copy(); done['a2']=done.a2.astype(int)
def kap(df,name):
    k1=cohen_kappa_score(df.y,df.a2); t1=df['ประเภท_ตรวจแล้ว'].fillna('ไม่มี'); t2=df.a2_type.fillna('ไม่มี')
    print(f'{name}: n={len(df)} pos(gold)={df.y.sum()} pos(a2)={df.a2.sum()} | raw agree={np.mean(df.y==df.a2):.3f} | kappa(binary)={k1:.3f} | kappa(6-type)={cohen_kappa_score(t1,t2):.3f}')
    print(pd.DataFrame(confusion_matrix(df.y,df.a2),index=['gold 0','gold 1'],columns=['a2 0','a2 1']))
kap(done,'all completed'); kap(done[done.blind_id<='B300'],'core B001-B300')
print('\nagreement on gold positives by type:'); print(done[done.y==1].groupby('ประเภท_ตรวจแล้ว').apply(lambda x:(x.a2==1).mean()).round(2))
dis=done[done.y!=done.a2].sort_values('blind_id'); dis.to_excel('disagreements_for_adjudication.xlsx',index=False)
print(f'\n{len(dis)} disagreements -> disagreements_for_adjudication.xlsx (adjudicate together, then build adjudicated gold)')
