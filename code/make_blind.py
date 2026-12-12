"""Build blind annotation package for annotator #2 (test period 2023Q1-2025Q4, n=830).
Rows 1-300 = all 68 gold positives + 232 random negatives (shuffled) -> minimum batch; rows 301-830 = remaining negatives (shuffled).
Annotator never sees gold/LLM labels, type, D4, or source of labels."""
import pandas as pd, numpy as np, re
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
rs=np.random.RandomState(2026)
tx=pd.read_parquet('../data/D1_preprocessed.parquet').reset_index(drop=True); tx['id']=['N%04d'%i for i in range(len(tx))]
L=pd.read_csv('D1_labels_v2_reviewed.csv',dtype=str)
d=tx[['id','headline_clean','body_clean','date','source','quarter_str']].merge(L[['id','disruption','ประเภท_ตรวจแล้ว']],on='id')
SOCIAL=r'^(?:\s*(?:Facebook|X|Twitter|Line|LINE|Share|แชร์))+\s+'
d['body']=d.body_clean.fillna('').str.replace(SOCIAL,'',regex=True).str.replace(r'\s+',' ',regex=True).str.strip().str[:12000]
d['head']=d.headline_clean.fillna('').str.strip(); d['date']=pd.to_datetime(d.date).dt.strftime('%Y-%m-%d')
te=d[d.quarter_str>'2022Q4'].copy(); te['y']=te.disruption.astype(int)
pos=te[te.y==1]; neg=te[te.y==0].sample(frac=1,random_state=rs)
first=pd.concat([pos,neg.iloc[:300-len(pos)]]).sample(frac=1,random_state=rs); rest=neg.iloc[300-len(pos):]
B=pd.concat([first,rest]).reset_index(drop=True); B['blind_id']=['B%03d'%(i+1) for i in range(len(B))]; B['batch']=np.where(B.index<300,'ชุดหลัก (1-300)','ชุดเพิ่ม (301-830)')
assert len(B)==830 and B.id.is_unique
B[['blind_id','id','batch','y','ประเภท_ตรวจแล้ว']].to_csv('blind_annotation/blind_key_DO_NOT_SHARE.csv',index=False,encoding='utf-8-sig')
# practice: 20 items from TRAIN period (<=2022Q4), mixed types + negatives
tr=d[d.quarter_str<='2022Q4'].copy(); tr['y']=tr.disruption.astype(int)
pr=[]
for t,k in [('โรคระบาด',3),('การเงิน',3),('พลังงาน',2),('น้ำท่วม/ภัยธรรมชาติทางน้ำ',2),('อื่นๆ',2)]: pr.append(tr[tr['ประเภท_ตรวจแล้ว']==t].sample(k,random_state=rs))
pr.append(tr[tr.y==0].sample(8,random_state=rs)); PR=pd.concat(pr).sample(frac=1,random_state=rs).reset_index(drop=True); PR['pid']=['P%02d'%(i+1) for i in range(len(PR))]
TYPES=['ไม่มี','โรคระบาด','น้ำท่วม/ภัยธรรมชาติทางน้ำ','พลังงาน','การเงิน','อื่นๆ']
GUIDE=[('disruption = 1','เนื้อหาหลักของข่าวรายงานเหตุการณ์หรือภาวะที่กระทบการดำเนินธุรกิจทางลบ ซึ่งเกิดขึ้นแล้วหรือกำลังเกิด รวมถึง (ก) มาตรการเยียวยาที่ตอบสนองต่อเหตุการณ์นั้นโดยตรง (ข) ข่าวการหยุด/กลับมาดำเนินการหลังเหตุการณ์'),
('disruption = 0','ข่าวปกติ; ข่าวที่เอ่ยถึงเหตุการณ์เป็นเพียงบริบท; การพยากรณ์/คำเตือนล่วงหน้า; การคาดการณ์ความเสี่ยงระยะยาว; ข่าวผลบวก; รายงานตลาดรายวัน'),
('หลักตัดสิน','ดู "เนื้อหาหลัก" ของข่าว (พาดหัว + ย่อหน้าแรกๆ) ไม่ใช่คำที่ปรากฏ; ถ้าเหตุการณ์ลบเป็นแค่ประโยคประกอบ ให้ 0'),
('กฎเพิ่มเติม 1','รายงานยอดผู้ติดเชื้อรายวัน/รายจังหวัด = 1'),
('กฎเพิ่มเติม 2','บทความความเห็นที่เนื้อหาหลักคือผลกระทบของเหตุการณ์ต่อเศรษฐกิจ/ธุรกิจ = 1'),
('กฎเพิ่มเติม 3','คำเตือนพายุ/ฝน/การเตรียมรับมือที่ยังไม่เกิด = 0 ยกเว้นน้ำกำลังเข้าพื้นที่หรือเกิดความเสียหายแล้ว'),
('กฎเพิ่มเติม 4','มาตรการกระตุ้นเศรษฐกิจทั่วไปที่ไม่ได้ตอบสนองต่อเหตุการณ์เฉพาะ = 0; ถ้าตอบสนองต่อเหตุการณ์ที่เกิดขึ้นแล้วโดยตรง = 1'),
('กฎเพิ่มเติม 5','สินค้าเถื่อน/สินค้านำเข้าทะลักจนกระทบผู้ผลิตในประเทศ = 1 (อื่นๆ)'),
('กฎเพิ่มเติม 6','บริษัทผิดนัดชำระหนี้/หุ้นกู้ = 1 (การเงิน); คดีทุจริตอย่างเดียวโดยไม่มีผลกระทบต่อธุรกิจ = 0'),
('ประเภท (เมื่อ = 1)','โรคระบาด / น้ำท่วม/ภัยธรรมชาติทางน้ำ (รวมพายุ ภัยแล้ง) / พลังงาน (ราคาน้ำมัน ค่าไฟ ก๊าซ ไฟดับ) / การเงิน (หนี้ สินเชื่อ ดอกเบี้ย ค่าเงิน ผิดนัดชำระ) / อื่นๆ (มาตรการการค้า ภาษีนำเข้า แผ่นดินไหว ฝุ่น ไฟไหม้ โรคสัตว์ สินค้านำเข้าทะลัก ฯลฯ)'),
('ประเภท (เมื่อ = 0)','เลือก "ไม่มี"'),
('ความมั่นใจ','3 = ชัดเจน, 2 = ค่อนข้างแน่ใจ, 1 = ก้ำกึ่ง (ถ้าเลือก 1 ช่วยเขียนเหตุผลสั้นๆ ในหมายเหตุ)')]
INSTR=['คำแนะนำสำหรับผู้ติดป้าย (annotator)','',
'1) อ่านแท็บ "เกณฑ์" ให้ครบก่อนเริ่ม',
'2) ทำแท็บ "ฝึก" 20 ข่าวก่อน แล้วส่งให้ผู้วิจัยตรวจกับเฉลย และคุยข้อที่ต่างกัน (ห้ามแก้แท็บ ติดป้าย ระหว่างนี้)',
'3) ทำแท็บ "ติดป้าย" ตามลำดับ B001 → B830; อย่างน้อยต้องทำ B001–B300 ให้ครบ (ถ้าทำได้ครบ 830 จะดีที่สุด)',
'4) แต่ละข่าวกรอก 3 ช่อง: disruption (0/1), ประเภท, ความมั่นใจ (1–3); หมายเหตุ (ถ้ามี)',
'5) ตัดสินจากเนื้อข่าวเท่านั้น ห้ามค้นข้อมูลเพิ่ม ห้ามใช้ AI/ChatGPT ช่วยตัดสิน และห้ามปรึกษาผู้ติดป้ายคนอื่น',
'6) ไม่ต้องอ่านเนื้อข่าวทั้งหมดถ้าพาดหัวและย่อหน้าแรกชัดเจนแล้ว (ใช้เวลาเฉลี่ยราว 30–60 วินาที/ข่าว)',
'7) ทำทีละช่วง พักสม่ำเสมอ (เช่น ครั้งละ 50–100 ข่าว) เพื่อลดความล้า',
'8) ห้ามแก้ไข คอลัมน์ blind_id, วันที่, พาดหัว, เนื้อข่าว']
wb=Workbook(); ws=wb.active; ws.title='คำแนะนำ'
for i,t in enumerate(INSTR,1): ws.cell(i,1,t).font=Font(bold=(i==1),size=13 if i==1 else 11)
ws.column_dimensions['A'].width=120
g=wb.create_sheet('เกณฑ์'); g.append(['หัวข้อ','รายละเอียด'])
for r in GUIDE: g.append(list(r))
g.column_dimensions['A'].width=22; g.column_dimensions['B'].width=120
for row in g.iter_rows(min_row=2):
    for c in row: c.alignment=Alignment(wrap_text=True,vertical='top')
hdr=PatternFill('solid',fgColor='DDEBF7'); inp=PatternFill('solid',fgColor='FFF2CC')
def sheet(name,df,idcol):
    s=wb.create_sheet(name); cols=[idcol,'วันที่','พาดหัว','เนื้อข่าว','disruption (0/1)','ประเภท','ความมั่นใจ (1-3)','หมายเหตุ']; s.append(cols)
    for _,r in df.iterrows(): s.append([r[idcol],r.date,r['head'],r.body,None,None,None,None])
    for c,w in zip('ABCDEFGH',[9,11,45,90,12,26,12,30]): s.column_dimensions[c].width=w
    for c in s[1]: c.font=Font(bold=True); c.fill=hdr
    n=len(df)+1
    for row in s.iter_rows(min_row=2,max_row=n):
        for c in row[:4]: c.alignment=Alignment(wrap_text=True,vertical='top')
        for c in row[4:]: c.fill=inp; c.alignment=Alignment(vertical='top')
        s.row_dimensions[row[0].row].height=90
    for col,f in [('E','"0,1"'),('F','"'+','.join(TYPES)+'"'),('G','"1,2,3"')]:
        dv=DataValidation(type='list',formula1=f,allow_blank=True); s.add_data_validation(dv); dv.add(f'{col}2:{col}{n}')
    s.freeze_panes='C2'
sheet('ฝึก',PR,'pid'); sheet('ติดป้าย',B,'blind_id')
wb.save('blind_annotation/annotator2_blind_test830.xlsx')
PR[['pid','id','head','y','ประเภท_ตรวจแล้ว']].rename(columns={'head':'พาดหัว','y':'disruption เฉลย','ประเภท_ตรวจแล้ว':'ประเภท เฉลย'}).to_excel('blind_annotation/practice20_answers_give_after_practice.xlsx',index=False)
print('test830 pos in first300:',int(B.iloc[:300].y.sum()),'| practice y:',PR.y.value_counts().to_dict(),'| max body len',B.body.str.len().max())
