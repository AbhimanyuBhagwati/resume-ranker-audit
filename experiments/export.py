"""Deduplicate, number the ads and resumes, and write one JSON file for the Rust side."""
import pandas as pd, json
G={'No Fit':0,'Potential Fit':1,'Good Fit':2}; tr=pd.read_csv('data/resume/train.csv'); te=pd.read_csv('data/resume/test.csv'); a=pd.concat([tr.assign(s='train'),te.assign(s='test')])
R={t:i for i,t in enumerate(a.resume_text.unique())}; J={t:i for i,t in enumerate(a.job_description_text.unique())}
a['r']=a.resume_text.map(R); a['j']=a.job_description_text.map(J); a['g']=a.label.map(G); n=len(a); a=a.drop_duplicates(['r','j','s'])
json.dump(dict(resumes=list(R),ads=list(J),pairs=[dict(ad=int(x.j),resume=int(x.r),grade=int(x.g),split=x.s) for x in a.itertuples()]),open('data/resume/pairs.json','w')); print(len(R),len(J),len(a),'dropped',n-len(a))
