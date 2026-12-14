"""Can the labels be predicted without reading the job ad at all? If so, reported scores on this dataset are inflated."""
import pandas as pd, numpy as np, json
from sklearn.feature_extraction.text import TfidfVectorizer
G={'No Fit':0,'Potential Fit':1,'Good Fit':2}; tr=pd.read_csv('data/resume/train.csv').drop_duplicates(['resume_text','job_description_text']); te=pd.read_csv('data/resume/test.csv')
for d in (tr,te): d['g']=d.label.map(G)
def ndcg(s,g,k=10):
    o=np.argsort(-np.asarray(s),kind='stable')[:k]; g=np.asarray(g); D=1/np.log2(np.arange(2,k+2)); a=((2.0**g[o]-1)*D[:len(o)]).sum(); b=((2.0**np.sort(g)[::-1][:k]-1)*D[:min(k,len(g))]).sum(); return a/b
L=[x for _,x in te.groupby('job_description_text') if len(x)>=10 and (x.g>0).any() and (x.g==0).any()]
print('usable test ads',len(L),'pairs',sum(map(len,L)),'of',te.job_description_text.nunique())
rng=np.random.default_rng(0); res={}
res['random']=np.mean([ndcg(rng.random(len(x)),x.g) for x in L for _ in range(50)])
pri=tr.groupby('resume_text').g.agg(['sum','count']); gm=tr.g.mean(); p=((pri['sum']+gm*3)/(pri['count']+3)).to_dict()
res['resume prior (never reads the ad)']=np.mean([ndcg([p.get(r,gm) for r in x.resume_text],x.g) for x in L])
res['resume length']=np.mean([ndcg([len(r) for r in x.resume_text],x.g) for x in L])
v=TfidfVectorizer(sublinear_tf=True,min_df=2,ngram_range=(1,2),stop_words='english').fit(pd.concat([tr.resume_text,tr.job_description_text]).unique())
res['tf-idf cosine']=np.mean([ndcg((v.transform(x.resume_text)@v.transform([x.job_description_text.iloc[0]]).T).toarray().ravel(),x.g) for x in L])
for k,s in res.items(): print(f'{k:40} NDCG@10 {s:.3f}')
# Do the same resumes get consistent labels for near-identical ads?
import itertools; J=v.transform(tr.job_description_text.unique()); S=(J@J.T).toarray(); np.fill_diagonal(S,0); ads=list(tr.job_description_text.unique()); n=a=0; same=[]
for i,j in zip(*np.where(np.triu(S)>0.8)):
    m=tr[tr.job_description_text==ads[i]].merge(tr[tr.job_description_text==ads[j]],on='resume_text'); n+=len(m); a+=(m.g_x==m.g_y).sum()
print('near-duplicate ads: shared resumes',n,'same label',a); V=v.transform(te.job_description_text.unique()); print('test ads with a >0.8 similar train ad',int(((V@J.T).toarray().max(1)>0.8).sum()),'of',V.shape[0])
w=te.resume_text.str.split().str.len(); print('resume words median',w.median(),'ad words median',te.job_description_text.str.split().str.len().median()); print('unique resumes overall',pd.concat([tr.resume_text,te.resume_text]).nunique())
x=L[3]; print('\nAD:',x.job_description_text.iloc[0][:500]); [print('\n',r.label,'|',r.resume_text[:260]) for r in x.sort_values('g').iloc[[0,-1]].itertuples()]
tj=tr.groupby('resume_text').g.agg(lambda v:v.std(ddof=0)); allv=tr.g.var(ddof=0); within=float((tr.g-tr.groupby('resume_text').g.transform('mean')).pow(2).mean())
info=dict(resumes=int(pd.concat([tr.resume_text,te.resume_text]).nunique()),ads=int(pd.concat([tr.job_description_text,te.job_description_text]).nunique()),train_pairs=len(tr),test_pairs=len(te),test_resumes=int(te.resume_text.nunique()),test_resumes_in_train=int(te.resume_text.drop_duplicates().isin(tr.resume_text).sum()),test_ads=int(te.job_description_text.nunique()),test_ads_in_train=int(te.job_description_text.drop_duplicates().isin(tr.job_description_text).sum()),usable_ads=len(L),usable_pairs=sum(map(len,L)),dup_shared=int(n),dup_agree=int(a),resume_share_of_variance=1-within/float(allv))
print(info); json.dump(dict(ndcg=res,info=info),open('results/audit.json','w'),indent=1)
