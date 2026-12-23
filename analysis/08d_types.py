from common import *
from sklearn.cluster import KMeans; from sklearn.metrics import adjusted_rand_score as ari, silhouette_score as sil
from sklearn.pipeline import make_pipeline as mp; from sklearn.preprocessing import StandardScaler as SS; from sklearn.impute import SimpleImputer as SI; from sklearn.linear_model import RidgeCV; from sklearn.model_selection import KFold
F=['sk_vmax','sk_acc95','sk_dec95','sk_lat95','sk_burst1s','sk_cut_entry','sk_cut_keep','f40_vmax','f40_F0']; SZ=['combine_weight','combine_height','arm_length']; rng=np.random.default_rng(0)
d=load(['lined_up_position','route_ran','coverage_assignment'],['WR','DB','OL','DL'],pl.col('lined_up_position').is_not_null())
R={'WR slot share':('WR',d[d.route_ran.notna()].assign(z=lambda q:(q.lined_up_position=='SLOT_WR')*1.)),'WR vertical-route share':('WR',d[d.route_ran.notna()].assign(z=lambda q:q.route_ran.isin(['GO','POST','CORNER'])*1.)),
 'DB safety share':('DB',d.assign(z=d.lined_up_position.isin(['HIGH_SAFETY','BOX_SAFETY'])*1.)),'DB slot share':('DB',d.assign(z=(d.lined_up_position=='SLOT_CB')*1.)),'DB man share':('DB',d[d.coverage_assignment.notna()&(d.coverage_assignment!='NO_ASSIGNMENT')].assign(z=lambda q:(q.coverage_assignment=='MAN')*1.)),
 'OL tackle share':('OL',d.assign(z=(d.lined_up_position=='T')*1.)),'DL edge share':('DL',d.assign(z=(d.lined_up_position=='EDGE')*1.))}
st=[]
for p in['WR','DB','OL','DL']:
    t=T[T.combine_position==p]; X=mp(SI(strategy='median'),SS()).fit_transform(t[F]); 
    for k in(2,3,4):
        a=KMeans(k,n_init=10,random_state=0).fit(X); s=[]
        for _ in range(40): i=rng.integers(0,len(X),len(X)); s.append(ari(a.labels_,KMeans(k,n_init=5,random_state=1).fit(X[i]).predict(X)))
        st.append(dict(pos=p,k=k,stability=np.mean(s),silhouette=sil(X,a.labels_)))
st=pd.DataFrame(st).round(3); print(st.to_string(index=False)); st.to_csv('tables/type_stability.csv',index=False); o=[]
for nm,(p,q) in R.items():
    q=q[q.combine_position==p]; z=q.groupby('nfl_id').z.agg(['mean','size']); z=z[z['size']>=80]['mean'].rename('y'); t=T.merge(z,left_on='nfl_id',right_index=True); Y=t.y.to_numpy(); res={}
    for s,c in(('size',SZ),('size+drills',SZ+F),('size+official',SZ+['forty','ten_yd_split','vertical','broad_jump'])):
        v=[]
        for rep in range(30):
            pr=np.zeros(len(t)); b=np.zeros(len(t))
            for a,h in KFold(5,shuffle=True,random_state=rep).split(t): pr[h]=mp(SI(strategy='median'),SS(),RidgeCV(np.logspace(0,4,13))).fit(t[c].iloc[a],Y[a]).predict(t[c].iloc[h]); b[h]=Y[a].mean()
            v.append(1-((Y-pr)**2).sum()/((Y-b)**2).sum())
        res[s]=np.mean(v)
        if s!='size': res['wins_'+s]=np.mean(np.array(v)>np.array(base))
        else: base=v
    o.append(dict(role=nm,n=len(t),**res))
    top=sorted([part(t,f,'y',B=20) for f in F],key=lambda r:r['p'])[:2]; print(nm,[(r['x'],round(r['r'],2),round(r['p'],4),r['n']) for r in top])
o=pd.DataFrame(o).round(3); print(o.to_string(index=False)); o.to_csv('tables/role_prediction.csv',index=False)
