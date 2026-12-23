"""Bend Score only: unseen-player test, who is missing, snap bands, effect size, scouting bands."""
from common import *
from sklearn.pipeline import make_pipeline as mp; from sklearn.preprocessing import StandardScaler as SS; from sklearn.impute import SimpleImputer as SI; from sklearn.linear_model import RidgeCV, LogisticRegression
f=lambda q:f"n={q['n']} r={q['r']:.3f} ({q['lo']:.2f} to {q['hi']:.2f}) p={q['p']:.4f}"
S=T[T.combine_position.isin(['WR','DB','TE'])].merge(pd.read_parquet('cache/cornering.parquet')[['nfl_id','corner_best']],on='nfl_id').dropna(subset=['corner_best'])
OFF=['forty','ten_yd_split','vertical','broad_jump','three_cone','short_shuttle']; rows=[]
def held(d,y,lab,grp,B=4000,sub=None):
    d=d.dropna(subset=[y]).reset_index(drop=True); t=d.groupby('combine_position')[y].rank(pct=True).to_numpy(); yr=d.draft_year.to_numpy(); D=pd.get_dummies(d.combine_position).astype(float)
    X0=pd.concat([d[['log_pick','combine_weight','combine_height']+OFF],D],axis=1); P=[]
    for X in (X0,X0.assign(b=d.corner_best),D.assign(b=d.corner_best)):
        p=np.zeros(len(d))
        for u in np.unique(yr): a=yr!=u; p[~a]=mp(SI(strategy='median'),SS(),RidgeCV(np.logspace(0,4,13))).fit(X[a],t[a]).predict(X[~a])
        P.append(p)
    sse=lambda p,i:((t[i]-p[i])**2).sum(); tot=lambda i:((t[i]-t[i].mean())**2).sum(); al=np.arange(len(d)); g=lambda i:(sse(P[0],i)-sse(P[1],i))/tot(i); rng=np.random.default_rng(0); b=[g(rng.integers(0,len(d),len(d))) for _ in range(B)]
    r=dict(outcome=lab,group=grp,n=len(d),r2_base=1-sse(P[0],al)/tot(al),r2_bend=1-sse(P[1],al)/tot(al),r2_bend_only=1-sse(P[2],al)/tot(al),gain=g(al),lo=np.quantile(b,.025),hi=np.quantile(b,.975),**{f'gain_{u}':g(al[yr==u]) for u in(2023,2024,2025)}); rows.append(r)
    if sub is not None:  # same model, scored on one group only (no separate, weaker model)
        i_=np.flatnonzero(d.combine_position.isin(sub[1])); b=[g(rng.choice(i_,len(i_))) for _ in range(B)]; rows.append(dict(outcome=lab,group=sub[0],n=len(i_),r2_base=1-sse(P[0],i_)/tot(i_),r2_bend=1-sse(P[1],i_)/tot(i_),r2_bend_only=1-sse(P[2],i_)/tot(i_),gain=g(i_),lo=np.quantile(b,.025),hi=np.quantile(b,.975)))
wt=S[S.combine_position!='DB']
held(S,'g_lat95','In-game cornering','WR/DB/TE',sub=('WR/TE',['WR','TE'])); held(S,'o_y1snaps','Year-1 snaps','WR/DB/TE'); held(wt,'o_yprr','Yards per route','WR/TE'); held(wt,'o_sep','Separation','WR/TE')
R=pd.DataFrame(rows).round(3); print(R.to_string(index=False)); R.to_csv('tables/unseen_players.csv',index=False)
m=S.dropna(subset=['g_lat95']).copy(); m['k']=m.k_g_lat95 if 'k_g_lat95' in m else np.nan
Q=[]; add=lambda l,q:(Q.append(dict(check=l,**{a:q[a] for a in('n','r','lo','hi','p')})),print(l,f(q)))
add('All players',part(m,'corner_best','g_lat95'))
for p in('WR','DB','TE'): add(p,part(m[m.combine_position==p],'corner_best','g_lat95'))
add('WR and TE',part(m[m.combine_position!='DB'],'corner_best','g_lat95'))
for u in(2023,2024,2025): add(f'Class of {u}',part(m[m.draft_year==u],'corner_best','g_lat95'))
if m.k.notna().any():
    print('measured snaps',m.k.describe().round(0).to_dict()); md=m.k.median(); add(f'Under {md:.0f} measured snaps',part(m[m.k<md],'corner_best','g_lat95')); add(f'{md:.0f}+ measured snaps',part(m[m.k>=md],'corner_best','g_lat95')); add('300+ measured snaps',part(m[m.k>=300],'corner_best','g_lat95'))
add('300+ snaps, WR and TE',part(m[(m.k>=300)&(m.combine_position!='DB')],'corner_best','g_lat95')); add('300+ snaps, DB',part(m[(m.k>=300)&(m.combine_position=='DB')],'corner_best','g_lat95')); add('Class of 2025, WR and TE',part(m[(m.draft_year==2025)&(m.combine_position!='DB')],'corner_best','g_lat95'))
sh=m.short_shuttle.notna(); add('Skipped the shuttle',part(m[~sh],'corner_best','g_lat95')); add('Ran the shuttle',part(m[sh],'corner_best','g_lat95')); add('Shuttle itself (sign flipped)',(lambda q:dict(q,r=-q['r'],lo=-q['hi'],hi=-q['lo']))(part(m[sh],'short_shuttle','g_lat95')))
print('no shuttle: all with score',round(S.short_shuttle.isna().mean(),3),len(S),'measured',round((~sh).mean(),3)); print('prospects in group',T.combine_position.isin(['WR','DB','TE']).sum())
# missing players: who, and does reweighting by the chance of being measured change the answer?
S['meas']=S.g_lat95.notna(); print(S.groupby('meas').agg(n=('nfl_id','size'),undrafted=('draft_overall_pick',lambda s:s.isna().mean()),bend=('corner_best','mean')).round(3))
X=pd.concat([S[['log_pick','combine_weight','combine_height','corner_best']],pd.get_dummies(S.combine_position+S.draft_year.astype(str)).astype(float)],axis=1); pr=mp(SI(),SS(),LogisticRegression(C=1)).fit(X,S.meas).predict_proba(X)[:,1]; w=(1/np.clip(pr,.1,1))[S.meas]
def wpart(d,w):
    Z=np.column_stack([stats.rankdata(d.combine_weight),stats.rankdata(d.combine_height),pd.get_dummies(d.combine_position+d.draft_year.astype(str)).astype(float)]); s=np.sqrt(w)[:,None]; e=[]
    for c in('corner_best','g_lat95'): v=d.groupby('combine_position')[c].rank(pct=True).to_numpy(); e.append(v*s[:,0]-(Z*s)@np.linalg.lstsq(Z*s,v*s[:,0],rcond=None)[0])
    return np.corrcoef(*e)[0,1]
dm=S[S.meas].reset_index(drop=True); rng=np.random.default_rng(0); b=[wpart(dm.iloc[i],w[i]) for i in (rng.integers(0,len(dm),len(dm)) for _ in range(800))]; add('Reweighted for missing players',dict(n=len(dm),r=wpart(dm,w),lo=np.quantile(b,.025),hi=np.quantile(b,.975),p=np.nan))
pd.DataFrame(Q).round(3).to_csv('tables/bend_checks.csv',index=False)
# effect size in yd/s2
def slope(d): X=np.column_stack([d.corner_best/m.corner_best.std(),d.combine_weight,d.combine_height,pd.get_dummies(d.combine_position+d.draft_year.astype(str)).astype(float)]); return np.linalg.lstsq(X,d.g_lat95.to_numpy(),rcond=None)[0][0]
b=[slope(m.sample(len(m),replace=True,random_state=i)) for i in range(800)]; E=dict(per_sd=slope(m),lo=np.quantile(b,.025),hi=np.quantile(b,.975)); g=pd.concat([pd.read_parquet(f'cache/game_plays_{y}.parquet',columns=['nfl_id','lat95','vmean']) for y in(2023,2024,2025)]); g=g[g.nfl_id.isin(m.nfl_id)]; E['mean_level']=g.lat95.mean(); E['spread_sd']=m.g_lat95.std(); print('effect',{k:round(float(v),3) for k,v in E.items()}); pd.DataFrame([E]).to_csv('tables/bend_effect.csv',index=False)
# bands are cut on ALL prospects, as a scout would before the draft; outcomes then exist only for those with enough NFL snaps
B_=[]; S['pct']=S.groupby('combine_position').g_lat95.rank(pct=True)
for lab,g_ in(('all prospects',['combine_position']),('within class',['combine_position','draft_year'])):
    d=S[S.combine_position!='DB'].copy(); d['band']=d.groupby(g_).corner_best.transform(thirds)
    for t,q0 in d.groupby('band'):
        q=q0[q0.pct.notna()]; k,n=int((q.pct>.75).sum()),len(q); ci=stats.binomtest(k,n).proportion_ci(method='wilson'); B_.append((lab,int(t),len(q0),n,k,k/n*100,ci.low*100,ci.high*100))
B_=pd.DataFrame(B_,columns=['cut','band','prospects','measured','k','pct','lo','hi']).round(1); print(B_.to_string(index=False)); B_.to_csv('tables/bend_bands.csv',index=False)
# does it measure the same thing as the official agility tests? and how often is a high band wrong?
S['fast_shuttle']=-S.short_shuttle; print('share with neither shuttle nor 3-cone',round((S.short_shuttle.isna()&S.three_cone.isna()).mean(),3)); S['fast_cone']=-S.three_cone; A=[(a,b_,part(S,a,b_)) for a,b_ in(('corner_best','fast_shuttle'),('corner_best','fast_cone'),('fast_shuttle','fast_cone'))]; A.append(('corner_best','in-game cornering, shuttle time held fixed',part(S,'corner_best','g_lat95',('combine_weight','combine_height','short_shuttle')))); A=pd.DataFrame([dict(a=a,b=b_,n=q['n'],r=q['r'],lo=q['lo'],hi=q['hi']) for a,b_,q in A]).round(3); print(A.to_string(index=False)); A.to_csv('tables/bend_vs_agility.csv',index=False)
W=[]
for p,rel in pd.read_csv('tables/cornering_scores.csv').groupby('pos').reliability.median().loc[['WR','TE']].items(): t=rng.normal(size=400000); o=np.sqrt(rel)*t+np.sqrt(1-rel)*rng.normal(size=400000); h=o>np.quantile(o,2/3); W.append((p,(t[h]<=np.quantile(t,2/3)).mean(),(t[h]<np.quantile(t,1/3)).mean()))
W=pd.DataFrame(W,columns=['pos','high_band_not_top_third','high_band_truly_bottom_third']).round(3); print(W); W.to_csv('tables/bend_band_error.csv',index=False)
