from common import *
from kinematics import add_kin
import statsmodels.api as sm
rng=np.random.default_rng(0); K=['draft_year','nfl_id','event_id']; dl=T[T.combine_position=='DL']
t=pl.read_parquet('cache/combine_tracking.parquet').filter((pl.col('entity_type')=='PLAYER')&pl.col('drill_type').str.starts_with('SKILL')&pl.col('nfl_id').is_in(dl.nfl_id.to_list())).with_columns(ts=pl.col('time').str.to_datetime())
t=add_kin(t.sort(K+['ts']),K); a=-pl.col('at'); C=pl.col('cut')
e=t.group_by(K+['drill_name']).agg(cut_brake=(-pl.col('dec')).filter(C).mean(),cut_brake_max=(-pl.col('dec')).filter(C).max(),p95=a.quantile(.95),p99=a.quantile(.99),speed_lost=(pl.col('entry')-pl.col('vmin')).filter(C).mean(),ncut=C.sum()).to_pandas().merge(T[BASE],on=['nfl_id','draft_year'])
D=['cut_brake','cut_brake_max','p95','p99','speed_lost']; many=e.groupby('drill_name').ncut.mean()>=1
for c in D: e['z_'+c]=e.groupby(['drill_name','draft_year'])[c].transform(lambda s:((s-s.mean())/s.std()).clip(-3.5,3.5) if s.notna().sum()>=8 else s*np.nan)
e['z_p95_cut_drills']=e.z_p95.where(e.drill_name.map(many)); D.append('p95_cut_drills'); o=[]
# repeatability after removing weight, so size differences cannot inflate it
for c in D:
    W=e.pivot_table(index='nfl_id',columns='drill_name',values='z_'+c); W=W.loc[:,W.notna().sum()>=15]; w=T.set_index('nfl_id').combine_weight.loc[W.index]; rr=[]; r0=[]
    for _ in range(200):
        i=rng.permutation(W.shape[1]); h=len(i)//2; A=pd.DataFrame({'a':W.iloc[:,i[:h]].mean(axis=1),'b':W.iloc[:,i[h:]].mean(axis=1),'w':w}).dropna(); r0.append(A.a.corr(A.b)); f=lambda v:v-np.polyval(np.polyfit(A.w,v,1),A.w); rr.append(np.corrcoef(f(A.a),f(A.b))[0,1])
    o.append((c,sb(np.mean(r0)),sb(np.mean(rr))))
o=pd.DataFrame(o,columns=['definition','rel','rel_weight_adj']).sort_values('rel_weight_adj',ascending=False).round(3); print(o.to_string(index=False)); o.to_csv('tables/braking_definitions.csv',index=False); best=o.definition.iloc[0]
q=e.groupby(['nfl_id','drill_name'])[['z_'+c for c in D]].mean().groupby('nfl_id').mean().reset_index(); q['brake_best']=q['z_'+best]; q['brake_orig']=q.z_cut_brake; print('chosen',best,'corr with original',round(q.brake_best.corr(q.brake_orig),2))
# NFL pressure
cx=['lined_up_position','down','yards_to_go','offense_formation','season','blitzing']
d=load(['lined_up_position','down','yards_to_go','offense_formation','blitzing','player_get_off','time_to_pressure','quick_pressure','sack','pass_result'],['DL'],pl.col('player_get_off').is_not_null()&pl.col('pass_result').is_not_null())
d['press']=d.time_to_pressure.notna()*1.; d['quick']=(d.time_to_pressure<2.5)*1.; d['sack']=d.sack.fillna(0); print('rushes',len(d),'players',d.nfl_id.nunique(),'pressure rate',round(d.press.mean(),3)); Y={}
for k in('press','quick','sack','player_get_off'): d['r_'+k]=resid(d,k,cx); a_=d.groupby('nfl_id')['r_'+k].agg(['mean','size','var']); a_=a_[a_['size']>=50]; s2=np.average(a_['var'],weights=a_['size']); t2=max(a_['mean'].var()-(s2/a_['size']).mean(),1e-7); Y[k]=pd.DataFrame({'y':a_['mean'],'w':1/(t2+s2/a_['size'])}); print(k,'repeatability',[round(float(x),2) for x in split(d,'r_'+k,25)])
P=dl.merge(q[['nfl_id','brake_best','brake_orig']],on='nfl_id'); P['grp']=np.where(P.combine_weight>=285,'interior','edge')
def reg(x,k,ctl=(),drop=None,grp=None,out=None):
    J=P.merge(Y[k],left_on='nfl_id',right_index=True)
    if drop: J=J[J.draft_year!=drop]
    if grp: J=J[J.grp==grp]
    if out is not None: J=J[J.nfl_id!=out]
    J=J.dropna(subset=[x,'y',*ctl]); zz=lambda s:(s-s.mean())/s.std(); X=np.column_stack([zz(J[x]),np.ones(len(J)),zz(J.combine_weight),zz(J.combine_height)]+[zz(J[c]) for c in ctl]+[(J.draft_year==u)*1. for u in sorted(J.draft_year.unique())[1:]]); w=np.sqrt(J.w.to_numpy())[:,None]; Xw=X*w; yw=J.y.to_numpy()*w[:,0]; m=sm.OLS(yw,Xw).fit(cov_type='HC3'); df=len(J)-X.shape[1]; c=stats.t.ppf(.975,df)*m.bse[0]; r_=lambda v:v-Xw[:,1:]@np.linalg.lstsq(Xw[:,1:],v,rcond=None)[0]
    return dict(n=len(J),beta=m.params[0],lo=m.params[0]-c,hi=m.params[0]+c,r=np.corrcoef(r_(Xw[:,0]),r_(yw))[0,1],p=2*stats.t.sf(abs(m.params[0]/m.bse[0]),df)),list(J.nfl_id)
R=[]; add=lambda test,x,k,**a:R.append(dict(test=test,x=x,y=k,**reg(x,k,**a)[0]))
add('primary a','brake_best','press'); add('primary b','f40_Pkg','press',grp='interior'); add('original definition','brake_orig','press'); add('original + draft','brake_orig','press',ctl=['log_pick'])
for x,g in(('brake_best',None),('f40_Pkg','interior')):
    add('+ draft pick',x,'press',ctl=['log_pick'],grp=g)
    for y in(2023,2024,2025): add(f'without {y}',x,'press',drop=y,grp=g)
    for k in('quick','sack','player_get_off'): add('secondary',x,k,grp=g)
for x in('brake_best','f40_Pkg'):
    for g in('edge','interior'): add(g+' only',x,'press',grp=g)
add('all rushers','f40_Pkg','press')
for x in('forty','ten_yd_split','vertical','broad_jump','arm_length','ngs_athleticism_score','ngs_college_production_score','log_pick'): add('rival',x,'press')
R=pd.DataFrame(R); print(R.round(4).to_string(index=False)); R.to_csv('tables/pass_rush_tests.csv',index=False)
nm=T.set_index('nfl_id').display_name; I=[]
for l,x,g in(('braking','brake_best',None),('braking_orig','brake_orig',None),('power','f40_Pkg','interior')):
    for i in reg(x,'press',grp=g)[1]: I.append(dict(link=l,player=nm[i],r=reg(x,'press',grp=g,out=i)[0]['r']))
I=pd.DataFrame(I); I.to_csv('tables/pass_rush_influence.csv',index=False); print(I.groupby('link').r.agg(['min','max'])); print(I.sort_values('r').groupby('link').head(2))
print('mechanism: drill braking vs in-game braking')
for x in('brake_best','brake_orig'):
    for y in('g_dec95','g_cut_brake'): print({k:(v if isinstance(v,str) else round(float(v),3)) for k,v in part(P,x,y).items()})
for x,y in(('g_dec95','press'),('g_cut_brake','press')): print('in-game',x,{k:round(v,3) for k,v in reg(x,y)[0].items()})
J=P.merge(Y['press'],left_on='nfl_id',right_index=True); J[['display_name','grp','draft_year','combine_weight','brake_best','brake_orig','f40_Pkg','y']].rename(columns={'y':'press_oe'}).to_csv('tables/pass_rush_players.csv',index=False)
z=stats.norm.ppf(1-.0125)+stats.norm.ppf(.8); print('detectable r: all',round(np.tanh(z/np.sqrt(R.n[0]-8)),2),'interior',round(np.tanh(z/np.sqrt(R.n[1]-8)),2))
