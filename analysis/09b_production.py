from common import *
import statsmodels.api as sm
rt=['lined_up_position','route_ran','team_coverage_man_zone','team_coverage_type','receiver_alignment','down','yards_to_go','cushion','season','combine_position']
d=load(rt[:-2]+['target','rec_yards','separation_at_pass_forward','yards_after_catch','expected_yards_after_catch'],['WR','TE'],pl.col('route_ran').is_not_null()&(pl.col('route_ran')!='SCREEN'))
gp=pd.concat([pd.read_parquet(f'cache/game_plays_{y}.parquet',columns=['nfl_id','game_id','play_id','n','lat95']) for y in(2023,2024,2025)]); d=d.merge(gp,on=['nfl_id','game_id','play_id'],how='left')
d['yprr']=d.rec_yards.fillna(0).clip(-5,60); d['target']=d.target*1.; d['r_yprr']=resid(d,'yprr',rt); d['r_target']=resid(d,'target',rt)
def sub(m,y,cx,name): s=d[m].copy(); s[name]=resid(s,y,cx); return s[['nfl_id','week',name]]
brk=d.route_ran.isin(['SLANT','IN','OUT','CORNER','CROSS','HITCH','POST'])
d['yacoe']=d.yards_after_catch-d.expected_yards_after_catch
S={'r_yprr':d,'r_target':d,'sep_breaking':sub(brk&d.separation_at_pass_forward.notna(),'separation_at_pass_forward',rt,'sep_breaking'),'r_yac':sub(d.yacoe.notna(),'yacoe',['route_ran','lined_up_position','combine_position'],'r_yac')}
def play(s,v,mn):
    a=s.groupby('nfl_id')[v].agg(['mean','size','var']); a=a[a['size']>=mn]; s2=np.average(a['var'],weights=a['size']); t2=max(a['mean'].var()-(s2/a['size']).mean(),1e-6); return pd.DataFrame({'y':a['mean'],'w':1/(t2+s2/a['size'])})
C=pd.read_parquet('cache/cornering.parquet')[['nfl_id','corner_best','corner_orig']]; P=T.drop(columns=[c for c in T if c.startswith('o_') and c!='o_y1snaps']).merge(C,on='nfl_id'); rng=np.random.default_rng(0)
def reg(x,y,ctl=(),drop=None,only=None,B=0):
    J=P.merge(y,left_on='nfl_id',right_index=True) 
    if drop: J=J[J.draft_year!=drop]
    if only: J=J[J.combine_position==only]
    J=J.dropna(subset=[x,'y',*ctl]); g=J.combine_position+J.draft_year.astype(str); zz=lambda s:(s-s.mean())/s.std()
    X=np.column_stack([zz(J[x]),np.ones(len(J)),zz(J.combine_weight),zz(J.combine_height)]+[zz(J[c]) for c in ctl]+[(g==u)*1. for u in sorted(g.unique())[1:]]); w=np.sqrt(J.w.to_numpy()); m=sm.OLS(J.y.to_numpy()*w,X*w[:,None]).fit(cov_type='HC3'); 
    ts=m.params[0]/m.bse[0]; df=len(J)-X.shape[1]; pv=2*stats.t.sf(abs(ts),df); ci=stats.t.ppf(.975,df)*m.bse[0]
    # partial r on weighted residuals
    Xw=X*w[:,None]; r_=lambda v:v-Xw[:,1:]@np.linalg.lstsq(Xw[:,1:],v,rcond=None)[0]; r=np.corrcoef(r_(Xw[:,0]),r_(J.y.to_numpy()*w))[0,1]; se=1/np.sqrt(df-1)
    return dict(n=len(J),beta=m.params[0],lo=m.params[0]-ci,hi=m.params[0]+ci,r=r,r_lo=np.tanh(np.arctanh(r)-1.96*se),r_hi=np.tanh(np.arctanh(r)+1.96*se),p=pv)
o=[]; Y={k:play(s,k,20 if k!='r_yac' else 10) for k,s in S.items()}; sn=T.set_index('nfl_id').o_y1snaps; Y['y1_snaps']=pd.DataFrame({'y':sn[T.set_index('nfl_id').combine_position.isin(['WR','TE'])],'w':1.})
for x in('corner_best','corner_orig'):
    for k in Y: o.append(dict(test='primary' if x=='corner_best' and k in('r_yprr','r_target') else 'secondary',x=x,y=k,**reg(x,Y[k])))
for k in('r_yprr','r_target'):
    for nm,c in(('+draft',['log_pick']),('+40 speed',['f40_vmax'])): o.append(dict(test=nm,x='corner_best',y=k,**reg('corner_best',Y[k],c)))
    for yr in(2023,2024,2025): o.append(dict(test=f'without {yr}',x='corner_best',y=k,**reg('corner_best',Y[k],drop=yr)))
    for p in('WR','TE'): o.append(dict(test=p+' only',x='corner_best',y=k,**reg('corner_best',Y[k],only=p)))
    for x in('forty','ngs_athleticism_score','ngs_college_production_score','log_pick'): o.append(dict(test='rival',x=x,y=k,**reg(x,Y[k])))
# in-game cornering, confound check: non-targeted routes, opposite weeks
lt=d.dropna(subset=['lat95']).copy(); lt['g']=resid(lt,'lat95',rt+['n']); nt=lt[lt.target==0]
for k in('r_yprr','r_target'):
    a=lt.groupby('nfl_id').g.mean(); P['gc']=P.nfl_id.map(a); o.append(dict(test='in-game, all routes',x='gc',y=k,**reg('gc',Y[k])))
    a=nt.groupby('nfl_id').g.mean(); P['gc']=P.nfl_id.map(a); o.append(dict(test='in-game, non-target',x='gc',y=k,**reg('gc',Y[k])))
    for h in(0,1): a=nt[nt.week%2==h].groupby('nfl_id').g.mean(); P['gc']=P.nfl_id.map(a); o.append(dict(test=f'in-game, non-target, opposite weeks {h}',x='gc',y=k,**reg('gc',play(d[d.week%2!=h],k,20))))
o=pd.DataFrame(o); print(o.round(4).to_string(index=False)); o.to_csv('tables/production_tests.csv',index=False)
rel={k:split(s,k,10) for k,s in S.items()}; print('repeatability',{k:(round(v[0],2),v[1]) for k,v in rel.items()})
n=int(o.n[0]); 
from scipy.stats import norm
det=np.tanh((norm.ppf(1-.0125)+norm.ppf(.8))/np.sqrt(n-11)); print('n',n,'smallest r detectable with 80% power at .025:',round(det,3)); 
for r in(.1,.15,.2): print('players needed for r =',r,int(((norm.ppf(1-.0125)+norm.ppf(.8))/np.arctanh(r))**2+11))
