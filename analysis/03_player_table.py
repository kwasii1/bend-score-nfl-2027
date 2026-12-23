"""Player-level table: combine traits + context-adjusted NFL outcomes + reliabilities."""
import polars as pl, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as H
from sklearn.model_selection import GroupKFold, cross_val_predict
R=pl.read_parquet('cache/combine_results.parquet'); P=pl.read_parquet('cache/players.parquet'); G=pl.read_parquet('cache/games.parquet')
pos=R.select('nfl_id',pos='combine_position'); rel=[]
def sb(r): return 2*r/(1+r)
# ---------- combine side ----------
ev=pl.read_parquet('cache/combine_events.parquet').join(pos,on='nfl_id')
T=['vmax','acc95','dec95','lat95','burst1s','cut_entry','cut_keep','cut_brake','cut_reaccel','cut_exit','dur']
z=lambda c:((pl.col(c)-pl.col(c).mean())/pl.col(c).std()).clip(-3.5,3.5)
grp=['drill_name','drill_type','draft_year','pos']
ez=ev.with_columns([pl.when(pl.len().over(grp)>=8).then(z(c).over(grp)).alias(c) for c in T])
skill=ez.filter(pl.col('drill_type').str.starts_with('SKILL'))
pd_=skill.group_by('nfl_id','drill_name').agg([pl.col(c).mean() for c in T])
trait=pd_.group_by('nfl_id').agg([pl.col(c).mean().alias('sk_'+c) for c in T]+[pl.len().alias('sk_n')])
# reliability of drill traits: split drills into halves, 100 random splits
dn=pd_['drill_name'].unique().sort().to_list(); rng=np.random.default_rng(0)
for p in ['WR','DB','OL','DL','TE']:
    q=pd_.join(pos.filter(pl.col('pos')==p),on='nfl_id').to_pandas()
    for c in T:
        W=q.pivot_table(index='nfl_id',columns='drill_name',values=c); W=W.loc[:,W.notna().sum()>=20]; rr=[]
        for _ in range(100):
            i=rng.permutation(W.shape[1]); h=len(i)//2
            if h<1: break
            rr.append(W.iloc[:,i[:h]].mean(axis=1).corr(W.iloc[:,i[h:]].mean(axis=1)))
        if rr: rel.append((p,'combine','sk_'+c,sb(np.nanmean(rr)),W.shape[0]))
f=pl.read_parquet('cache/forty_events.parquet').join(pos,on='nfl_id'); fc=[c for c in f.columns if c.startswith('f40') and c not in('f40_rmse','f40_len')]
for p in ['WR','DB','OL','DL','TE']:
    q=f.filter(pl.col('pos')==p).to_pandas().sort_values(['nfl_id','event_id'])
    for c in fc:
        s=q.groupby('nfl_id')[c].agg(['first','last','size']); s=s[s['size']>1]; rel.append((p,'combine',c,sb(s['first'].corr(s['last'])),len(s)))
f40=f.group_by('nfl_id').agg([pl.col(c).mean() for c in fc])
ag=[ev.filter(pl.col('drill_type')==d).group_by('nfl_id').agg([pl.col(c).mean().alias(a+c) for c in ('dur','vmax','acc95','dec95','lat95','cut_keep','cut_brake','cut_reaccel')]) for d,a in(('SHORT_SHUTTLE','ss_'),('THREE_CONE_DRILL','tc_'))]
# ---------- NFL side ----------
gp=pl.concat([pl.read_parquet(f'cache/game_plays_{y}.parquet') for y in(2023,2024,2025)])
pp=pl.read_parquet('cache/player_play.parquet').with_row_index('row_').join(G.select('game_id','season','season_type','week'),on='game_id').filter((pl.col('season_type')=='REG')&(pl.col('play_nullified_by_penalty')=='N')).join(pos,on='nfl_id').join(P.select('nfl_id','draft_year'),on='nfl_id').sort('row_')  # file order: joins do not promise one, and the model's early stopping depends on it
gc=['vmax','acc95','dec95','lat95','burst1s','cut_entry','cut_keep','cut_brake','cut_reaccel','cut_exit']
D=pp.join(gp.drop('season').rename({c:'g_'+c for c in gc}),on=['nfl_id','game_id','play_id'],how='left').sort('row_').with_columns(half=(pl.col('week')%2),is_pass=pl.col('pass_result').is_not_null())
ctx=['lined_up_position','route_ran','team_coverage_man_zone','team_coverage_type','offense_formation','receiver_alignment','coverage_assignment','pass_result','down','yards_to_go','cushion','pass_length','dropback_duration','n','season','is_pass','blitzing','pass_rushers_encountered']
def resid(d,y,cx):
    d=d.filter(pl.col(y).is_not_null()).with_columns(pl.col(y).cast(pl.Float64)); X=d.select(cx).to_pandas()
    for c in X: 
        if X[c].dtype==object or str(X[c].dtype) in('str','string','bool'): X[c]=X[c].astype('category').cat.codes.replace(-1,np.nan).astype(float)
    cat=[c for c in cx if c in('lined_up_position','route_ran','team_coverage_man_zone','team_coverage_type','offense_formation','receiver_alignment','coverage_assignment','pass_result')]
    m=H(max_iter=120,learning_rate=.08,min_samples_leaf=100,categorical_features=[X.columns.get_loc(c) for c in cat],random_state=0)
    yv=d[y].to_numpy(); pr=cross_val_predict(m,X,yv,groups=d['nfl_id'].to_numpy(),cv=GroupKFold(4))
    return d.select('nfl_id','game_id','half','season','draft_year').with_columns(r=pl.Series(yv-pr))
def agg(d,name,p,mn):
    """empirical-Bayes shrunk player mean + odd/even-week reliability"""
    a=d.group_by('nfl_id').agg(pl.col('r').mean().alias('m'),pl.len().alias('k'),pl.col('r').var().alias('v')).filter(pl.col('k')>=mn).to_pandas()
    h=d.group_by('nfl_id','half').agg(pl.col('r').mean(),pl.len().alias('k')).filter(pl.col('k')>=mn/2).to_pandas().pivot(index='nfl_id',columns='half',values='r').dropna()
    r=sb(h[0].corr(h[1])) if len(h)>10 else np.nan
    rel.append((p,'nfl',name,r,len(a)))
    s2=np.nanmedian(a.v); t2=max(np.var(a.m)-np.mean(s2/a.k),1e-9); mu=np.average(a.m,weights=a.k)
    a[name]=mu+(a.m-mu)*t2/(t2+s2/a.k); a['k_'+name]=a.k
    return pl.from_pandas(a[['nfl_id',name,'k_'+name]])
out=[]
def go(d,p,y,name,cx,mn=80): out.append(agg(resid(d,y,cx),name,p,mn).with_columns(pos=pl.lit(p)))
rt=['lined_up_position','route_ran','team_coverage_man_zone','team_coverage_type','receiver_alignment','down','yards_to_go','cushion','season']
for p in('WR','TE'):
    d=D.filter((pl.col('pos')==p)&pl.col('route_ran').is_not_null()&(pl.col('route_ran')!='SCREEN')).with_columns(yprr=pl.col('rec_yards').fill_null(0.),yacoe=pl.col('yards_after_catch')-pl.col('expected_yards_after_catch'))
    mn=80 if p=='WR' else 50
    go(d,p,'separation_at_pass_forward','o_sep',rt,mn); go(d,p,'target','o_target',rt,mn); go(d,p,'yprr','o_yprr',rt,mn); go(d,p,'yacoe','o_yacoe',['route_ran','lined_up_position'],15)
    for c in gc: go(d,p,'g_'+c,'g_'+c,rt+['n'],mn if 'cut' not in c else 25)
d=D.filter((pl.col('pos')=='OL')&pl.col('pressure_allowed').is_not_null()); pb=['lined_up_position','down','yards_to_go','dropback_duration','pass_rushers_encountered','offense_formation','season']
go(d,'OL','pressure_allowed','o_press',pb); go(d,'OL','peak_pressure_probability_allowed','o_peakprob',pb)
for c in gc: go(d,'OL','g_'+c,'g_'+c,pb+['n'],80 if 'cut' not in c else 25)
d=D.filter((pl.col('pos')=='DL')&pl.col('player_get_off').is_not_null()).with_columns(press=pl.col('time_to_pressure').is_not_null()); pr=['lined_up_position','down','yards_to_go','offense_formation','season','blitzing']
dp=d.filter(pl.col('is_pass'))
go(dp,'DL','press','o_press',pr); go(d,'DL','player_get_off','o_getoff',pr+['is_pass'])
for c in gc: go(dp,'DL','g_'+c,'g_'+c,pr+['n'],80 if 'cut' not in c else 25)
d=D.filter((pl.col('pos')=='DB')&pl.col('coverage_assignment').is_not_null()); cv=['lined_up_position','coverage_assignment','team_coverage_type','down','yards_to_go','cushion','season']
for c in gc: go(d,'DB','g_'+c,'g_'+c,cv+['n'],80 if 'cut' not in c else 25)
go(d.with_columns(ep=pl.col('expected_points_added')),'DB','ep','o_epa_allowed',cv)
# opportunity: scrimmage snaps, year 1 (comparable across classes)
sn=pp.filter(pl.col('season')==pl.col('draft_year')).group_by('nfl_id').agg(pl.len().alias('y1_snaps'))
base=pos.join(sn,on='nfl_id',how='left').with_columns(pl.col('y1_snaps').fill_null(0)).with_columns(o_y1snaps=pl.col('y1_snaps').sqrt())
oc={}
for o in out:
    n=[c for c in o.columns if c not in('nfl_id','pos')]; oc.setdefault(n[0],[]).append(o.drop('pos'))
T_=P.join(base,on='nfl_id').join(R.drop('draft_year'),on='nfl_id').join(trait,on='nfl_id',how='left').join(f40,on='nfl_id',how='left')
for a in ag: T_=T_.join(a,on='nfl_id',how='left')
for l in oc.values(): T_=T_.join(pl.concat(l),on='nfl_id',how='left')
T_=T_.with_columns(log_pick=pl.col('draft_overall_pick').fill_null(280).log(),age=((pl.date(pl.col('draft_year'),9,1)-pl.col('birth_date').cast(pl.Utf8).str.to_date()).dt.total_days()/365.25))
assert T_.height==510
T_.write_parquet('cache/player_table.parquet')
rl=pd.DataFrame(rel,columns=['pos','side','feature','reliability','n']); rl.to_csv('tables/reliability.csv',index=False)
pd.set_option('display.width',200); print(rl.pivot_table(index=['side','feature'],columns='pos',values='reliability').round(2).to_string())
print(rl[rl.side=='nfl'].pivot_table(index='feature',columns='pos',values='n').to_string())
