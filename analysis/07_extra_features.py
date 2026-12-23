"""Signed (left/right) cornering for everyone, and backpedal-and-break features for DBs. arg: combine | 2023 | 2024 | 2025"""
import polars as pl, numpy as np, sys
from kinematics import add_kin
pos=pl.read_parquet('cache/combine_results.parquet').select('nfl_id',pos='combine_position')
LR=[pl.col('al').filter((pl.col('cr')>0)&(pl.col('v')>1.5)).quantile(.95).alias('latL'),pl.col('al').filter((pl.col('cr')<0)&(pl.col('v')>1.5)).quantile(.95).alias('latR'),
    ((pl.col('cr')>0)&(pl.col('v')>1.5)).sum().alias('nL'),((pl.col('cr')<0)&(pl.col('v')>1.5)).sum().alias('nR')]
def after(v,tb):
    """same break definition for drill and game: v = speed series, tb = break frame"""
    if tb+10>=len(v): return None
    hit=np.nonzero(v[tb:tb+26]>=6)[0]
    return float(v[tb+10]-v[tb]),(hit[0]*.1 if len(hit) else 2.5),float(v[max(0,tb-10):tb+1].max()),float(v[tb])
S=['burst','t6','pedal','v_break']
if sys.argv[1]=='combine':
    K=['draft_year','nfl_id','event_id']
    t=pl.read_parquet('cache/combine_tracking.parquet').filter(pl.col('entity_type')=='PLAYER').with_columns(ts=pl.col('time').str.to_datetime()); t=add_kin(t.sort(K+['ts']),K)
    t.group_by(K+['drill_type','drill_name']).agg(LR).write_parquet('cache/combine_lr.parquet')
    rows=[]
    for d in('BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION','BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL','W_DRILL'):
        for (y,p,e),g in t.filter(pl.col('drill_name')==d).group_by(K,maintain_order=True):
            v=g['v'].to_numpy(); h=np.unwrap(np.arctan2(g['vx'].to_numpy(),g['vy'].to_numpy()))
            if d=='W_DRILL':
                f=np.nonzero(v>=5)[0]
                if not len(f): continue
                tb=f[0]; side=0
                while tb>0 and v[tb-1]<v[tb]: tb-=1   # walk back to the last plant before the final sprint
            else:
                st=np.nonzero(v>=2)[0]
                if not len(st): continue
                h0=np.median(h[st[0]:st[0]+6]); q=np.nonzero(np.abs(h[st[0]:]-h0)>np.radians(12 if '45' in d else 30))[0]
                if not len(q): continue
                tb=st[0]+q[0]; side=int(np.sign(h[tb]-h0))
            r=after(v,tb)
            if r: rows.append((y,p,e,d,side)+r)
    o=pl.DataFrame(rows,schema=K+['drill_name','side']+S,orient='row'); o.write_parquet('cache/combine_breaks.parquet'); print(o.group_by('drill_name').agg([pl.len()]+[pl.col(c).mean().round(2) for c in S]+[pl.col('side').mean()]))
else:
    y=int(sys.argv[1]); K=['nfl_id','game_id','play_id']; END=['pass_arrived','pass_outcome_caught','pass_outcome_incomplete','pass_outcome_interception','pass_outcome_touchdown','qb_sack','qb_strip_sack','tackle','out_of_bounds','touchdown','fumble','qb_slide','qb_kneel','qb_spike']
    g=pl.scan_parquet('cache/games.parquet').filter(pl.col('season_type')=='REG').select('game_id')
    t=pl.scan_parquet(f'cache/game_tracking_{y}.parquet').join(g,on='game_id',how='semi').with_columns(ts=pl.col('time').str.to_datetime()).collect()
    sn=t.filter(pl.col('event').is_in(['ball_snap','snap_direct'])).group_by(K).agg(pl.col('ts').min().alias('t0')); t=t.join(sn,on=K).filter(pl.col('ts')>=pl.col('t0'))
    en=t.filter(pl.col('event').is_in(END)).group_by(K).agg(pl.col('ts').min().alias('t1')); t=t.join(en,on=K,how='left').filter((pl.col('ts')<=pl.col('t1').fill_null(pl.col('t0')+pl.duration(seconds=8)))&(pl.col('ts')<=pl.col('t0')+pl.duration(seconds=8))).sort(K+['ts'])
    t=add_kin(t.select(K+['ts','x','y','s','dir','o']),K).filter(pl.col('v').max().over(K)<=12.5)
    t.group_by(K).agg(LR+[pl.col('y').first().alias('y0')]).write_parquet(f'cache/game_lr_{y}.parquet')
    # DB coverage snaps: body orientation vs motion gives a true backpedal
    cv=pl.read_parquet('cache/player_play.parquet').filter(pl.col('coverage_assignment').is_not_null()).join(pos.filter(pl.col('pos')=='DB'),on='nfl_id').select(K)
    t=t.join(cv,on=K,how='semi').sort(K+['ts']).with_columns(back=(((pl.col('o')-pl.col('dir')+540)%360-180).abs()))
    rows=[]
    for k,q in t.select(K+['v','back']).group_by(K,maintain_order=True):
        v=q['v'].to_numpy(); b=q['back'].to_numpy(); bk=(b>120)&(v>1.5); run=0; ped=False; tb=None
        for i in range(min(len(v),40)):
            if bk[i]: run+=1; ped|=run>=4
            else:
                if ped and b[i]<90: tb=i; break
                run=0
        if tb is None: continue
        r=after(v,tb)
        if r: rows.append(k+(tb*.1,)+r)
    o=pl.DataFrame(rows,schema=K+['t_break']+S,orient='row'); o.write_parquet(f'cache/game_breaks_{y}.parquet'); print(y,'coverage snaps',cv.height,'pedal-breaks',o.height,o.select([pl.col(c).mean().round(2) for c in S]).row(0))
