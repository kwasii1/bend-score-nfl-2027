import polars as pl, sys
from kinematics import *
y=int(sys.argv[1]); K=['nfl_id','game_id','play_id']
g=pl.scan_parquet('cache/games.parquet').filter(pl.col('season_type')=='REG').select('game_id')
END=['pass_arrived','pass_outcome_caught','pass_outcome_incomplete','pass_outcome_interception','pass_outcome_touchdown','qb_sack','qb_strip_sack','tackle','out_of_bounds','touchdown','fumble','qb_slide','qb_kneel','qb_spike']
t=pl.scan_parquet(f'cache/game_tracking_{y}.parquet').join(g,on='game_id',how='semi').with_columns(ts=pl.col('time').str.to_datetime()).collect().sort(K+['ts'])
raw=t.height
sn=t.filter(pl.col('event').is_in(['ball_snap','snap_direct'])).group_by(K).agg(pl.col('ts').min().alias('t0'))
t=t.join(sn,on=K).filter(pl.col('ts')>=pl.col('t0'))
en=t.filter(pl.col('event').is_in(END)).group_by(K).agg(pl.col('ts').min().alias('t1'))
t=t.join(en,on=K,how='left').with_columns(tau=(pl.col('ts')-pl.col('t0')).dt.total_milliseconds()/1000).filter((pl.col('ts')<=pl.col('t1').fill_null(pl.col('t0')+pl.duration(seconds=8)))&(pl.col('tau')<=8)).sort(K+['ts'])
bad=t.group_by(K).agg((pl.col('s').max()>12.5).alias('bad'))
t=t.join(bad.filter(~pl.col('bad')),on=K,how='semi').drop('event','o')
o=add_kin(t,K).group_by(K).agg([pl.len().alias('n')]+AGG).filter(pl.col('n')>=10).with_columns(season=pl.lit(y))
o.write_parquet(f'cache/game_plays_{y}.parquet'); print(y,'raw',raw,'plays',o.height,'dropped for impossible speed',bad['bad'].sum())
