"""Convert raw CSVs to parquet once (fast reloads)."""
import polars as pl, pathlib, os
R=pathlib.Path(__file__).resolve().parent; D=pathlib.Path(os.environ.get('NFL_DATA',R.parent/'nfl-big-data-bowl-2027'/'nfl-big-data-bowl-2027'))
for f in sorted(D.glob('*.csv')):
    o=R/'cache'/(f.stem+'.parquet')
    if o.exists(): continue
    pl.scan_csv(f,null_values=['NA',''],infer_schema_length=100000).sink_parquet(o)
    print(f.name, pl.scan_parquet(o).select(pl.len()).collect().item(),flush=True)
