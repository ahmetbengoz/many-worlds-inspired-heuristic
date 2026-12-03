from pathlib import Path
import shutil
R=Path(__file__).resolve().parent
if __name__=='__main__':
    root=R.parents[1];t=R/'tsp';t.mkdir(exist_ok=True)
    for p in (root/'data').rglob('*.tsp'):
        if not (t/p.name).exists():shutil.copyfile(p,t/p.name)
    if not (t/'berlin52.tsp').exists():raise SystemExit('Use the full repository or the supplement with bundled inputs.')
