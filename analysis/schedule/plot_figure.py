from pathlib import Path
import numpy as np,csv,json
P=Path(__file__).resolve().parent
def plot():
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 v=list(csv.DictReader((P/'fresh_instances.csv').open()));s=json.loads((P/'summary.json').read_text())['fresh']
 fig,ax=plt.subplots(figsize=(6.3,2.6));rng=np.random.default_rng(42)
 for y,(k,l,col) in enumerate([('length-class','Length minus class','#ad5429'),('class-transfer','Class minus transfer','#1b6788')]):
  h=s['tests'][k];xs=[float(x[k]) for x in v];ax.scatter(xs,y+rng.uniform(-.13,.13,len(xs)),s=15,color=col,alpha=.61,edgecolors='none')
  ax.plot(h['ci'],[y-.22]*2,color='black',lw=2);ax.plot(h['median'],y-.22,'D',color='black',ms=4)
 ax.axvline(0,color='#777',ls='--',lw=.8);ax.set_yticks([0,1],['Length minus class','Class minus transfer']);ax.set_ylim(-.48,1.42);ax.set_xlabel('Difference in mean reference excess (percentage points)');ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(P/'Fig5.jpeg',dpi=600,pil_kwargs={'quality':96,'subsampling':0});plt.close(fig)

if __name__=="__main__": plot()
