"""Four panels compare identical group means across checkpoint choices."""
from .analyze48 import read, DOC, METRICS, PAPER
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def plot():
    fixed=read(DOC/'analysis/groups.csv')
    exp=read(DOC/'exploratory/groups.csv')
    fig,axes=plt.subplots(2,2,figsize=(13,8.7))
    fig.subplots_adjust(left=.11,right=.97,top=.81,bottom=.115,wspace=.31,hspace=.38)
    fig.text(.045,.94,"Workflow scheduling  /  improvement over published means",size=19,weight='bold',color='#162d4d')
    fig.text(.045,.905,"Percent reduction by outcome. Each panel uses a separate scale. Positive values are better.",size=11,color='#365269')
    idx=np.arange(len(PAPER))
    for ax,metric,title in zip(axes.flat,METRICS,('Makespan','Energy','Cost','Tardiness')):
        ax.set_title(title,loc='left',size=13,weight='bold',color='#162d4d')
        ax.axvline(0,color='#566b76',lw=.8)
        for offset,rows,name,label,color in ((-.23,fixed,'archive47','Experiment 47','#93a5b7'),
                (0,fixed,'full','48  fixed protocol','#245581'),(.23,exp,'full','48  exploratory','#087968')):
            arr=[float(r['gain_pct']) for r in rows if r['arm']==name and r['metric']==metric]
            ax.barh(idx+offset,arr,.21,label=label,color=color)
        ax.set_yticks(idx,list(PAPER))
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.15)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6,colors='#233F56',labelsize=9)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.038,.89),ncol=3,frameon=False)
    fig.text(.045,.036,'10 independent DAGs per synthetic group  /  5 seeds per scientific topology  /  DAQ-TORL Tables 9 and 10',size=10,color='#365269')
    fig.savefig(DOC/'comparison.png',dpi=150)
if __name__=="__main__":
    plot()
