"""Export a four-panel group comparison in physical units for each study."""
from pathlib import Path
import sys
from analyze import GROUPS, METRICS, LABELS, rows
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def chart(out):
    r=rows(out/"groups.csv")
    fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout="constrained")
    for m,label,ax in zip(METRICS,LABELS,axes.flat):
        data=[next(row for row in r if row["group"]==g and row["metric"]==m) for g in GROUPS]
        for delta,arm,color,name in [(-.17,"prior_interval","#ac6337","Previous interval"),
                                    (.17,"full","#17665f","Proposed policy")]:
            ax.bar(np.arange(6)+delta,[float(row[arm]) for row in data],.34,label=name,color=color)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(6),GROUPS,rotation=20,ha="right")
        ax.set_title(label,loc="left")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Replay outcomes by workflow group   |   logarithmic scales")
    fig.savefig(out/"outcomes.png",dpi=180)
    plt.close(fig)

if __name__=="__main__":
    chart(Path(sys.argv[1]))

