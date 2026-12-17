"""根据可核对的 CSV 生成实验图。"""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from har_data import TABLES, FIG, CN, LABELS, SEED, read_data
from prepare import FONT

fm.fontManager.addfont(str(FONT))
mpl.rcParams.update({"font.family":fm.FontProperties(fname=FONT).get_name(),
                     "font.size":11, "text.color":"#172F47", "axes.labelcolor":"#425A72",
                     "xtick.color":"#415972", "ytick.color":"#415972",
                     "axes.edgecolor":"#CDD9DF", "axes.spines.top":False,
                     "axes.spines.right":False, "axes.titlepad":9, "axes.unicode_minus":False,
                     "legend.frameon":False, "axes.axisbelow":True, "grid.color":"#E5EBEE",
                     "xtick.major.size":0, "ytick.major.size":0, "figure.dpi":110})
NAVY, TEAL, GOLD = "#1C4D7C","#008674","#D67027"
COLORS = [NAVY,TEAL,GOLD,"#905491","#BC4D55","#528299"]
DIV = LinearSegmentedColormap.from_list("div",["#A64018","#F6D9BA","#F8FAF9","#9ECBD2","#175677"])
BLUE = LinearSegmentedColormap.from_list("blue",["#F3F7F8","#C0E1DB","#208D88","#173F6C"])
FEATURES = {
    "tGravityAcc-mean()-X":"重力 X · 均值", "tGravityAcc-mean()-Y":"重力 Y · 均值",
    "tBodyAcc-std()-X":"身体加速度 X · 标准差", "tBodyGyroMag-mean()":"角速度模长 · 均值",
    "fBodyAccJerk-entropy()-X":"加加速度 X · 频谱熵", "fBodyAccMag-iqr()":"加速度模长 · 频谱四分位距",
    "fBodyGyro-entropy()-X":"角速度 X · 频谱熵", "fBodyGyro-meanFreq()-X":"角速度 X · 平均频率"}


def read(name):
    return pd.read_csv(TABLES / (name+".csv"))


def finish(fig, name):
    fig.savefig(FIG / (name+".png"), dpi=210, bbox_inches="tight", pad_inches=.11, facecolor="white")
    plt.close(fig)


def heat(ax, values, xs, ys, limits, fmt=".2f", cmap=DIV, size=11, counts=None):
    a = np.array(values)
    lo, hi = limits
    ax.imshow(a, aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
    ax.set_xticks(range(len(xs)), xs)
    ax.set_yticks(range(len(ys)), ys)
    ax.tick_params(pad=6)
    for i, j in np.ndindex(a.shape):
        val = a[i,j]
        norm = (val-lo)/(hi-lo)
        white = norm>.63 if cmap==BLUE else norm>.79 or norm<.21
        label = format(val,fmt) if counts is None else (str(counts[i,j]) if counts[i,j] else "·")
        ax.text(j, i, label, ha="center", va="center", color="white" if white else "#19354F", fontsize=size)
    for edge in ax.spines.values():
        edge.set_visible(False)


def distribution():
    d = read("distribution")
    fig, ax = plt.subplots(figsize=(10, 2.65))
    y = np.arange(6)
    ax.barh(y, d.train, height=.66, color=NAVY, label="训练集")
    ax.barh(y, d.test, left=d.train, height=.66, color=TEAL, label="测试集")
    for i, row in d.iterrows():
        for pos, n in [(row.train/2,row.train),(row.train+row.test/2,row.test)]:
            ax.text(pos, i, str(n), va="center",ha="center",color="white")
        ax.text(row.total+24,i,f"{row.total:,}   ({row.share:.1%})", va="center")
    ax.set(yticks=y, yticklabels=CN, xlim=(0,2420), xticks=[])
    ax.invert_yaxis()
    ax.legend(ncol=2,loc="lower left",bbox_to_anchor=(0,1),borderaxespad=0)
    ax.spines[["bottom","left"]].set_visible(False)
    finish(fig,"01_distribution")


def signals():
    d = read("waveforms")
    fig, axes = plt.subplots(3,4,figsize=(11.8,5.2),sharex=True)
    for i, activity in enumerate(LABELS):
        sample = d.loc[d.activity==activity]
        row = i%3
        for col,k in enumerate(["body_acc","body_gyro"]):
            ax = axes[row, col + (i//3)*2]
            for color, axis in zip(COLORS,"xyz"):
                ax.plot(sample.seconds,sample[k+"_"+axis],color=color,lw=1.15,label=axis.upper())
            ax.axhline(0,color="#B9CAD3",lw=.7,zorder=0)
            if col == 0:
                ax.set_ylabel(CN[i],fontsize=12)
            if row==0:
                ax.set_title(["身体加速度 (g)","角速度 (rad/s)"][col])
            if row==2:
                ax.set_xlabel("时间 (s)")
            ax.set_xticks([0, .5, 1, 1.5, 2,2.5])
            ax.tick_params(labelsize=9)
            ax.set_xlim(0,2.56)
            ax.locator_params(axis="y",nbins=4)
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,loc="lower center",bbox_to_anchor=(.5,.96))
    fig.subplots_adjust(wspace=.36,hspace=.22,top=.90,bottom=.12,left=.06,right=.99)
    finish(fig,"02_waveforms")
    d = read("spectra")
    fig, axes = plt.subplots(1,2,figsize=(11,3.6))
    for j, (sensor, title) in enumerate([("body_acc","身体加速度 (g²/Hz)"),("body_gyro","角速度 ((rad/s)²/Hz)")]):
        ax=axes[j]
        for i,activity in enumerate(LABELS):
            m=d[(d.sensor==sensor)&(d.activity==activity)&(d.hz>0)]
            ax.semilogy(m.hz, m["median"],color=COLORS[i],lw=1.8,
                        ls="-" if i<3 else "--",label=CN[i])
        ax.set_title(title)
        ax.set_xlim(0,25)
        ax.set_xlabel("频率 (Hz)")
        ax.grid(True,which="major")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.97),ncol=6)
    fig.subplots_adjust(wspace=.22,top=.88)
    finish(fig,"03_spectra")


def features():
    stats=read("feature_statistics")
    values=stats.pivot(index="feature",columns="activity",values="mean_z").loc[list(FEATURES),LABELS]
    fig, ax=plt.subplots(figsize=(8.6,3.8))
    heat(ax,values,CN,FEATURES.values(),(-2,2))
    finish(fig,"04_mean_z")
    corr=read("correlation").set_index("Unnamed: 0").loc[list(FEATURES),list(FEATURES)]
    fig, ax=plt.subplots(figsize=(8.6,4.25))
    heat(ax,corr,list("ABCDEFGH"),[f"{letter}  {name}" for letter,name in zip("ABCDEFGH",FEATURES.values())],
         (-1,1),size=10.5)
    finish(fig,"05_correlation")
    fig, ax=plt.subplots(figsize=(8.5,3.45))
    mdi=read("selection").nlargest(8,"forest_mdi").iloc[::-1]
    ax.barh(mdi.feature,mdi.forest_mdi*100,height=.64,color=[TEAL]*5+[NAVY]*3)
    for i,n in enumerate(mdi.forest_mdi):
        ax.text(100*n+.05,i,f"{n:.2%}",va="center")
    ax.grid(axis="x")
    ax.set_xlim(0,4.15)
    ax.set_xlabel("节点不纯度平均下降量占比 (%)")
    finish(fig,"06_importance")


def pca():
    d=read("pca_variance")
    pts=read("train_projection")
    fig, (ax,bx)=plt.subplots(1,2,figsize=(11,4))
    ax.plot(d.pc,d.cumulative*100,lw=2.5,color=TEAL)
    for k,xy in zip([90,95,99],[(42,78),(100,85),(165,90)]):
        n=np.searchsorted(d.cumulative,k/100)+1
        ax.scatter(n,k,color=NAVY,s=30)
        ax.annotate(f"{k}% / {n} 维",(n,k),xytext=xy,fontsize=10,ha="center",
                    arrowprops=dict(arrowstyle="-",color=NAVY))
    ax.set(xlim=(0,220),ylim=(45,102),xlabel="主成分个数（展示前 220 个）",ylabel="累计解释方差 (%)")
    ax.grid()
    for i,activity in enumerate(LABELS):
        sub=pts[pts.activity==activity]
        bx.scatter(sub.PC1,sub.PC2,color=COLORS[i],s=5,alpha=.48,lw=0,label=CN[i])
    bx.set_xlabel(f"PC1 ({d.ratio[0]:.2%})")
    bx.set_ylabel(f"PC2 ({d.ratio[1]:.2%})")
    bx.legend(ncol=3,fontsize=9.5,markerscale=3,loc="upper right",handletextpad=.15,columnspacing=.65)
    bx.grid()
    fig.subplots_adjust(wspace=.26)
    finish(fig,"07_pca")


def classification():
    d=read("test_classes")
    keys=["knn","forest","rbf","linear","logit"]
    names=read("models").set_index("key").loc[keys,"name"].tolist()
    values=d.pivot(index="key",columns="activity",values="f1").loc[keys,LABELS]*100
    fig, ax=plt.subplots(figsize=(9.8,2.9))
    heat(ax,values,CN,names,(80,100),fmt=".2f",cmap=BLUE,size=12)
    finish(fig,"08_class_f1")
    df=read("paired_differences").iloc[:5][::-1]
    fig,ax=plt.subplots(figsize=(8.8,3.25))
    names=["时频特征加入角度","频域加入时域","时域加入频域","陀螺仪加入加速度","加速度加入陀螺仪"]
    ax.axvline(0,color="#607E92",lw=1,ls="--")
    for i,(_,row) in enumerate(df.iterrows()):
        x,lo,hi=row[["accuracy_delta","accuracy_lo","accuracy_hi"]]*100
        color=NAVY if lo<=0<=hi else TEAL
        ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt="o",color=color,capsize=4,lw=2,ms=7)
        ax.text(hi+.48,i,f"{x:+.2f}",va="center",color=color)
    ax.set(yticks=range(5),yticklabels=names,xticks=[0,5,10,15,20],
           xlabel="测试准确率差值（百分点）",xlim=(-1.75,20.5),ylim=(-.55,4.55))
    ax.grid(axis="x")
    finish(fig,"09_paired")
    cm=read("test_confusion")
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for ax,k,n in zip(axes,["logit","linear"],["逻辑回归","线性 SVM"]):
        counts=cm[cm.key==k].set_index("actual").loc[LABELS,LABELS].values
        heat(ax,counts/counts.sum(1)[:,None], CN,CN,(0,1),cmap=BLUE,counts=counts,size=12)
        ax.set_title(n)
        ax.set_xlabel("预测活动")
        ax.set_ylabel("真实活动")
    fig.subplots_adjust(wspace=.34)
    finish(fig,"10_confusion")
    fig, (ax,bx)=plt.subplots(1,2,figsize=(11,3.55),gridspec_kw={"width_ratios":[1.23,1]})
    sub=read("test_subjects").query('key == "logit"').sort_values("accuracy")
    coords=np.arange(len(sub))
    ax.hlines(coords,80,sub.accuracy*100,color="#B8D7D7",lw=1.7)
    ax.scatter(sub.accuracy*100,coords,s=55,color=[GOLD if i<2 else TEAL for i in coords],zorder=3)
    for i,v in enumerate(sub.accuracy):
        ax.text(v*100+.58,i,f"{v:.1%}",va="center",fontsize=10.5)
    ax.set(yticks=coords,yticklabels=[f"ID {i:02d}" for i in sub.subject],xlim=(80,104.4),
           xticks=[80,85,90,95,100],xlabel="逻辑回归测试准确率 (%)")
    ax.grid(axis="x")
    tr,_=read_data()
    feat="tGravityAcc-mean()-X"
    for i,activity in enumerate(LABELS[3:]):
        v=tr.loc[tr.Activity==activity,feat]
        parts=bx.boxplot(v,positions=[i],widths=.46,showfliers=False,patch_artist=True,
                         medianprops={"color":NAVY,"linewidth":2},boxprops={"edgecolor":NAVY})
        parts["boxes"][0].set_facecolor(["#AEDFCF","#C0D5E5","#FFD0AC"][i])
    bx.set(xticks=range(3),xticklabels=CN[3:],ylabel="重力 X 均值（数据集归一化值）")
    bx.grid(axis="y")
    fig.subplots_adjust(wspace=.30)
    finish(fig,"11_subjects")
    # 单独保存其余模型的混淆矩阵。
    fig,axes=plt.subplots(2,3,figsize=(14,8.5))
    for ax,(_,row) in zip(axes.flat,read("models").iterrows()):
        counts=cm[cm.key==row.key].set_index("actual").loc[LABELS,LABELS].values
        heat(ax,counts/counts.sum(1)[:,None],CN,CN,(0,1),cmap=BLUE,counts=counts,size=11)
        ax.set_title(row["name"])
    fig.subplots_adjust(wspace=.27,hspace=.35)
    finish(fig,"12_all_confusions")


if __name__=="__main__":
    distribution()
    signals()
    features()
    pca()
    classification()
