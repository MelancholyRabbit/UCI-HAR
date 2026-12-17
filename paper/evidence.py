"""从原实验输出复算论文的增量分析，生成可供复核的数据表与印刷用图。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap

BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
from har_data import TABLES, LABELS, CN, read_data

EXTRA = BASE/"补充分析"
EXTRA.mkdir(exist_ok=True)


def read(name):
    return pd.read_csv(TABLES/(name+".csv"))


def out(name, data):
    data.to_csv(EXTRA/(name+".csv"), index=False, encoding="utf-8-sig")


def analyse():
    tr,te = read_data()
    p = read("test_predictions")
    assert (p.subject==te.subject).all() and (p.actual==te.Activity).all()
    assert np.array_equal(p.row, np.arange(1,len(te)+1))
    by_class, by_subject = [], []
    for split in ("oof","test"):
        df = read(split+"_predictions")
        for old,new in [("acc","both"),("time","both"),("logit","linear"),("rbf","corr"),("both","rbf")]:
            a,b = df[old].eq(df.actual),df[new].eq(df.actual)
            transitions = pd.DataFrame(dict(n=1, before=a, after=b, corrected=(~a & b),
                                           introduced=(a & ~b), same_right=(a & b), same_wrong=(~a & ~b)))
            for key,dest in [("actual",by_class),("subject",by_subject)]:
                tab = transitions.groupby(df[key]).sum()
                tab["net"] = tab.corrected-tab.introduced
                tab["delta_pp"] = tab.net*100/tab.n
                assert (tab.after-tab.before==tab.net).all()
                assert (tab.n==tab.corrected+tab.introduced+tab.same_right+tab.same_wrong).all()
                dest.append(tab.assign(split=split, old=old, new=new).reset_index())
    byclass = pd.concat(by_class,ignore_index=True)
    byid = pd.concat(by_subject,ignore_index=True)
    out("paired_by_class",byclass)
    out("paired_by_subject",byid)
    for f in [byclass,byid]:
        print(f.query("old=='acc' and new=='both' and split=='test'").round(3).to_string(index=False))
    sit = p.actual.eq("SITTING")
    st = p.actual.eq("STANDING")
    segs = {"坐姿判对":sit & p.logit.eq("SITTING"),"坐姿判成站立":sit & p.logit.eq("STANDING"),
            "实际站立":st}
    rows=[]
    for name, mask in segs.items():
        for col in ["tGravityAcc-mean()-"+a for a in "XYZ"]+["tBodyGyroMag-mean()"]:
            x = te.loc[mask,col]
            rows.append(dict(group=name,feature=col,n=len(x),subjects=te.loc[mask,"subject"].nunique(),
                             q25=x.quantile(.25),median=x.median(),q75=x.quantile(.75)))
    out("posture_features",pd.DataFrame(rows))
    sub = pd.DataFrame(dict(n=1,errors=p.actual.ne(p.logit),sit_n=sit,
                            sit_to_stand=segs["坐姿判成站立"],stand_n=st,
                            stand_to_sit=st&p.logit.eq("SITTING"))).groupby(p.subject).sum()
    sub["accuracy"] = 1-sub.errors/sub.n
    sub["sit_to_stand_rate"] = sub.sit_to_stand/sub.sit_n
    sub["stand_to_sit_rate"] = sub.stand_to_sit/sub.stand_n
    out("posture_by_subject",sub.reset_index())
    print(sub.round(4).to_string())
    print("equal-weight accuracy",sub.accuracy.mean())
    assert sub.errors.sum()==131 and sub.sit_to_stand.sum()==58
    return te, segs, byid, byclass, sub


def charts(te,segs,byid,byclass,sub):
    font=BASE/"fonts"/"serif.ttf"
    if not font.exists():
        font=BASE.parent/"assets"/"NotoSansSC-Regular.ttf"
    fm.fontManager.addfont(str(font))
    mpl.rcParams.update({"font.family":fm.FontProperties(fname=font).get_name(),"font.size":9.7,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#778697","axes.linewidth":.7,
                         "axes.axisbelow":True,"axes.unicode_minus":False,
                         "xtick.major.size":2.5,"ytick.major.size":2.5,
                         "legend.frameon":False,"legend.fontsize":9,
                         "grid.color":"#dce2e8","grid.linewidth":.55})
    navy,red,teal="#143f65","#a84627","#0f7169"
    cmap=LinearSegmentedColormap.from_list("unipolar",["#ffffff","#c4dceb","#32769e","#143c60"])
    def finish(fig,name):
        fig.savefig(EXTRA/(name+".png"),dpi=330,bbox_inches="tight",pad_inches=.05,facecolor="white")
        plt.close(fig)
    def axes(h):
        return plt.subplots(figsize=(5.4,h))
    d=read("waveforms")
    fig,ax=axes(2.1)
    for act,label,col,ls in zip(LABELS[:3],CN[:3],[navy,teal,red],["-","--","-."]):
        part=d[d.activity==act]
        y=np.linalg.norm(part[["body_acc_x","body_acc_y","body_acc_z"]],axis=1)
        ax.plot(part.seconds,y,color=col,ls=ls,lw=1.2,label=label)
    ax.grid(axis="y")
    ax.legend(loc="upper center",ncol=3,bbox_to_anchor=(.5,1.20))
    ax.set(xlim=(0,2.56),ylim=(0,None),xlabel="时间 / s",ylabel="身体加速度模长 / g")
    finish(fig,"wave")
    d=read("spectra")
    fig,ax=axes(2.35)
    for act,label,col,ls in zip(LABELS,CN,[navy,teal,red]*2,["-","--","-."]*2):
        part=d[(d.sensor=="body_gyro") & (d.activity==act)&(d.hz>0)&(d.hz<12.6)]
        ax.semilogy(part.hz,part["median"],ls=ls,color=col,lw=1.3,
                    marker="o" if act in LABELS[3:] else None,markersize=2.8,markevery=3,label=label)
    ax.grid(axis="y")
    ax.legend(ncol=3,loc="upper right",columnspacing=.7,borderpad=.15)
    ax.set(xlim=(0,12.5),xlabel="频率 / Hz",ylabel="角速度功率谱密度 / [(rad/s)²/Hz]")
    finish(fig,"power")
    d=read("pca_variance")
    fig,ax=axes(2.15)
    ax.plot(d.pc,d.cumulative*100,lw=1.7,color=navy)
    for i,(q,xy) in enumerate(zip([80,90,95,99],[(29,63),(67,76),(109,82),(164,87)])):
        n=np.searchsorted(d.cumulative,q/100)+1
        ax.vlines(n,45,q,linestyles="dotted",color="#899aaa",lw=.8)
        ax.scatter(n,q,color=red,s=17,zorder=3)
        ax.annotate(f"{n} 维 / {q}%",(n,q),xytext=xy,fontsize=9,ha="center",
                    arrowprops=dict(arrowstyle="-",color="#527288",lw=.6))
    ax.set(xlim=(0,210),ylim=(46,102),xlabel="主成分个数",ylabel="累计解释方差 / %")
    ax.grid(axis="y")
    finish(fig,"pca")
    fig,ax=axes(2.85)
    cm=read("test_confusion").query("key=='logit'").set_index("actual").loc[LABELS,LABELS].values
    ax.imshow(cm/cm.sum(1,keepdims=True),cmap=cmap,vmin=0,vmax=1,aspect="auto")
    for i,j in np.ndindex(cm.shape):
        ax.text(j,i,str(cm[i,j]) if cm[i,j] else "·",va="center",ha="center",
                color="white" if i==j else red if cm[i,j]>=10 else "#253549",fontsize=10.8)
    ax.set(yticks=range(6),yticklabels=CN,xticks=range(6),xticklabels=CN,
           xlabel="预测类别",ylabel="真实类别")
    for k in range(5):
        ax.axvline(k+.5,lw=.4,color="#d1dce4")
        ax.axhline(k+.5,lw=.4,color="#d1dce4")
    ax.tick_params(length=0,pad=5)
    finish(fig,"cm")
    fig,ax=axes(2.65)
    data=byclass.query("split=='test' and old=='acc' and new=='both'").set_index("actual").loc[LABELS]
    y=np.arange(6)
    ax.barh(y,data.corrected,height=.58,color=navy,label="由错转对")
    ax.barh(y,-data.introduced,height=.58,color="#e5ab91",edgecolor=red,hatch="///",lw=.7,label="由对转错")
    ax.axvline(0,color="#344450",lw=.65)
    for i,(u,v) in enumerate(zip(data.corrected,data.introduced)):
        ax.text(u+1.15,i,str(u),va="center")
        if v: ax.text(-v-1,i,str(v),ha="right",va="center")
    ax.set(yticks=y,yticklabels=CN,xlim=(-21,68),xticks=[-20,-10,0,10,20,30,40,50,60],
           xticklabels=[20,10,0,10,20,30,40,50,60],xlabel="窗口数")
    ax.invert_yaxis()
    ax.legend(loc="upper right",ncol=2,handlelength=1.4,columnspacing=.95)
    ax.grid(axis="x")
    finish(fig,"pairs")
    fig,ax=axes(2.2)
    values=[te.loc[mask,"tGravityAcc-mean()-Y"] for mask in segs.values()]
    bp=ax.boxplot(values,orientation="horizontal",widths=.52,patch_artist=True,showfliers=False,
                  medianprops=dict(color="#081828",lw=1.5),whiskerprops=dict(color="#49677e"))
    for patch,color in zip(bp["boxes"],["#d2e6f1","#f3cbb5","#bbdcd9"]):
        patch.set_facecolor(color)
        patch.set_edgecolor("#49677e")
    ax.set(yticks=[1,2,3],yticklabels=[f"{name} ({len(v)})" for name,v in zip(segs,values)],
           xlabel="重力加速度 Y 轴均值（归一化值）")
    ax.invert_yaxis()
    ax.axvline(0,ls="--",color="#93999f",lw=.8)
    ax.grid(axis="x")
    finish(fig,"posture")


if __name__=="__main__":
    charts(*analyse())
