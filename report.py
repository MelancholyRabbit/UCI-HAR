"""同一份实验记录导出可编辑的 Word 和分页 PDF。"""
import inspect
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/".deps"))

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from PIL import Image
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
import pandas as pd

from har_data import FIG, OUT, TABLES, CN, LABELS
from prepare import FONT
import experiment

TITLE = "智能手机多传感器人体活动识别与行为特征分析"
FILE = OUT / "选题三-实验报告"
NAVY, TEAL, GRAY, BLACK = "#183656", "#037769", "#50687A", "#1D3447"
PALE = "#EAF5F2"
W,H = A4
LEFT = 49
WIDTH = W - 2*LEFT
pdfmetrics.registerFont(TTFont("SC", str(FONT)))


def lines(text, width, pt, face="SC"):
    words = re.findall(r"[a-zA-Z0-9_.%+-]+|.", text)
    current = ""
    for token in words:
        if (current and pdfmetrics.stringWidth(current+token,face,pt)>width
                and token not in "，。、；％）”】！？"):
            yield current.rstrip()
            current = ""
        if token.isspace() and not current:
            continue
        current += token
    if current:
        yield current.rstrip()


def wordtext(p,txt,size=10.5,color=BLACK,bold=False,leading=17,after=4,center=False,code=False):
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = Pt(leading)
    p.paragraph_format.widow_control = False
    if center:
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    run=p.add_run(txt)
    run.font.name="Consolas" if code else "Arial"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size=Pt(size)
    run.font.bold=bold
    run.font.color.rgb=RGBColor.from_string(color[1:])
    return p


class Report:
    def __init__(self):
        self.doc=Document()
        section=self.doc.sections[0]
        section.page_width=Pt(W)
        section.page_height=Pt(H)
        section.top_margin=Pt(50)
        section.bottom_margin=Pt(47)
        section.left_margin=section.right_margin=Pt(LEFT)
        section.header_distance=section.footer_distance=Pt(22)
        wordtext(section.header.paragraphs[0],"数据科学  03205      /      选题三      /      UCI HAR",9,TEAL,leading=14)
        footer=wordtext(section.footer.paragraphs[0],"人体活动识别实验记录       /       ",9,GRAY,leading=14)
        field=OxmlElement("w:fldSimple")
        field.set(qn("w:instr"),"PAGE")
        footer._p.append(field)
        self.doc.core_properties.title=TITLE
        self.doc.core_properties.author="UCI HAR"
        self.pdf=Canvas(str(FILE.with_suffix(".pdf")),pagesize=A4,pageCompression=1)
        self.pdf.setTitle(TITLE)
        self.pdf.setAuthor("UCI HAR")
        self.n=0

    def text(self,x,y,s,size,color,align="left",face="SC"):
        self.pdf.setFont(face,size)
        self.pdf.setFillColor(color)
        method={"left":self.pdf.drawString, "center":self.pdf.drawCentredString,
                "right":self.pdf.drawRightString}[align]
        method(x,H-y,s)

    def rect(self,x,y,w,h,color):
        self.pdf.setFillColor(color)
        self.pdf.rect(x,H-y-h,w,h,fill=1,stroke=0)

    def closepage(self):
        print(f"Page {self.n:02d} end {self.y:.1f} / 781")
        if self.y>781:
            raise ValueError(f"Overflow on page {self.n}: {self.y}")
        self.rect(LEFT,789,WIDTH,.6,"#CBD9DF")
        self.text(LEFT,808,"数据科学  /  人体活动识别实验记录",9,GRAY)
        self.text(W-LEFT,808,f"{self.n:02d}",10,TEAL,"right")
        self.pdf.showPage()

    def page(self,section,title,subtitle=""):
        if self.n:
            self.closepage()
        self.n+=1
        self.rect(LEFT,33,18,3,TEAL)
        self.text(LEFT+25,38,"数据科学   03205     /     选题三",9,TEAL)
        self.text(W-LEFT,38,"UCI HAR     /     "+section,9,GRAY,"right")
        pt=20 if len(title)>21 else 22
        self.text(LEFT,76,title,pt,NAVY)
        self.y=94
        p=self.doc.add_paragraph()
        p.paragraph_format.page_break_before = self.n>1
        wordtext(p,title,17,NAVY,True,leading=29,after=9)
        if subtitle:
            self.note(subtitle)

    def p(self,txt,pt=11.1,leading=18.6,after=7,color=BLACK):
        for s in lines(txt,WIDTH-5,pt):
            self.text(LEFT,self.y+pt,s,pt,color)
            self.y+=leading
        self.y+=after
        wordtext(self.doc.add_paragraph(),txt,pt-.45,color,leading=leading-1.2,after=after)

    def note(self,txt):
        self.p(txt,9.6,15.5,8,GRAY)

    def h(self,txt):
        self.rect(LEFT,self.y+5,3,13,TEAL)
        self.text(LEFT+9,self.y+16,txt,13,TEAL)
        self.y+=27
        wordtext(self.doc.add_paragraph(),txt,12,TEAL,True,leading=21,after=3)

    def image(self,name,caption,scale=1):
        path=next(FIG.glob(name+"_*.png"))
        with Image.open(path) as im:
            w=WIDTH*scale
            h=w*im.height/im.width
        self.pdf.drawImage(str(path),(W-w)/2,H-self.y-h,w,h)
        self.y+=h+4
        self.text(W/2,self.y+9,caption,9.1,GRAY,"center")
        self.y+=24
        paragraph=self.doc.add_paragraph()
        paragraph.paragraph_format.space_after=Pt(0)
        paragraph.paragraph_format.line_spacing=1
        paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER
        paragraph.add_run().add_picture(str(path),width=Pt(w*.97))
        wordtext(self.doc.add_paragraph(),caption,9,GRAY,leading=15,after=6,center=True)

    def table(self,head,rows,widths,highlight=(),rowh=21,sz=9.5):
        widths=[WIDTH*k/sum(widths) for k in widths]
        tab=self.doc.add_table(rows=0,cols=len(head))
        tab.autofit=False
        for c,w in zip(tab.columns,widths):
            c.width=Pt(w)
        for i,row in enumerate([head]+rows):
            bg=NAVY if not i else PALE if row[0] in highlight else ("#F0F4F7" if i%2 else "#F9FAFB")
            fg="#FFFFFF" if not i else TEAL if row[0] in highlight else BLACK
            self.rect(LEFT,self.y,WIDTH,rowh-.6,bg)
            cells=tab.add_row().cells
            x=LEFT
            assert len(row)==len(widths)
            for j,(s,w,cell) in enumerate(zip(row,widths,cells)):
                s=str(s)
                if pdfmetrics.stringWidth(s,"SC",sz)> w-4:
                    print("Check cell",s,w)
                self.text(x+w/2,self.y+rowh/2+sz*.34,s,sz,fg,"center")
                x+=w
                cell.width=Pt(w)
                cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                shade=OxmlElement("w:shd")
                shade.set(qn("w:fill"),bg[1:])
                cell._tc.get_or_add_tcPr().append(shade)
                wordtext(cell.paragraphs[0],s,sz-.8,fg,False,rowh-1,0,True)
            self.y+=rowh
        self.y+=9
        wordtext(self.doc.add_paragraph(),"",1,leading=5,after=0)

    def code(self,txt):
        txt=txt.strip("\n")
        length=max(map(len,txt.splitlines()))
        pt=min(8.3,(WIDTH-20)/(.60*length))
        h=11*len(txt.splitlines())+16
        self.rect(LEFT,self.y,WIDTH,h,"#F1F5F7")
        self.y+=8
        for s in txt.splitlines():
            self.text(LEFT+9,self.y+8,s,pt,NAVY,face="Courier")
            self.y+=11
        self.y+=17
        wordtext(self.doc.add_paragraph(),txt,pt-.2,NAVY,leading=10.8,after=9,code=True)

    def finish(self):
        self.closepage()
        self.pdf.save()
        self.doc.save(str(FILE.with_suffix(".docx")))


def df(name):
    return pd.read_csv(TABLES/(name+".csv"))


def pct(x):
    return f"{x*100:.2f}"


def scoretable(r,data,keys,high):
    rows=[]
    for key in keys:
        v=data.loc[key]
        rows.append([v["name"],int(v.dimensions),pct(v.cv_f1_macro),pct(v.accuracy),
                     pct(v.precision_macro),pct(v.recall_macro),pct(v.f1_macro)])
    r.table(["输入特征","维数","验证 F1","准确率","精确率","召回率","F1"],rows,
            [160,42,62,60,60,60,53],high,rowh=20,sz=9.4)


def main():
    verification=json.loads((OUT/"verification.json").read_text())
    assert verification["status"]=="passed" and verification["selected"]=="logit"
    m=df("models").set_index("key")
    a=df("ablations").set_index("key")
    stats=df("signal_summary").set_index(["sensor","activity"])
    r=Report()
    r.page("实验概览",TITLE,"深圳大学  ·  数据科学课程选题三  /  实验报告与可复现结果")
    r.h("主要结果")
    r.p("在 21 名受试者上训练，用另外 9 人的 2,947 个窗口评估。训练集分组五折验证选出的逻辑回归取得 95.55% 的测试准确率和 95.53% 的宏 F1。线性 SVM 的测试准确率为 96.17%，在本次五种分类器中最高。两者最常见的错误都是把坐姿判成站立。")
    r.p("固定使用 RBF SVM 时，加入角速度特征使仅用加速度时频特征的准确率从 91.35% 升至 95.55%。双传感器仅用时域特征已达 95.66%，再加入频域特征未见稳定提升。")
    r.h("数据来源与样本分布")
    r.image("01","图 1   六类活动的窗口数。条内为分组数量，右侧为合计及其占全部窗口的比例。")
    r.p("30 名年龄在 19 至 48 岁之间的志愿者将 Samsung Galaxy S II 佩戴在腰部，按要求完成六种活动。加速度计与陀螺仪均按 50 Hz 三轴采样，实验人员依据录像标注活动。每个窗口持续 2.56 秒，共 128 点，相邻窗口重叠 50%。数据来源见第 10 页。")
    r.h("质量检查与预处理")
    r.p("Kaggle 训练集和测试集分别有 7,352 与 2,947 行。逐行核对 UCI 原版，受试者编号、活动标签和 5,777,739 个特征值均一致。没有缺失值、无穷值、重复特征行、常量列或超出 [-1, 1] 的特征值。保留全部样本，避免删除真实的高强度运动窗口。")
    r.p("输入只含 561 个特征，受试者编号只用于分组。每列减去训练折均值，再除以该折标准差。验证折或测试集只使用相应训练数据拟合的参数。")

    r.page("时域分析","六类活动中的加速度与角速度")
    r.p("UCI 对传感器信号先做去噪预处理，再以截止频率为 0.3 Hz 的巴特沃斯低通滤波器估计重力分量。以下使用训练集的身体加速度和角速度窗口。身体加速度已扣除重力，单位 g 表示标准重力加速度。")
    r.image("02","图 2   每类选取一个真实窗口。各子图采用独立纵轴，比较幅值时请参照表 1。")
    r.h("表 1   三轴合成均方根及主频的类别中位数")
    rows=[]
    for cn,key in zip(CN,LABELS):
        acc,gyro=[stats.loc[(k,key)] for k in ("body_acc","body_gyro")]
        rows.append([cn,int(acc.n),f"{acc.rms_median:.4f}",f"{gyro.rms_median:.4f}",
                     f"{acc.peak_hz_median:.2f}",f"{gyro.peak_hz_median:.2f}"])
    r.table(["活动","窗口数","加速度 RMS (g)","角速度 RMS (rad/s)","加速度峰 (Hz)","角速度峰 (Hz)"],
            rows,[46,53,102,117,92,87],["下楼"],sz=9.3)
    r.note("每个窗口先将三轴平方相加，沿时间求均值后开方得到 RMS。示例窗口取两种 RMS 在对数空间内距该类中位数最近的一行。主频为非零频率中功率最大的频点，频谱计算见下一页。")
    r.p("下楼的身体加速度 RMS 中位数为 0.4465 g，约为步行的 1.43 倍。上楼和下楼的角速度 RMS 都高于步行。三类静态活动的身体加速度 RMS 均低于 0.014 g，坐姿与站立的幅值接近，需结合方向或微动信息区分。")

    r.page("频域分析","运动强度与频率分布提供不同线索")
    r.p("对每个窗口的每个轴去均值，加 Hann 窗并计算单边周期图，再将三轴功率谱密度相加。频率间隔为 50/128 ≈ 0.391 Hz，最高频率为 25 Hz。直流分量不计入频带功率占比。")
    r.image("03","图 3   各频点在训练窗口中的功率谱密度中位数。纵轴为对数刻度，虚线对应静态活动。")
    r.p("步行、上楼和下楼的加速度主频中位数分别为 1.56、1.56 和 1.95 Hz。0 至 3 Hz 频带的功率占比中位数分别为 59.55%、77.36% 和 68.48%。静态窗口功率很低，低频峰不宜解释为步频。")
    r.image("04","图 4   训练集内八个代表特征的类别均值。数值为标准分数，蓝色为正，橙色为负。")
    r.p("下楼时，加速度模长频谱四分位距的均值高于训练集总体均值 1.68 个标准差。躺卧时，重力 X 均值低于总体均值 2.00 个标准差。这些特征分别体现运动波动和手机姿态。")

    r.page("特征关系","如何筛选互补特征")
    r.p("训练集的 561 列特征有 157,080 对不同组合，其中 2,281 对的 Pearson 相关系数绝对值达到 0.95。加速度与角速度之间也有 224 对达到该阈值，两种传感器对同一动作的响应存在重叠。")
    r.image("05","图 5   训练集 Pearson 相关系数。列 A 至 H 与左侧行名一一对应。")
    r.p("例如，身体加速度变化率模长的时域熵与角速度变化率模长的频域熵之间 r = 0.982。按单因素方差分析的 F 值降序遍历特征，若候选列与任何已保留列的 |r| ≥ 0.95，就跳过该列。训练集最终保留 287 列，最大 |r| 为 0.9497。")
    r.image("06","图 6   随机森林中按不纯度下降量计算的重要性，展示排名前八的特征。")
    r.p("F 值最高的是 X 轴加速度变化率的频域熵，第二位为 X 轴重力均值。随机森林更常使用重力和方向特征分裂节点。相关列会分摊或替代彼此的重要性，单列排名需要结合整组特征的对照实验解读。")

    r.page("特征压缩","保留多少维可以维持识别效果")
    r.p("PCA 在标准化后的训练特征上拟合，不使用活动标签。第一和第二主成分分别解释 50.78% 和 6.58% 的方差。二维投影中，动态与静态活动大体分开，步行和楼梯活动仍然有重叠。")
    r.image("07","图 7   训练集累计解释方差与前两个主成分投影。散点颜色仅用于标示真实类别。")
    r.h("表 2   特征筛选与 PCA 对照，固定使用 RBF SVM")
    scoretable(r,a,["rbf","top50","corr50","corr100","corr","pca90","pca95","pca99"],
               ["相关性去冗余","PCA 95%"])
    r.note("各分数的单位为 %。验证 F1 是五折宏 F1 的算术平均，其后四列均为官方测试结果。后面三项按类别宏平均。维数指在完整训练集上拟合后的维数，各折单独计算。")
    r.p("直接取 F 值前 50 列的准确率为 90.06%，去冗余后再取前 50 列为 91.31%。保留全部 287 个去冗余特征时，准确率达到 95.96%，但相对原始特征的增幅仅 0.48 个百分点，配对区间包含零。")
    r.p("PCA 保留 95% 方差时只需 102 维，维数减少 81.82%，测试准确率较 561 维降低 1.36 个百分点。PCA 仍需先计算原始特征，若希望省去部分特征提取步骤，可优先考虑选取原始列。")

    r.page("模型评估","跨受试者验证与独立测试")
    r.p("在 21 名训练受试者中按编号进行 GroupKFold 五折验证，每人只进入一个验证折。每折重新估计标准化参数、筛选特征并拟合 PCA。先按全特征分类器的五折平均宏 F1 选模，再在完整训练集重训，并统一评估 9 名留出受试者。")
    r.h("表 3   全特征分类器在验证与测试中的表现")
    row=[]
    for k in ["dummy","knn","forest","rbf","linear","logit"]:
        v=m.loc[k]
        row.append([v["name"],f"{pct(v.cv_f1_macro)} ± {pct(v.sd_f1_macro)}",pct(v.accuracy),
                    pct(v.precision_macro),pct(v.recall_macro),pct(v.f1_macro)])
    r.table(["模型","验证宏 F1","准确率","宏精确率","宏召回率","宏 F1"],row,
            [105,105,70,78,78,61],["逻辑回归"],rowh=22)
    r.note("单位为 %。验证列给出五折均值与样本标准差，后四列为测试结果。多数类基线始终预测训练集内最常见的活动。各类别先单独计算精确率、召回率和 F1，再对六类等权平均，分母为零时记 0。")
    r.image("08","图 8   五个分类器的逐类测试 F1（%）。每个单元格均由该活动的精确率和召回率计算。")
    r.p("逻辑回归的验证宏 F1 为 93.40%，在五个分类器中最高。线性 SVM 的测试准确率最高，较逻辑回归高 0.61 个百分点，配对 95% 区间为 [-0.17, 1.45] 个百分点。当前样本不足以认定两者在新受试者上有稳定的优劣关系。")
    r.p("线性 SVM 识别三种动态活动的 F1 都超过 96%。坐姿与站立上，RBF SVM 的 F1 分别为 92.83% 和 94.06%，在本组分类器中最高。K 近邻在下楼和坐姿上的 F1 均低于 85%。")

    r.page("传感器贡献","加入第二个传感器能改善哪些判断")
    r.p("固定 RBF SVM 的 C = 10，gamma 按各输入的维数与方差自动缩放。单传感器时频组均排除 7 列角度，其中 5 列只依赖加速度，另外 2 列同时使用角速度与重力。双传感器时频组由 343 列加速度与 211 列角速度特征拼接。")
    r.h("表 4   传感器与特征域消融实验（%）")
    scoretable(r,a,["acc_t","acc_f","gyro_t","gyro_f","acc","gyro","time","freq","both","acc_angle","angle","rbf"],
               ["双传感器·时域","双传感器·时频"])
    r.image("09","图 9   加入特征后的准确率变化与配对 95% 区间。前两项均使用时频特征，不含角度。",.91)
    r.p("加速度时频组加入角速度后，准确率提高 4.21 个百分点，区间为 [2.02, 6.51]。坐姿召回率从 80.65% 升至 89.82%，站立从 88.53% 升至 96.80%，但步行从 98.79% 降至 97.58%。")
    r.p("双传感器时域组加入频域后，准确率变化为 -0.10 个百分点，区间为 [-0.89, 0.57]。在时频组上再加入角度也没有明显改善。各组特征数量不同，这些结果描述当前建模流程下的增量价值。")

    r.page("误差分析","坐姿更容易被判断为站立")
    r.image("10","图 10   官方测试集混淆矩阵。横轴为预测类别，数字为窗口数，颜色按行归一化，中点表示零。")
    r.h("表 5   验证选出模型的逐类测试结果")
    cl=df("test_classes").query('key=="logit"')
    r.table(["真实活动","窗口数","精确率 (%)","召回率 (%)","F1 (%)","错误数"],
            [[v["name"],v.support,pct(v.precision),pct(v.recall),pct(v.f1),
              round(v.support*(1-v.recall))] for _,v in cl.iterrows()],
            [86,73,96,96,73,73],["坐姿","站立"],rowh=22)
    r.p("逻辑回归正确分类 2,816 个窗口，错误 131 个。坐姿误判为站立 58 次，反向 13 次，合计占全部错误的 54.20%。该方向差异使坐姿召回率降到 87.58%，同时使站立精确率降到 89.02%。")
    r.p("上楼被判为步行 23 次，下楼被判为上楼 18 次。线性 SVM 将前一种错误减少到 16 次，将后一种减少到 15 次，但坐姿与站立的双向错误仍有 71 次。更换这两个线性分类器未解决主要的姿态混淆。")
    r.note("全部 24 组配置的测试混淆矩阵见 test_confusion.csv，逐类指标见 test_classes.csv。测试预测保留原 CSV 中从 1 开始的样本行号，不计标题行。")

    r.page("个体差异","总体准确率掩盖了哪些差异")
    r.image("11","图 11   左图为各测试受试者的准确率，右图为训练集三种姿态的重力特征，箱线图省略离群点。")
    r.p("逻辑回归在 9 名测试受试者上的准确率从 86.39% 到 99.48%。编号 10 的受试者有 40 个误判，其中 19 个是坐姿判成站立，13 个是上楼判成步行。编号 10 与 12 两人合计贡献了 58 次坐姿误判为站立中的 33 次。")
    r.p("训练集中，坐姿与站立的重力 X 均值中位数分别为 0.926 和 0.953，四分位区间有重叠。躺卧的中位数为 -0.358，方向差异更明显。这与躺卧较易识别的结果一致。仅从这些窗口无法确认个体差异来自手机佩戴角度还是动作习惯。")
    r.h("不确定性与适用范围")
    r.p("相邻窗口共享一半采样点。为保留同一个人内部的相关性，以受试者为抽样单位，从 9 人中有放回抽取 9 人，合并所抽人员的全部混淆计数，重复 5,000 次。所有方案共用每轮抽样结果，采用 2.5% 和 97.5% 分位点作为区间端点。")
    r.p("逻辑回归测试准确率的 95% 区间为 [92.90%, 97.75%]，宏 F1 的区间为 [92.90%, 97.72%]。区间只反映这批测试人员的抽样波动。样本仅覆盖腰部佩戴和六种规定活动，不能据此推断其他佩戴位置或自由活动场景的表现。")
    r.h("结论与改进方向")
    r.p("双传感器时域特征已经能获得较高准确率。若重点是区分坐姿与站立，可在新的分组验证中检验重力方向的变化、短时姿态转换和跨窗口上下文，并用新受试者评估。")

    r.page("复现实验","运行顺序、参数与数据来源")
    r.h("实验环境与参数")
    r.p("Python 3.11，NumPy 1.26.4，pandas 2.0.3，SciPy 1.15.3，scikit-learn 1.7.1。伪随机种子为 2026。所有模型均使用数据集给出的训练与测试划分，未将受试者编号作为输入。")
    r.table(["分类器或步骤","参数与处理"],[
        ["K 近邻","7 个邻居，欧氏距离，距离倒数加权"],
        ["逻辑回归","L2 惩罚，C = 1，LBFGS，最多 3,000 次迭代"],
        ["随机森林","300 棵树，每次分裂抽取特征数为总维数的平方根取整"],
        ["线性 SVM","线性核，C = 0.1"],
        ["RBF SVM","高斯核，C = 10，gamma = scale"],
        ["方差分析与筛选","按 F 值降序选择，相关系数绝对值阈值 0.95"],
        ["主成分分析","完整奇异值分解，不白化，分别保留 90%、95%、99% 方差"]],
        [120,377],rowh=22,sz=9.5)
    r.h("工程与复核")
    r.p("在项目根目录执行下列命令。实验共 24 组不同配置，其中全特征 RBF SVM 是分类器比较和特征消融共用的对照。输出包括每折预测、每类指标、每人误差、配对区间、全部混淆矩阵和五个已拟合模型。")
    r.code("python -m pip install -r requirements.txt\npython run_all.py --jobs 3")
    r.p("verify.py 从预测重新计算五折及独立测试结果，并重新加载每个分类器核对测试预测。核心代码见附录，完整实现、数据包校验值与运行说明随项目提供。")
    r.h("数据与文献")
    r.note("[1] Reyes-Ortiz J, Anguita D, Ghio A, Oneto L, Parra X. Human Activity Recognition Using Smartphones [DS]. UCI Machine Learning Repository, 2013. DOI 10.24432/C54S4K. 数据包内 README.txt 与 features_info.txt 提供采集、单位及特征定义。")
    r.note("[2] UCI Machine Learning. Human Activity Recognition with Smartphones [DS]. Kaggle. https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones")
    r.note("[3] Anguita D, Ghio A, Oneto L, Parra X, Reyes-Ortiz J L. A Public Domain Dataset for Human Activity Recognition Using Smartphones [C]. ESANN, 2013.")

    r.page("附录 A","核心代码节选")
    r.p("下列代码取自 experiment.py。训练折与验证折按人员分开，特征筛选与主成分变换均使用当前训练折估计参数。")
    r.h("A.1   分组与标准化")
    run_src=inspect.getsource(experiment.run)
    fit_src=inspect.getsource(experiment.fit_fold)
    r.code(next(s.strip() for s in run_src.splitlines() if "GroupKFold(" in s)
           +"\n\n"+"\n".join(fit_src.splitlines()[:6]))
    r.h("A.2   按类别区分度排序并过滤相关列")
    select_src=inspect.getsource(experiment.select)
    r.code("\n".join(s for s in select_src.splitlines() if '"""' not in s))
    r.h("A.3   PCA 对照与指标计算")
    r.code(fit_src[fit_src.index("    pca = PCA"):fit_src.index("    if is_test:\n        feature_analysis")]
           +"\n"+inspect.getsource(experiment.metrics))
    r.h("A.4   训练全特征分类器并选出验证宏 F1 最高者")
    model_loop=fit_src[fit_src.index("    for key, model in models().items()"):fit_src.index("        if is_test and key")]
    r.code(model_loop+"\n"+next(s.strip() for s in run_src.splitlines() if "best = summary" in s))
    r.note("节选依赖工程中的导入、常量和比较函数。完整可执行入口为 run_all.py，独立检查入口为 verify.py。")
    r.finish()


if __name__=="__main__":
    main()
