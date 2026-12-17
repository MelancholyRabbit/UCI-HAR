"""获取原始压缩包和开源中文字体，校验 SHA-256，并为图表生成静态字体。"""
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

from har_data import ROOT, KAGGLE_HASH

ASSETS = ROOT/"assets"
FONT = ASSETS/"NotoSansSC-Regular.ttf"
FILES = {
    "data/kaggle.zip": (
        "https://www.kaggle.com/api/v1/datasets/download/uciml/human-activity-recognition-with-smartphones",
        KAGGLE_HASH),
    "data/uci.zip": (
        "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
        "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"),
    "assets/NotoSansSC.ttf": (
        "https://raw.githubusercontent.com/google/fonts/main/ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf",
        "a3041811a78c361b1de50f953c805e0244951c21c5bd412f7232ef0d899af0da"),
    "assets/OFL.txt": (
        "https://raw.githubusercontent.com/google/fonts/main/ofl/notosanssc/OFL.txt",
        "1c05c68c34f9708415aada51f17e1b0092d2cea709bf4a94cd38114f9e73d7d9"),
}


def main():
    for name, (url, digest) in FILES.items():
        path = ROOT/name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            print("Downloading", name, flush=True)
            partial = Path(str(path)+".part")
            with urlopen(url, timeout=120) as src, partial.open("wb") as dest:
                copyfileobj(src, dest)
            if sha256(partial.read_bytes()).hexdigest() != digest:
                raise ValueError(f"{url} 下载内容与本次实验版本不符，请检查 {partial}")
            partial.replace(path)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} 校验失败，请检查文件版本。")
        print("OK", name, flush=True)
    if not FONT.exists():
        from fontTools.ttLib import TTFont
        from fontTools.varLib.instancer import instantiateVariableFont
        font = TTFont(ASSETS/"NotoSansSC.ttf")
        instantiateVariableFont(font, {"wght": 450}, inplace=True)
        font.save(FONT)


if __name__ == "__main__":
    main()
