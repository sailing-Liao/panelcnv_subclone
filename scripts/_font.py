"""统一字体设置：DejaVu（拉丁/数字/希腊字母）+ Droid Sans Fallback（中文），逐字回退"""
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt

_CJK="/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"

def setup():
    font_manager.fontManager.addfont(_CJK)
    plt.rcParams["font.family"]=["DejaVu Sans","Droid Sans Fallback"]
    plt.rcParams["axes.unicode_minus"]=False
    plt.rcParams["font.size"]=9
    plt.rcParams["axes.linewidth"]=0.8
    plt.rcParams["savefig.bbox"]="tight"
    return plt
