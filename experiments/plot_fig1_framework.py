#!/usr/bin/env python3
"""Draw the safety conditions, cut index and pricing path for one Horn rule.

The three columns are the final index of Figure 2. The quality comparison
uses workload closures and does not depend on these columns.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = (ROOT / "PAPER-EN" / "figures") if (ROOT / "PAPER-EN").is_dir() else (ROOT / "figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = FIG_DIR / "fig1_framework.pdf"
OUT_PNG = FIG_DIR / "fig1_framework.png"

W, H = 1600.0, 444.0
PAGE_W_IN = 7.15
PAGE_H_IN = PAGE_W_IN * (H / W)
PT = 0.32175

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _box(ax, x, y, w, h, fc, ec="none", lw=0.8, ls="-", rx=10.0, zorder=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rx}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw * PT * 1.45,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _ell(ax, cx, cy, rx, ry, fc, ec="none", lw=1.2, ls="-", zorder=3, alpha=1.0):
    e = Ellipse(
        (cx, cy),
        2.0 * rx,
        2.0 * ry,
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw * PT * 1.45,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(e)
    return e


def _circ(ax, cx, cy, r, fc, ec="none", lw=1.5, ls="-", zorder=4, alpha=1.0):
    c = Circle(
        (cx, cy),
        r,
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw * PT * 1.45,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(c)
    return c


def _txt(ax, x, y, s, sz=13.0, color="#334155", bold=False, italic=False, ha="left", va="center", family=None, zorder=8):
    kw = dict(
        fontsize=sz * PT,
        color=color,
        fontweight="bold" if bold else "normal",
        fontstyle="italic" if italic else "normal",
        ha=ha,
        va=va,
        zorder=zorder,
    )
    if family:
        kw["fontfamily"] = family
    ax.text(x, y, s, **kw)


def _line(ax, x0, y0, x1, y1, color="#334155", lw=1.35, ls="-", zorder=3):
    ax.plot([x0, x1], [y0, y1], color=color, linewidth=lw * PT * 1.45, linestyle=ls, zorder=zorder)


def _arr(ax, x0, y0, x1, y1, color="#475569", lw=1.3, ls="-", ms=4.6, hl=0.32, hw=0.18, rad=0.0, zorder=7):
    a = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        mutation_scale=ms,
        color=color,
        linewidth=lw * PT * 1.45,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(a)


INK, SLATE, RULE = "#0F172A", "#334155", "#C9D5E1"
TEAL, FOREST, LIGHT = "#0F766E", "#115E59", "#E2F9F3"
BLUE, SEA, SKY = "#0369A1", "#075985", "#BAE6FD"
AMBER, EARTH, SUN = "#B45309", "#92400E", "#FDE68A"
RED, ROSE = "#B91C1C", "#DC2626"
OCHRE_STYLE = ("#FEF3C7", AMBER, EARTH)
BLUE_STYLE = ("#E0F2FE", "#0284C7", SEA)
GREEN_STYLE = (TEAL, FOREST, "#FFFFFF")
GRAY_STYLE = ("#F1F5F9", "#64748B", SLATE)
PAPER_STYLE = ("#FFFFFF", "#64748B", SLATE)
FACTS = {
    1: (r"$e_1$", SUN, AMBER, "#78350F"),
    2: (r"$e_2$", SKY, "#0284C7", SEA),
    3: (r"$f^*$", TEAL, FOREST, "white"),
}
# H1 from ConeCut, H2 from SepCut and H3 from OrderCut.
CUTS = ({2, 3}, {1, 3}, {1})
ROWS = {i: tuple(int(i in h) for h in CUTS) for i in FACTS}
POOL = tuple(a | b for a, b in zip(ROWS[1], ROWS[2]))
WEIGHTS = (2, 2, 0)


def signature(bits):
    return "".join(map(str, bits))


def premium(bits):
    return 2 if all(a <= b for a, b in zip(ROWS[3], bits)) else 0


def price(bits):
    return sum(w * b for w, b in zip(WEIGHTS, bits)) + premium(bits)


assert [signature(ROWS[i]) for i in FACTS] == ["011", "100", "110"]
assert signature(POOL) == "111"
assert [price(ROWS[i]) for i in FACTS] == [2, 2, 6]
assert price(POOL) == 6 and premium(POOL) == 2


def draw(ax):
    def t(x, y, s, size=21, color=SLATE, weight=False, ha="center", **kw):
        _txt(ax, x, y, s, size, color, weight, ha=ha, **kw)

    def fact(x, y, i, r=20):
        s, fc, ec, tc = FACTS[i]
        _circ(ax, x, y, r, fc, ec, 1.7, zorder=5)
        t(x, y, s, 23, tc)

    def oval(x, y, rx, ry, s, style, size=19, weight=False):
        fc, ec, tc = style
        _ell(ax, x, y, rx, ry, fc, ec, lw=1.4, zorder=5)
        t(x, y+.3, s, size, tc, weight)

    def bits(left, y, i, cell=40, height=29):
        for j, b in enumerate(POOL if i == 4 else ROWS[i]):
            x = left+cell*j
            bg, edge, fg = {
                1: ("#FEF3C7", AMBER, EARTH),
                2: ("#BAE6FD", BLUE, SEA),
                3: ("#99EACD", "#047857", "#064E3B"),
                4: ("#E2E8F0", "#64748B", INK),
            }[i] if b else ("#F1F5F9", "#B5C3D2", "#586B81")
            ax.add_patch(Rectangle((x+1.3, y-height/2), cell-2.6, height,
                                   facecolor=bg, edgecolor=edge, linewidth=.46, zorder=4))
            t(x+cell/2, y+.3, str(b), 18.4, fg, bool(b), family="monospace")

    # Keep the three numbered stages, dash-dot frames and connecting arrows.
    for x,w,head in [(6,458,"1   Pricing under deduction"),
                     (503,520,"2   Offline index construction"),
                     (1062,532,"3   Certification and quoting")]:
        t(x+w/2, 19, head, 26, INK, True)
        _box(ax, x, 42, w, 395, "#FCFDFE", "#94A3B8", lw=1.42, ls="-.", rx=15, zorder=1)
    for x in [483.5, 1042.5]:
        _arr(ax, x-18, 237, x+18, 237, color="#475569", lw=1.65, ms=7.2)

    # 1. Same closure after materialization, and the price ceiling if both premises sell.
    _box(ax,20,56,430,173,"#F8FAFC","#DCE6EF",lw=1.05,rx=10)
    t(140,103,"Holding  $2",21.5,EARTH,False,"right")
    t(140,185,"Pact  $2",21.5,BLUE,False,"right")
    _line(ax,169,103,238,144,SLATE,1.55)
    _line(ax,169,185,238,144,SLATE,1.55)
    fact(169,103,1)
    fact(169,185,2)
    _box(ax,221,127,35,34,"white",SLATE,lw=1.5,rx=6,zorder=4)
    t(238.5,144,r"$\wedge$",22,INK)
    _arr(ax,257,144,344,144,TEAL,lw=1.7,ms=6.6)
    fact(369,144,3,22)
    _circ(ax,260,84,16,"#FEE2E2",ROSE,1.4,"--")
    t(260,84,r"$f^*$",20,RED)
    _arr(ax,350,130,276,88,RED,lw=1.35,ls="--",rad=.19,ms=6.0)
    t(356,82,"Stored copy",19,RED,True)
    t(364,184,"Control  $10",22,TEAL,True)
    t(364,211,"Split saves $6",20,RED,True)
    # The edges below are exactly the covers of the seven closed sets.
    t(121,258,"7 closed sets",21,INK,True)
    sets = [
        (121,292,52, r"$\{e_1,e_2,f^*\}$", GREEN_STYLE),
        (72,332,40, r"$\{e_1,f^*\}$", GRAY_STYLE),
        (170,332,40, r"$\{e_2,f^*\}$", GRAY_STYLE),
        (47,372,25, r"$\{e_1\}$", OCHRE_STYLE),
        (121,372,25, r"$\{f^*\}$", GRAY_STYLE),
        (195,372,25, r"$\{e_2\}$", BLUE_STYLE),
        (121,411,21, r"$\emptyset$", PAPER_STYLE),
    ]
    for i,j in [(0,1),(0,2),(1,3),(1,4),(2,4),(2,5),(3,6),(4,6),(5,6)]:
        _line(ax,*sets[i][:2],*sets[j][:2],"#64748B",1.24)
    for x,y,rx,lab,style in sets:
        oval(x,y,rx,14.2,lab,style,18.5)
    _line(ax,230,249,230,417,RULE,1.05)
    t(347,258,"Storage invariance",21,TEAL,True)
    t(347,287,"Same closure, same price",19.3)
    _line(ax,248,310,446,310,RULE,1.05)
    t(347,334,"One split allowance",21,TEAL,True)
    t(347,368,r"$p(f^*)\leq p(e_1)+p(e_2)+\varepsilon$",19.8,SLATE)
    t(347,404,r"At $\varepsilon=\$2$,  $p(f^*)\leq \$6$",20.7,FOREST,True)

    # 2. One backward cone. Distinguish the kept world from its complement.
    _ell(ax,763,146,243,91,LIGHT,TEAL,1.9)
    t(763,78,r"ConeCut for $f^*$",22.2,TEAL,True)
    _ell(ax,639,144,62,41,"#FEF9C3","#D97706",1.35,"--",zorder=4)
    fact(639,130,1,18.5)
    t(639,166,r"$M=\{e_1\}$",19.4,EARTH)
    _line(ax,719,102,719,186,ROSE,1.45,":",zorder=5)
    _box(ax,739,103,202,81,"#CCFBF1","#0D9488",1.2,"--",13,zorder=4)
    fact(791,130,2,18.5)
    fact(889,130,3,18.5)
    t(840,165,r"Cut $H_1=\{e_2,f^*\}$",20,FOREST,True)
    t(763,208,r"Keep $e_1$ and block all proofs of $f^*$",20.4,FOREST)
    _line(ax,754,254,754,417,RULE,1.05)
    t(631,273,"SepCut",22.7,BLUE,True)
    t(631,303,r"Add $H_2=\{e_1,f^*\}$",21.5)
    _line(ax,541,334,721,334,RULE,1.05)
    t(631,362,"OrderCut",22.7,TEAL,True)
    t(631,394,r"Add $H_3=\{e_1\}$",21.5)
    t(890,263,"Fact signatures",21.8,INK,True)
    for j in range(len(CUTS)):
        t(850+j*55,296,rf"$H_{j+1}$",20.4,SLATE)
    for i,y in enumerate([327,361,395],1):
        t(791,y,FACTS[i][0],22.5,[EARTH,SEA,FOREST][i-1])
        bits(822.5,y,i,55,29)

    # 3. The coverage order on these five signatures is specific to this example.
    t(1193,72,"Offline premium fit",21.7,TEAL,True)
    _line(ax,1326,61,1326,234,RULE,1.12)
    for a,b,c,d in [(1149,205,1130,174), (1203,212,1244,200),
                    (1260,177,1260,137), (1130,139,1149,114),
                    (1226,117,1192,110)]:
        _arr(ax,a,b,c,d,"#478F87",lw=1.36,ms=6.5,zorder=4)
    for x,y,bits_,style in [(1146,106,POOL,GREEN_STYLE),
                           (1267,124,ROWS[3],GREEN_STYLE),
                           (1124,156,ROWS[1],OCHRE_STYLE),
                           (1260,190,ROWS[2],BLUE_STYLE),
                           (1156,216,(0,0,0),PAPER_STYLE)]:
        oval(x,y,46,15.7,f"{signature(bits_)}   ${premium(bits_)}",style,19.7,style==GREEN_STYLE)
    t(1460,72,"Offline quality bound",21.7,SEA,True)
    t(1460,106,"Workload closures",19.7,SLATE)
    for x,lab,style in [(1379,r"$\{e_1\}$",OCHRE_STYLE),
                        (1460,r"$\{e_2\}$",BLUE_STYLE),
                        (1541,r"$\{f^*\}$",GRAY_STYLE)]:
        oval(x,141,32,16,lab,style,20.5)
    for x in (1379,1460,1541):
        _line(ax,x,161,x,171,SEA,1.03)
    _line(ax,1379,171,1541,171,SEA,1.03)
    _arr(ax,1460,165,1460,195,SEA,lw=1.28,ms=6.2)
    t(1460,209,"Bound on best safe score",20.7,SEA)
    _line(ax,1082,247,1574,247,"#ADBDCE",1.17,"--")
    t(1328,272,"Online quote for control",22.5,INK,True)
    # Quote the target from its own bits. The two purchased premises imply
    # the target but disclose more facts, as witnessed by H3.
    t(1121,313,"Premises",20,SLATE,True)
    for x,i in [(1180,1),(1266,2),(1352,4)]:
        bits(x,313,i,20,27)
    t(1253,313,r"$\vee$",22,SLATE)
    t(1339,313,r"$=$",22,SLATE)
    t(1121,361,r"Target $f^*$",20,FOREST,True)
    bits(1180,361,3,20,27)
    _arr(ax,1246,361,1438,361,TEAL,lw=1.65,ms=6.9)
    t(1247,402,r"\$4 base   +   \$2 premium",22,FOREST,True)
    _box(ax,1443,311,135,90,TEAL,FOREST,lw=1.4,rx=10)
    t(1510.5,339,"$6",30,"white",True)
    t(1510.5,375,"Split saves $2",19.5,"#FFFFFF",True)


def main():
    fig = plt.figure(figsize=(PAGE_W_IN,PAGE_H_IN),facecolor="white")
    ax = fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.axis("off")
    draw(ax)
    fig.savefig(OUT_PDF, metadata={"Title":"CloPrice | Pricing under deduction"})
    fig.savefig(OUT_PNG,dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
