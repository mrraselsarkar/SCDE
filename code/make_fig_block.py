"""Fig. 2 of the SCDE paper: block diagram of the proposed method, redrawn as a vector PDF.

Replaces the raster fig_block_diagram.png (no source script existed). Drawn at the printed
width of Elsevier cas-dc (6.84 in) with one 9 pt serif text size, black text, blue embedding
path, dark red context path, black score path and dashed calibration parts. The context
box shows four covariates that the paper uses (Table 2): draft, speed over ground, wind
speed and wave height. CPU only (plotting, gpu-compute rule 3).

Output: ../manuscript/fig/fig_block_diagram.pdf (+ .png preview)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as ps  # noqa: E402

ps.apply(9.0)
plt.rcParams["axes.grid"] = False

W, H = ps.TEXT_WIDTH["elsevier"], 3.72
BLUE, DRED, GRAYDOT = "#1f77b4", "#8b0000", "#6e6e6e"
LW = 1.0

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")


def box(x0, y0, x1, y1, fc="white", lw=0.9, ls="-", ec="black", r=0.04, z=1):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(p, q, color="black", lw=LW, ls="-"):
    ax.annotate("", xy=q, xytext=p, zorder=3,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=8,
                                shrinkA=0, shrinkB=0))


def line(xs, ys, color="black", lw=LW, ls="-"):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=2)


def text(x, y, s, ha="center", va="center", **kw):
    ax.text(x, y, s, ha=ha, va=va, color="black", zorder=5, **kw)


# ------------------------------------------------------------------ legend (top row)
ly = 3.56
items = [(BLUE, "-", "Embedding Signal"), (DRED, "-", "Context Signal"),
         ("black", "-", "Score Path"), ("black", (0, (3, 2)), "Calibration")]
lx = 0.55
for col, ls, lab in items:
    line([lx, lx + 0.32], [ly, ly], color=col, lw=1.6, ls=ls)
    text(lx + 0.40, ly, lab, ha="left")
    lx += 1.62

# ------------------------------------------------------------------ vessel machinery channels
vx0, vx1, vy0, vy1 = 0.05, 1.07, 2.30, 3.28
box(vx0, vy0, vx1, vy1, fc="#f2f6fb")
cx = (vx0 + vx1) / 2
hull = Polygon([[cx - 0.36, 2.98], [cx + 0.36, 2.98], [cx + 0.27, 2.86], [cx - 0.27, 2.86]],
               closed=True, fc="#3d5a73", ec="black", lw=0.6, zorder=3)
ax.add_patch(hull)
ax.add_patch(Rectangle((cx - 0.30, 2.98), 0.13, 0.12, fc="white", ec="black", lw=0.5, zorder=3))
ax.add_patch(Rectangle((cx - 0.26, 3.10), 0.05, 0.05, fc=DRED, ec="black", lw=0.4, zorder=3))
for i, c in enumerate(["#e6a15c", "#7fbf7f", "#c9a0d6", "#7fa7d9"]):
    ax.add_patch(Rectangle((cx - 0.14 + i * 0.105, 2.98), 0.1, 0.07, fc=c, ec="black", lw=0.4, zorder=3))
t = np.linspace(cx - 0.40, cx + 0.40, 60)
line(t, 2.82 + 0.015 * np.sin((t - cx) * 28), color="#7fa7d9", lw=0.8)
text(cx, 2.53, "Vessel Machinery\nChannels $X_t$", linespacing=1.15)

# ------------------------------------------------------------------ frozen encoder
ex0, ex1 = 1.30, 2.12
box(ex0, vy0, ex1, vy1, fc="#eaf2ea")
rng = np.random.default_rng(3)
pts = np.c_[rng.uniform(ex0 + 0.18, ex1 - 0.18, 9), rng.uniform(2.92, 3.14, 9)]
ax.scatter(pts[:, 0], pts[:, 1], s=6, color=BLUE, zorder=4, linewidths=0)
text((ex0 + ex1) / 2, 2.58, "Frozen\nEncoder $\\Phi$", linespacing=1.15)
arrow((vx1, 2.79), (ex0, 2.79))

# ------------------------------------------------------------------ scoring views
bx0, bx1, bh, gap = 2.52, 4.30, 0.52, 0.10
tops = [3.28 - i * (bh + gap) for i in range(4)]
centers = [t_ - bh / 2 for t_ in tops]
labels = ["Conditional Density\n$-\\log p_K(z_t\\,|\\,c_t)$", "Conditional\nReconstruction (Gated)",
          "kNN Geometry", "OCSVM Boundary"]
for i, (t_, lab) in enumerate(zip(tops, labels)):
    if i == 0:
        box(bx0, t_ - bh, bx1, t_, fc="#dceaf7", lw=1.6)
    else:
        box(bx0, t_ - bh, bx1, t_)
    text(bx0 + 0.46 + (bx1 - bx0 - 0.46) / 2, t_ - bh / 2, lab, linespacing=1.15)

ix = bx0 + 0.24  # icon centre x
# density icon: two ellipses with points
c0 = centers[0]
for ang, w_, h_ in [(20, 0.36, 0.17), (-15, 0.28, 0.13)]:
    ax.add_patch(Ellipse((ix, c0), w_, h_, angle=ang, fc="none", ec=BLUE, lw=0.9, zorder=4))
ax.scatter(ix + np.array([-0.08, -0.02, 0.05, 0.09, 0.0, 0.06]),
           c0 + np.array([-0.02, 0.03, 0.01, -0.03, -0.04, 0.05]), s=5, color=GRAYDOT, zorder=5, linewidths=0)
# reconstruction icon: bow tie with a code node
c1 = centers[1]
ax.add_patch(Polygon([[ix - 0.20, c1 + 0.11], [ix - 0.05, c1 + 0.04], [ix - 0.05, c1 - 0.04], [ix - 0.20, c1 - 0.11]],
                     fc="#cddff2", ec="black", lw=0.6, zorder=4))
ax.add_patch(Polygon([[ix + 0.20, c1 + 0.11], [ix + 0.05, c1 + 0.04], [ix + 0.05, c1 - 0.04], [ix + 0.20, c1 - 0.11]],
                     fc="#cddff2", ec="black", lw=0.6, zorder=4))
ax.add_patch(Circle((ix, c1), 0.035, fc=DRED, ec="black", lw=0.5, zorder=5))
# kNN icon: test point with lines to its nearest neighbours
c2 = centers[2]
nb = np.array([[-0.16, -0.05], [-0.10, 0.07], [0.02, -0.09], [-0.05, -0.01], [0.10, -0.06]])
q = np.array([0.13, 0.08])
for k in (1, 3, 4):
    line([ix + q[0], ix + nb[k, 0]], [c2 + q[1], c2 + nb[k, 1]], color="#d62728", lw=0.6)
ax.scatter(ix + nb[:, 0], c2 + nb[:, 1], s=5, color=GRAYDOT, zorder=5, linewidths=0)
ax.scatter([ix + q[0]], [c2 + q[1]], s=22, marker="*", color="#d62728", zorder=5, linewidths=0)
# OCSVM icon: boundary around points with one outlier
c3 = centers[3]
th = np.linspace(0, 2 * np.pi, 80)
rad = 0.11 + 0.025 * np.sin(3 * th) + 0.015 * np.cos(2 * th)
line(ix - 0.03 + 1.45 * rad * np.cos(th), c3 + rad * np.sin(th), color=BLUE, lw=0.9)
ax.scatter(ix + np.array([-0.10, -0.04, 0.02, -0.06, 0.05]), c3 + np.array([0.0, 0.04, -0.03, -0.05, 0.03]),
           s=5, color=GRAYDOT, zorder=5, linewidths=0)
ax.scatter([ix + 0.20], [c3 + 0.09], s=8, color="#d62728", zorder=5, linewidths=0)

# embedding bus (blue) into all four views
bus_b = 2.27
line([ex1, bus_b], [2.79, 2.79], color=BLUE)
line([bus_b, bus_b], [centers[3] + 0.09, centers[0] + 0.09], color=BLUE)
for c in centers:
    arrow((bus_b, c + 0.09), (bx0, c + 0.09), color=BLUE)

# ------------------------------------------------------------------ context box (bottom)
cy0, cy1 = 0.05, 0.66
box(0.05, cy0, 6.32, cy1, ec=DRED, lw=1.1)
text(3.18, 0.53, "Sea State and Operating Context $c_t$")
cov = ["Draft", "Speed Over Ground", "Wind Speed", "Wave Height"]
cw, cg, cx0 = 1.38, 0.155, 0.17
for i, lab in enumerate(cov):
    x0 = cx0 + i * (cw + cg)
    box(x0, 0.12, x0 + cw, 0.40, ec=DRED, lw=0.8)
    text(x0 + cw / 2, 0.26, lab)

# logger to context (dark red), context bus into the two conditional views
line([0.30, 0.30], [vy0, cy1 + 0.08], color=DRED)
arrow((0.30, cy1 + 0.08), (0.30, cy1), color=DRED)
bus_r = 2.40
line([bus_r, bus_r], [cy1, centers[0] - 0.09], color=DRED)
for c in centers[:2]:
    arrow((bus_r, c - 0.09), (bx0, c - 0.09), color=DRED)

# ------------------------------------------------------------------ normalization bar
nx0, nx1 = 4.42, 4.68
box(nx0, centers[3] - bh / 2, nx1, 3.28, fc="#f0f0f0", ec="#707070")
text((nx0 + nx1) / 2, (centers[3] - bh / 2 + 3.28) / 2, "Robust Normalization $(s_h-m_h)/q_h$", rotation=90)
for c in centers:
    line([bx1, nx0], [c, c])

# ------------------------------------------------------------------ fusion node and decision
sx, sy, sr = 5.05, centers[1] - (bh + gap) / 2, 0.17
ax.add_patch(Circle((sx, sy), sr, fc="#f4ecf7", ec="black", lw=1.0, zorder=4))
text(sx, sy, "$\\Sigma$", fontsize=9)
for c in centers:
    d = np.array([sx - nx1, sy - c])
    end = np.array([sx, sy]) - sr * d / np.linalg.norm(d)
    arrow((nx1, c), tuple(end))

dx, dy, dw, dh = 5.75, sy, 0.38, 0.27
ax.add_patch(Polygon([[dx - dw, dy], [dx, dy + dh], [dx + dw, dy], [dx, dy - dh]], fc="#fdf9e6", ec="black", lw=1.0, zorder=4))
text(dx, dy, "$s_t>\\tau_{g(c_t)}$")
arrow((sx + sr, sy), (dx - dw, dy))
text(dx + dw + 0.07, dy, "No:\nHealthy", ha="left", linespacing=1.15)

# alarm box above the decision
ay0, ay1 = 2.74, 3.28
box(dx - 0.42, ay0, dx + 0.42, ay1, fc="#f9e1e1")
ax.add_patch(Polygon([[dx - 0.30, ay0 + 0.13], [dx - 0.12, ay0 + 0.13], [dx - 0.21, ay0 + 0.40]],
                     fc="#e8463a", ec="black", lw=0.6, zorder=4))
text(dx - 0.21, ay0 + 0.215, "!", fontsize=9, fontweight="bold")
text(dx + 0.12, (ay0 + ay1) / 2, "Alarm")
arrow((dx, dy + dh), (dx, ay0))
text(dx + 0.06, (dy + dh + ay0) / 2, "Yes", ha="left")

# per-regime threshold (calibration) below the decision
tx0, tx1, ty0, ty1 = dx - 0.58, dx + 0.58, 0.86, 1.48
box(tx0, ty0, tx1, ty1, ls=(0, (3, 2)))
text(dx, (ty0 + ty1) / 2, "Per-Regime\nThreshold $\\tau_g$\n($k$-Means Regimes)", linespacing=1.15)
arrow((dx, ty1), (dx, dy - dh), ls=(0, (3, 2)))
arrow((dx, cy1), (dx, ty0), color=DRED)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manuscript", "fig", "fig_block_diagram")
fig.savefig(out + ".pdf")  # exact canvas of 6.84 in, so the PDF fits \textwidth at natural size
fig.savefig(out + ".png", dpi=300)
plt.close(fig)
print("saved", os.path.normpath(out) + ".pdf")
