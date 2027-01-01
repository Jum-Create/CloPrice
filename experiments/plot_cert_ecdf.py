"""Recompute the four certified ECDFs from matched profiles for Fig. S1."""
from fractions import Fraction as F
import json
from plot_figures import RES_DIR, FIG_DIR, plt, np

def load(name):
    return json.loads((RES_DIR / (name + '.json')).read_text())
d = {tuple(r['task'][:2]): r for r in load('exp5_deployment')['runs'] if r['task'][2] == 'default'}
key = lambda r: (r['dataset'], r['seed'])
u = {key(r): r for r in load('exp5_rational')['runs']}
t = {key(r): r for r in load('exp5_settlement')['runs']}
assert d.keys() == u.keys() == t.keys() and len(t) == 50
res = []
for (k, r) in t.items():
    z = d[k]
    b = u[k]
    assert z['train'] == b['train'] == r['train'] and z['index'] == r['index']
    h = z['profile']
    n = h['n_train']
    v = list(map(F, z['values'][:n]))
    w = list(map(F, h['weights'][:n]))
    upper = F(*b['upper'])

    def gap(q):
        j = sum((wi * (29 * q[i] + 21 * vi) / 50 for (i, vi, wi) in zip(h['request'][:n], v, w) if q[i] <= vi)) / sum(w)
        assert 0 <= j <= upper
        return (1 - j / upper) * 100
    raw = [F(*i) for i in r['exact']]
    factor = min(v) / (min(v) + F(1, 1000000))
    res.append([*k, gap(raw), gap([i * factor for i in raw]), gap([F(i, 100) for i in r['direct']]), gap([F(i, 100) for i in r['retained']])])
(fig, ax) = plt.subplots(figsize=(3.32, 2.08))
styles = [('#7A5195', '--', '$P$  Unscaled'), ('#28649E', '-.', '$cP$  Scaled'), ('#D97706', ':', '$N_1$  Direct cents'), ('#1D5B50', '-', '$N_s$  Scaled cents')]
for (j, (color, ls, lab)) in enumerate(styles):
    x = np.sort([float(i[2 + j]) for i in res])
    ax.step(np.r_[0, x, 15], np.r_[0, np.arange(1, 51) * 2, 100], where='post', color=color, ls=ls, label=lab, lw=1.25 if j == 3 else 1.08)
ax.set_xlim(0, 14.2)
ax.set_ylim(0, 103)
ax.set_xticks(range(0, 15, 2))
ax.set_xlabel('Certified upper bound on training shortfall (%)')
ax.set_ylabel('Share of profiles (%)')
ax.grid(ls=':', alpha=0.55)
ax.legend(loc='lower right', frameon=False, fontsize=7)
for ext in ['png', 'pdf']:
    fig.savefig(FIG_DIR / ('figS1_cert_ecdf.' + ext), dpi=300, bbox_inches='tight', pad_inches=0.045)
plt.close(fig)
