"""Plot time-averaged posterior mean factor scores; no NetCDF required."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

F1, F2 = 'factor_factor_1_mean', 'factor_factor_2_mean'


def locate(root, kind):
    run = f'{kind}_triangular_5000_10000'
    candidates = sorted(p for p in root.rglob('latent_summary.csv')
                        if run in p.parts and p.parent.name.startswith('review_'))
    if not candidates:
        raise FileNotFoundError(f'No latent_summary.csv for {run} under {root}')
    return max(candidates, key=lambda p: p.parent.name)


def aggregate(path, kind):
    d = pd.read_csv(path)
    key = 'terminal_id' if kind == 'terminal' else 'node_id'
    if d.duplicated([key, 'period_month']).any():
        raise ValueError(f'Duplicate node-month rows in {path}')
    if d[[key, 'node_name', F1, F2]].isna().any().any():
        raise ValueError(f'Missing node information or factor scores in {path}')
    g = d.groupby(key)
    a = g.agg(node_name=('node_name', 'first'), factor_1=(F1, 'mean'),
              factor_2=(F2, 'mean'), n_months=(F1, 'size')).reset_index()
    if kind == 'terminal':
        def role(s):
            roles = set(s.dropna().str.lower().str.strip())
            return next(iter(roles)) if roles in ({'importer'}, {'exporter'}) else 'mixed/other'
        a['role'] = a[key].map(g['terminal_role_lag1'].agg(role))
    return a


def labels(ax, a, selected):
    # Greedy placement in display coordinates, avoiding points and prior labels.
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    points = ax.transData.transform(a[['factor_1', 'factor_2']].to_numpy())
    occupied = []
    from matplotlib.transforms import Bbox
    for _, r in selected.iterrows():
        name = r.node_name.replace(' LNG Terminal', '').replace(' LNG terminal', '')
        xy = (r.factor_1, r.factor_2)
        best = None
        for radius in (9, 18, 30, 45, 65, 90, 120):
            for angle in (0, 45, -45, 90, -90, 135, -135, 180):
                theta = np.deg2rad(angle)
                dx, dy = radius*np.cos(theta), radius*np.sin(theta)
                ha = 'left' if dx > 1 else 'right' if dx < -1 else 'center'
                ann = ax.annotate(name, xy, xytext=(dx,dy), textcoords='offset points',
                                  ha=ha, va='center', fontsize=7.5, color='#263238')
                b = ann.get_window_extent(renderer).expanded(1.05, 1.18)
                ann.remove()
                hits = sum(b.overlaps(o) for o in occupied)
                hits += np.sum((points[:,0]>=b.x0)&(points[:,0]<=b.x1)&(points[:,1]>=b.y0)&(points[:,1]<=b.y1))
                outside = not (ax.bbox.contains(b.x0,b.y0) and ax.bbox.contains(b.x1,b.y1))
                score = 1000*hits + 1000*outside + radius
                if best is None or score < best[0]: best = (score,dx,dy,ha,b)
            if best[0] < 1000: break
        _,dx,dy,ha,b = best
        occupied.append(b)
        ax.annotate(name, xy, xytext=(dx,dy), textcoords='offset points', ha=ha,
                    va='center', fontsize=7.5, color='#263238',
                    arrowprops=dict(arrowstyle='-', color='0.55', lw=.55, shrinkA=2, shrinkB=4))


def plot(a, kind, output):
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.subplots_adjust(left=.11,right=.97,bottom=.12,top=.96)
    ax.axhline(0, color='.55', ls='--', lw=.8, zorder=0)
    ax.axvline(0, color='.55', ls='--', lw=.8, zorder=0)
    if kind == 'terminal':
        for role, color, marker in [('importer','#2878B5','o'),('exporter','#D55E00','^'),('mixed/other','#777777','s')]:
            s = a[a.role == role]
            if len(s): ax.scatter(s.factor_1,s.factor_2,s=35,c=color,marker=marker,alpha=.8,label=role.capitalize(),edgecolors='white',linewidths=.4)
        ax.legend(frameon=False, loc='upper left')
        # Label axis extremes within each role, among nodes with >=20 months.
        eligible = a[a.n_months >= 20]
        idx = []
        for _, s in eligible.groupby('role'):
            for col in ['factor_1','factor_2']:
                idx.extend([s[col].idxmin(),s[col].idxmax()])
        selected = a.loc[list(dict.fromkeys(idx))]
    else:
        ax.scatter(a.factor_1,a.factor_2,s=40,c='#2878B5',edgecolors='white',linewidths=.5)
        selected = a
    ax.set_xlabel('Factor 1: time-averaged posterior mean')
    ax.set_ylabel('Factor 2: time-averaged posterior mean')
    ax.margins(x=.23,y=.16)
    ax.spines[['top','right']].set_visible(False)
    labels(ax,a,selected)
    path = output / f'{kind}_rank_two_factor_scatter.pdf'
    fig.savefig(path,bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {path} ({len(a)} nodes)')
    print(selected[['node_name','factor_1','factor_2','n_months']].to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('outputs/model'))
    p.add_argument('--output-dir',type=Path,default=Path('thesis/images'))
    p.add_argument('--terminal-csv',type=Path)
    p.add_argument('--chokepoint-csv',type=Path)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for kind in ('terminal','chokepoint'):
        path = getattr(args,f'{kind}_csv') or locate(args.root,kind)
        print(f'Reading {path}')
        plot(aggregate(path,kind),kind,args.output_dir)

if __name__ == '__main__':
    main()
