"""Parse all Icepak summary reports into one table (data/processed/all_runs.csv)."""
import glob, re, csv, sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = os.path.join(ROOT, 'data', 'raw_reports')
man_path = os.path.join(ROOT, 'data', 'run_plan.csv')
out = os.path.join(ROOT, 'data', 'processed', 'all_runs.csv')
man = {r['id']: r for r in csv.DictReader(open(man_path))}
rows, issues, seen = [], [], {}
for f in sorted(glob.glob(os.path.join(src, '**', '*.report'), recursive=True)):
    t = open(f, encoding='latin-1').read()
    title = re.search(r"Summary report for (\S+) \((.*)\)", t).group(2)
    rid = title.split('|')[0].strip()
    obj = {}
    for line in t.splitlines():
        p = [x.strip() for x in line.split(',')]
        if len(p) >= 9 and p[3] in ('Temperature (C)', 'Pressure (N/m2)'):
            key = p[0] + ('_P' if p[3].startswith('Pressure') else '_T')
            obj[key] = dict(min=float(p[4]), max=float(p[5]), mean=float(p[6]))
    if len(obj) != 15: issues.append((rid, f'{len(obj)} rows'))
    if rid in seen: issues.append((rid, 'duplicate', seen[rid], f)); continue
    seen[rid] = f
    r = dict(id=rid, file=os.path.basename(f))
    if rid in man:
        m = man[rid]
        r.update(person=m['person'], zone=m['zone'], blocked=int(m['blocked']), severity=float(m['severity']), flow_lpm=float(m['flow_lpm']),
                 GPU_W=round(277.2*float(m['gpu_scale']),2), HBM7_W=round(48*float(m['hbm7_scale']),2), HBM8_W=round(48*float(m['hbm8_scale']),2), test=int(m['test']))
        # title consistency check
        q = float(re.search(r"Q ([0-9.]+) Lpm", title).group(1)); g = float(re.search(r"GPU ([0-9.]+) W", title).group(1))
        if abs(q - r['flow_lpm']) > 0.001 or abs(g - r['GPU_W']) > 0.1: issues.append((rid, 'title/plan mismatch', title))
    else:
        r.update(person='verification', zone='none', blocked=0, severity=0.0, flow_lpm=0.5625, GPU_W=277.2, HBM7_W=48.0, HBM8_W=48.0, test=-1)
    for k, v in obj.items():
        nm = k[:-2]
        if k.endswith('_T'):
            if nm.startswith('Sensor') or nm == 'Outlet': r[f'{nm}_T'] = v['mean']
            else: r[f'{nm}_Tmax'] = v['max']; r[f'{nm}_Tmean'] = v['mean']
    r['dP'] = obj['Inlet_P']['mean'] - obj['Outlet_P']['mean']
    rows.append(r)
rows.sort(key=lambda r: r['id'])
w = csv.DictWriter(open(out, 'w', newline=''), fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
ds = [r for r in rows if r['id'].startswith('D')]
print(len(rows), 'reports;', len(ds), 'dataset runs; issues:', issues or 'none')
print('missing dataset runs:', sorted(set(man) - {r['id'] for r in ds}))
print('missing test runs:', sorted(k for k in set(man) - {r['id'] for r in ds} if man[k]['test'] == '1'))
