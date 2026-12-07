import os, re, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_v3_lib import write_variant, read, set_inlet, fins, DEPOSIT, v_for
import make_v3_lib as _V
SRC = os.environ["TS_SRC"]
M0, P0 = read(f"{SRC}/ASME_Baseline_Q/model"), read(f"{SRC}/ASME_Baseline_Q/problem")
NL = "\r\n"
PEOPLE = ["Druv", "Carlyn", "Pranav", "Sam", "Mohsin"]
XB = {"L": (0.0005, 0.009), "C": (0.009, 0.018), "R": (0.018, 0.0265)}
ZB = {"U": (0.002, 0.007), "M": (0.0085, 0.0135), "D": (0.017, 0.022)}
ZONES = [z + x for z in "UMD" for x in "LCR"]
SX, SZ = [0.0045, 0.0135, 0.0225], [0.0045, 0.011, 0.0195]
SY = (0.0060, 0.0065)
def maxes(m):
    return (max(int(c) for c in re.findall(r"creation_order (\d+)", m)), max(int(c) for c in re.findall(r"grid_priority (\d+)", m)))
def block(name, mat, p1, p2, gp, co):
    d = [b - a for a, b in zip(p1, p2)]
    f = lambda v: " ".join(f"{x:.8g}" for x in v)
    return (f"object block {name}{NL}    current_stype hexa{NL}    block_type solid{NL}    current_genus default{NL}"
            f"    solid_material {mat}{NL}    shape body_shape shape_hexa{NL}"
            f"        setval point1 {{{f(p1)}}} point2 {{{f(p2)}}} diff {{{f(d)}}} volume_flag {{1}} diff_flag {{0}}{NL}"
            f"    end shape{NL}    grid_priority {gp}{NL}    creation_order {co}{NL}end object{NL}")
def add_objs(m, objs_fn):
    co, gp = maxes(m)
    if not m.endswith("\n"): m += NL
    return m + objs_fn(co, gp)
def add_sensors(m):
    def objs(co, gp):
        s, k = "", 0
        for zc in SZ:
            for xc in SX:
                k += 1; co += 1; gp += 1
                s += block(f"Sensor_{k}", "Cu_Rolled", (xc - 5e-4, SY[0], zc - 5e-4), (xc + 5e-4, SY[1], zc + 5e-4), gp, co)
        return s
    return add_objs(m, objs)
def add_blockage(m, zone, frac):
    F = fins(m); y0, y1 = F[0][1], F[0][4]; h = frac * (y1 - y0)
    xr, zr = XB[zone[1]], ZB[zone[0]]
    last_mat = [mm.end() for mm in re.finditer(r"object material .*?end object\r?\n", m, re.S)][-1]
    m = m[:last_mat] + DEPOSIT + m[last_mat:]
    n = [0]
    def objs(co, gp):
        s = ""
        for a, b in zip(F[:-1], F[1:]):
            gx0, gx1 = a[3], b[0]
            if gx1 - gx0 <= 1e-9 or not (xr[0] <= 0.5 * (gx0 + gx1) <= xr[1]): continue
            n[0] += 1; co += 1; gp += 1
            s += block(f"Block_{n[0]}", "Deposit_scale", (gx0, y0, zr[0]), (gx1, y0 + h, zr[1]), gp, co)
        return s
    m = add_objs(m, objs)
    return m, n[0], h
def scale_power(m, f):
    def rep(mm):
        name, body = mm.group(1), mm.group(2)
        body2, n = re.subn(r"(temp_total )(\S+)", lambda q: f"{q.group(1)}{float(q.group(2)) * f[name.split('_')[0]]:.6g}", body)
        assert n == 1; return f"object source {name}{body2}end object"
    out, n = re.subn(r"object source (\S+)(\r?\n.*?)end object", rep, m, flags=re.S); assert n == 111
    return out
def src_power(m, name):
    return float(re.search(rf"object source {name}\r?\n.*?temp_total (\S+)", m, re.S).group(1))
ROW = ("    {i},active 1{NL}    {i},comb_active 1{NL}    {i},combined 1{NL}    {i},meshed 0{NL}    {i},object {{object {obj}}}{NL}"
       "    {i},order {i}{NL}    {i},params_active 1{NL}    {i},params_given {{ ref_value }}{NL}    {i},ref_value ambient{NL}"
       "    {i},section All{NL}    {i},sides All{NL}    {i},sides_active 1{NL}    {i},value Temperature{NL}    {i},value_active 1{NL}")
def problem(p, iters=150, mesh=None):
    rows = [("Outlet", 5)] + [(f"Sensor_{k}", 5 + k) for k in range(1, 10)]
    add = "".join(ROW.format(i=i, obj=o, NL=NL) for o, i in rows)
    p, n = re.subn(r"(array set report_summary \{\r?\n(?:.*\r?\n)*?    4,value_active 1\r?\n)", lambda mm: mm.group(1) + add, p, count=1); assert n == 1
    p, n = re.subn(r"(array set report_summary \{\r?\n(?:.*\r?\n)*?    count )5", r"\g<1>15", p, count=1); assert n == 1
    for key, val in (("uns_numiter", str(iters)), ("uns_crit", "1e-6"), ("solve_parallel", "1"), ("solve_parallel_num", "4")):
        p, n = re.subn(rf"(?m)^(set {key} )\S+", lambda mm: mm.group(1) + val, p); assert n == 1, key
    if mesh:
        for key, val in mesh.items():
            if key == "min_elements_gap":
                p, n = re.subn(r"(    min_elements_gap )\d+", lambda mm: mm.group(1) + str(val), p); assert n == 1
            else:
                p, n = re.subn(rf"(?m)^(set {key} )\S+", lambda mm: mm.group(1) + str(val), p); assert n == 1, key
    return p
