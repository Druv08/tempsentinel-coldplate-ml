import os, re, io, json, gzip, tarfile, time
A_INLET = 0.027075 * 0.0015
def v_for(lpm): return -(lpm / 60000.0) / A_INLET
def read(p): return open(p, "rb").read().decode("latin-1")
def write_variant(name, model, problem, title, notes, OUT_DIR='.'):
    d = os.path.join(OUT_DIR, name); os.makedirs(d, exist_ok=True)
    job = f"set job_title {{{title}}}\r\nset job_notes {{{notes}}}\r\n"
    files = {"job": job, "model": model, "problem": problem}
    for k, v in files.items():
        open(os.path.join(d, k), "wb").write(v.encode("latin-1"))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for k in ("job", "model", "problem"):
            data = files[k].encode("latin-1")
            ti = tarfile.TarInfo(f"{name}/{k}"); ti.size = len(data); ti.mode = 0o666
            ti.mtime = int(time.time()); ti.uid = ti.gid = 0; ti.uname = ti.gname = ""
            tf.addfile(ti, io.BytesIO(data))
    with gzip.GzipFile(os.path.join(OUT_DIR, name + ".tzr"), "wb", compresslevel=9, mtime=int(time.time())) as gz:
        gz.write(buf.getvalue())
def set_inlet(model, v):
    new, n = re.subn(r"(yanglef )-?[0-9.eE+-]+", lambda m: f"{m.group(1)}{v:.10f}", model)
    assert n == 1, n
    return new
def set_tim(model, k):
    nm = f"TIM_{k:g}".replace(".", "p")
    m = model.replace("object material TIM_20", f"object material {nm}", 1)
    m = re.sub(r"(object material " + nm + r"\r?\n(?:.*\r?\n)*?\s*solid_conductivity_constant )20", r"\g<1>" + f"{k:g}", m, 1)
    m2, n = re.subn(r"solid_material TIM_20\b", f"solid_material {nm}", m)
    assert n == 1, n
    assert f"solid_conductivity_constant {k:g}" in m2
    return m2
def fins(model):
    out = []
    for m in re.finditer(r"object block (Fin_\d+)\r?\n(.*?)end object", model, re.S):
        p = re.search(r"point1 \{(\S+) (\S+) (\S+)\} point2 \{(\S+) (\S+) (\S+)\}", m.group(2))
        out.append(tuple(map(float, p.groups())))
    return sorted(out)
DEPOSIT = ("object material Deposit_scale\r\n"
           "    solid_conductivity_constant 0.8\r\n    solid_density 2700\r\n    solid_sp_heat_constant 850\r\n"
           "    mat_type solid\r\n    mat_subtype Other\r\n    fixvals 1\r\n    creation_order -1\r\nend object\r\n")
