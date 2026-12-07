import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_ds_lib as L
from make_v3_lib import write_variant, set_inlet, v_for
OUT = sys.argv[1]
mv = set_inlet(L.add_sensors(L.M0), v_for(0.5625))
for nm, it, mesh, desc in [("V1_pilot_medium", 150, None, "Pilot + medium mesh (nominal, clean)"),
     ("V2_coarse", 150, {"grid_size_x": 0.7, "grid_size_y": 0.35, "grid_size_z": 0.7, "min_elements_gap": 3}, "Mesh study: coarse"),
     ("V3_fine", 150, {"grid_size_x": 0.35, "grid_size_y": 0.18, "grid_size_z": 0.35, "min_elements_gap": 6}, "Mesh study: fine")]:
    write_variant(f"TS_{nm}", mv, L.problem(L.P0, it, mesh), f"{nm} | {desc} | Q 0.5625 Lpm | GPU 277.2 W HBM7 48 W HBM8 48 W", desc, OUT_DIR=OUT)
