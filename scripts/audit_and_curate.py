"""Fast 15-second audit of all 143 full-body ENHANCE.PET 1.6k Peripheral-Bones masks
using C-zlib gzip -dc and zero-copy NumPy buffers."""
import json, os, struct, subprocess, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import nibabel as nib
from nibabel.orientations import aff2axcodes

SCRATCH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/9d4451f9-d2ef-4508-8d83-17173516e8ca/scratch"
PB_DIR = f"{SCRATCH}/pb_audit"

def audit_one(pid):
    p = f"{PB_DIR}/{pid}.nii.gz"
    img = nib.load(p)
    ax = aff2axcodes(img.affine)
    dx, dy, dz = [float(z) for z in img.header.get_zooms()[:3]]
    raw = subprocess.check_output(["gzip", "-dc", p])
    dims = struct.unpack("<8h", raw[40:56])
    vox_offset = int(struct.unpack("<f", raw[108:112])[0])
    shape = (dims[1], dims[2], dims[3])
    arr = np.frombuffer(raw, dtype=np.uint8, count=shape[0]*shape[1]*shape[2], offset=vox_offset).reshape(shape, order="F")

    # Fast 4x4x2 subvolume (~6M uint8 voxels) + bincount (milliseconds instead of np.unique sort)
    sub = arr[::4, ::4, ::2]
    bc = np.bincount(sub.ravel(), minlength=35)
    u = {i for i, c in enumerate(bc) if c > 5}

    has_skull = 23 in u
    has_clav = (3 in u) and (4 in u)
    has_femur = (5 in u) and (6 in u)
    has_tibia = (26 in u) and (27 in u)
    has_feet = ((24 in u) or (28 in u)) and ((25 in u) or (29 in u))
    has_hands = ((1 in u) or (13 in u) or (9 in u)) and ((2 in u) or (14 in u) or (10 in u))

    z_sign = 1.0 if ax[2] == "S" else -1.0

    def mean_z(vals):
        m = np.zeros(sub.shape, dtype=bool)
        for v in vals:
            m |= (sub == v)
        zs = np.where(np.any(m, axis=(0, 1)))[0]
        return float(np.mean(zs)) * 2.0 * z_sign if len(zs) else None

    cm = mean_z([3, 4])
    hl = mean_z([11])
    hr = mean_z([12])
    fm = mean_z([19, 20, 30, 31])

    arm_pose = "unknown"
    if cm is not None and hl is not None and hr is not None:
        if hl > cm + 2 and hr > cm + 2:
            arm_pose = "UP"
        elif hl < cm - 5 and hr < cm - 5 and (fm is None or fm < cm - 10):
            arm_pose = "DOWN"
        elif (hl > cm) != (hr > cm):
            arm_pose = "ONE_UP"
        else:
            arm_pose = "MIXED"

    # Skull top & bottom (sub is strided by 2 in Z, 4 in X)
    sk_z = np.where(np.any(sub == 23, axis=(0, 1)))[0] * 2
    all_z = np.where(np.any(sub > 0, axis=(0, 1)))[0] * 2
    nz = shape[2]
    if ax[2] == "S":
        skull_top = int(sk_z.max()) if len(sk_z) else -1
        foot_bot = int(all_z.min()) if len(all_z) else -1
        skull_clipped = (skull_top >= nz - 4) if skull_top >= 0 else True
        foot_clipped = (foot_bot <= 3) if foot_bot >= 0 else True
        bone_h_mm = round((skull_top - foot_bot) * dz, 1) if skull_top > foot_bot >= 0 else 0.0
    else:
        skull_top = int(sk_z.min()) if len(sk_z) else -1
        foot_bot = int(all_z.max()) if len(all_z) else -1
        skull_clipped = (skull_top <= 3) if skull_top >= 0 else True
        foot_clipped = (foot_bot >= nz - 4) if foot_bot >= 0 else True
        bone_h_mm = round((foot_bot - skull_top) * dz, 1) if foot_bot > skull_top >= 0 else 0.0

    sk_x = np.where(np.any(sub == 23, axis=(1, 2)))[0]
    tb_x = np.where(np.any((sub == 26) | (sub == 27), axis=(1, 2)))[0]
    tilt_mm = round(abs(float(np.mean(sk_x)) - float(np.mean(tb_x))) * dx * 4.0, 1) if (len(sk_x) and len(tb_x)) else 999.0

    return {
        "pid": pid,
        "ax": "".join(ax),
        "nz": nz,
        "dz": round(dz, 2),
        "dx": round(dx, 2),
        "has_skull": has_skull,
        "has_clav": has_clav,
        "has_femur": has_femur,
        "has_tibia": has_tibia,
        "has_feet": has_feet,
        "has_hands": has_hands,
        "skull_clipped": skull_clipped,
        "foot_clipped": foot_clipped,
        "arm_pose": arm_pose,
        "bone_h_mm": bone_h_mm,
        "tilt_mm": tilt_mm,
    }

if __name__ == "__main__":
    pids = sorted(f.replace(".nii.gz", "") for f in os.listdir(PB_DIR) if f.endswith(".nii.gz"))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(audit_one, pids))
    with open(f"{SCRATCH}/pb_audit.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"Audited {len(res)} scans in {time.time()-t0:.1f}s", flush=True)
    print("Arm poses:", Counter(r["arm_pose"] for r in res))
    complete = [r for r in res if r["has_skull"] and r["has_femur"] and r["has_tibia"]]
    print(f"Complete (skull+femur+tibia): {len(complete)}")
    print("  by arm pose:", Counter(r["arm_pose"] for r in complete))
    for pose in ["DOWN", "UP", "MIXED", "ONE_UP"]:
        sub = [r for r in complete if r["arm_pose"] == pose and not r["skull_clipped"]]
        print(f"  Clean {pose:6s} (unclipped skull): {len(sub)} (with feet: {sum(r['has_feet'] for r in sub)})")
