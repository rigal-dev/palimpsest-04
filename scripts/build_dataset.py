"""Build Palimpsest 04 dataset from curated full-body ENHANCE.PET 1.6k CT scans:
- Physics-based Beer-Lambert DRR X-ray projections (CT table stripped via 3D masks)
- Smooth C1 cubic-Bezier 0.5px vector contours for Body, Skeleton, Ribs, Heart, Lungs
- 6 anatomical alignment transforms (Height, Skull, Heart, Spine, Pelvis, true 1:1 Scale)
- Packed grayscale WebP/PNG radiographic atlas for 60fps canvas layering
"""
import json, math, os, shutil, struct, subprocess, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
import nibabel as nib
from nibabel.orientations import aff2axcodes
from scipy.ndimage import (
    zoom as nd_zoom,
    binary_fill_holes,
    binary_closing,
    binary_dilation,
    gaussian_filter,
    rotate as nd_rotate,
    label as cc_label,
)
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vectorize import mask_to_svg_path

SCRATCH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/9d4451f9-d2ef-4508-8d83-17173516e8ca/scratch"
OUT_DIR = "/home/antigravity/rigal-dev/palimpsest-04/data"
WORK_DIR = f"{SCRATCH}/build_work"
BASE_URL = "https://enhance-pet-1-6k.s3.us-west-2.amazonaws.com/imaging-data"

LOGICAL_W = 760.0
LOGICAL_H = 1400.0
CANON_CX = 380.0
CANON_TOP = 155.0
CANON_BOT = 1295.0
CANON_H = CANON_BOT - CANON_TOP  # 1140.0

TILE_W = 200
TILE_H = 480
# Logical box covered by each DRR tile (centered on CANON_CX, leaving headroom for raised arms)
TILE_LX0 = CANON_CX - 270.0  # 110..650 -> width 540
TILE_LY0 = 30.0              # 30..1330 -> height 1300
TILE_LW = 540.0
TILE_LH = 1300.0

NII_DTYPES = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    256: np.int8,
    512: np.uint16,
}


def fast_load_nii(path):
    """Fast C-zlib NIfTI loader returning (array, zooms, axcodes, slope, inter)."""
    img = nib.load(path)
    ax = aff2axcodes(img.affine)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    raw = subprocess.check_output(["gzip", "-dc", path])
    dims = struct.unpack("<8h", raw[40:56])
    dt_code = struct.unpack("<h", raw[70:72])[0]
    vox_offset = int(struct.unpack("<f", raw[108:112])[0])
    scl_slope, scl_inter = struct.unpack("<2f", raw[112:120])
    dtype = NII_DTYPES.get(dt_code)
    if dtype is None:
        arr = np.asarray(img.dataobj)
        return arr, zooms, ax
    shape = (dims[1], dims[2], dims[3])
    n_vox = shape[0] * shape[1] * shape[2]
    arr = np.frombuffer(raw, dtype=dtype, count=n_vox, offset=vox_offset).reshape(shape, order="F")
    if scl_slope not in (0.0, 1.0) or scl_inter != 0.0:
        if not (math.isnan(scl_slope) or math.isnan(scl_inter)):
            arr = arr.astype(np.float32) * scl_slope + scl_inter
    return arr, zooms, ax


def orient_2d(img2d, ax):
    """Map (dim0, dim2) -> (Z_sup_to_inf, X_right_to_left)."""
    out = img2d.T
    if ax[2] == "S":
        out = out[::-1, :]
    if ax[0] == "R":
        out = out[:, ::-1]
    return out


def keep_largest_cc(mask):
    if not np.any(mask):
        return mask
    lbl, n = cc_label(mask)
    if n <= 1:
        return mask
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    return lbl == np.argmax(counts)


def mask_centroid_bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return {
        "cx": float(np.mean(xs)),
        "cy": float(np.mean(ys)),
        "x0": float(xs.min()),
        "x1": float(xs.max()),
        "y0": float(ys.min()),
        "y1": float(ys.max()),
    }


def download_case(pid, work_dir):
    case_dir = f"{work_dir}/{pid}"
    os.makedirs(case_dir, exist_ok=True)
    # Reuse already downloaded files from samples/ or pb_audit/
    pb_src = f"{SCRATCH}/pb_audit/{pid}.nii.gz"
    sample_dir = f"{SCRATCH}/samples/{pid}"
    files = {
        "ct.nii.gz": f"{BASE_URL}/images/CT/{pid}.nii.gz",
        "Peripheral-Bones.nii.gz": f"{BASE_URL}/ground-truth/Peripheral-Bones/{pid}.nii.gz",
        "Vertebrae.nii.gz": f"{BASE_URL}/ground-truth/Vertebrae/{pid}.nii.gz",
        "Ribs.nii.gz": f"{BASE_URL}/ground-truth/Ribs/{pid}.nii.gz",
        "Cardiac.nii.gz": f"{BASE_URL}/ground-truth/Cardiac/{pid}.nii.gz",
        "Organs.nii.gz": f"{BASE_URL}/ground-truth/Organs/{pid}.nii.gz",
    }
    for fn, url in files.items():
        dst = f"{case_dir}/{fn}"
        if os.path.exists(dst) and os.path.getsize(dst) > 1000:
            continue
        if fn == "Peripheral-Bones.nii.gz" and os.path.exists(pb_src):
            os.symlink(pb_src, dst)
            continue
        if os.path.exists(f"{sample_dir}/{fn}"):
            os.symlink(f"{sample_dir}/{fn}", dst)
            continue
        tmp = f"{dst}.{os.getpid()}.tmp"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, dst)
    return case_dir


def fill_small_holes(mask, max_hole_px=320):
    """Fill tiny interior speckles while preserving real open gaps (e.g. between arms/head or legs)."""
    inv = ~mask
    lbl, n = cc_label(inv)
    if n <= 1:
        return mask
    counts = np.bincount(lbl.ravel())
    # Exterior background touches image border
    border_lbls = set(lbl[0, :].tolist()) | set(lbl[-1, :].tolist()) | set(lbl[:, 0].tolist()) | set(lbl[:, -1].tolist())
    out = mask.copy()
    for i in range(1, n + 1):
        if i not in border_lbls and counts[i] <= max_hole_px:
            out[lbl == i] = True
    return out


def process_case(args):
    pid, meta = args
    t0 = time.time()
    cache_json = f"{WORK_DIR}/done/{pid}.json"
    cache_png = f"{WORK_DIR}/done/{pid}.png"
    cache_skip = f"{WORK_DIR}/done/{pid}.skip"
    if os.path.exists(cache_skip):
        return {"pid": pid, "skip": open(cache_skip).read().strip()}
    if os.path.exists(cache_json) and os.path.exists(cache_png):
        return json.load(open(cache_json))

    def mark_skip(reason):
        os.makedirs(f"{WORK_DIR}/done", exist_ok=True)
        with open(cache_skip, "w") as f:
            f.write(reason)
        return {"pid": pid, "skip": reason}

    case_dir = download_case(pid, f"{WORK_DIR}/raw")
    try:
        # 1. Load anatomical masks one by one, accumulate bone+organ 3D seed (4x4x2) & 2D projections
        pb, (dx, dy, dz), ax = fast_load_nii(f"{case_dir}/Peripheral-Bones.nii.gz")
        # Reject scans where the CT top slice guillotines the upper cranium (>= 55 mm wide on top slice)
        skull_z = np.where(np.any(pb == 23, axis=(0, 1)))[0]
        if len(skull_z) == 0:
            return mark_skip("missing_skull")
        top_z = int(skull_z[-1] if ax[2] == "S" else skull_z[0])
        dist_top = (pb.shape[2] - 1 - top_z) if ax[2] == "S" else top_z
        if dist_top == 0:
            xs_top = np.where(np.any(pb[:, :, top_z] == 23, axis=1))[0]
            top_w_mm = (xs_top[-1] - xs_top[0] + 1) * dx if len(xs_top) else 0.0
            if top_w_mm >= 55.0:
                return mark_skip(f"clipped_skull_top_{top_w_mm:.0f}mm")
        z_step = 2 if dz < 1.6 else 1
        dz_eff = dz * z_step
        pb_s = pb[::2, ::2, ::z_step]
        seed4 = pb[::4, ::4, ::(2 * z_step)] > 0
        seed2 = pb_s > 0
        m_skull = orient_2d(np.any(pb_s == 23, axis=1), ax)
        m_clav_scap = orient_2d(np.any(np.isin(pb_s, [3, 4, 21, 22]), axis=1), ax)
        m_arms = orient_2d(np.any(np.isin(pb_s, [1, 2, 9, 10, 11, 12, 13, 14, 19, 20, 30, 31]), axis=1), ax)
        m_legs = orient_2d(np.any(np.isin(pb_s, [5, 6, 7, 8, 15, 16, 17, 18, 24, 25, 26, 27, 28, 29]), axis=1), ax)
        del pb, pb_s

        vert, _, _ = fast_load_nii(f"{case_dir}/Vertebrae.nii.gz")
        v_s = vert[::2, ::2, ::z_step]
        seed4 |= vert[::4, ::4, ::(2 * z_step)] > 0
        seed2 |= v_s > 0
        m_spine = orient_2d(np.any((v_s >= 1) & (v_s <= 25), axis=1), ax)
        m_tl_spine = orient_2d(np.any((v_s >= 8) & (v_s <= 24), axis=1), ax)
        m_pelvis = orient_2d(np.any((v_s >= 26) & (v_s <= 28), axis=1), ax)
        del vert, v_s

        ribs, _, _ = fast_load_nii(f"{case_dir}/Ribs.nii.gz")
        r_s = ribs[::2, ::2, ::z_step]
        seed4 |= ribs[::4, ::4, ::(2 * z_step)] > 0
        seed2 |= r_s > 0
        m_ribs_all = orient_2d(np.any((r_s >= 1) & (r_s <= 26), axis=1), ax)
        m_sternum = orient_2d(np.any(r_s == 27, axis=1), ax)
        even_ribs = np.isin(r_s, [2, 4, 6, 8, 10, 12, 15, 17, 19, 21, 23, 25])
        odd_ribs = np.isin(r_s, [1, 3, 5, 7, 9, 11, 13, 14, 16, 18, 20, 22, 24, 26])
        m_ribs_even = orient_2d(np.any(even_ribs, axis=1), ax)
        m_ribs_odd = orient_2d(np.any(odd_ribs, axis=1), ax)
        del ribs, r_s, even_ribs, odd_ribs

        card, _, _ = fast_load_nii(f"{case_dir}/Cardiac.nii.gz")
        c_s = card[::2, ::2, ::z_step]
        seed4 |= card[::4, ::4, ::(2 * z_step)] > 0
        seed2 |= c_s > 0
        m_heart = orient_2d(np.any((c_s >= 1) & (c_s <= 5), axis=1), ax)
        del card, c_s

        org, _, _ = fast_load_nii(f"{case_dir}/Organs.nii.gz")
        o_s = org[::2, ::2, ::z_step]
        seed4 |= org[::4, ::4, ::(2 * z_step)] > 0
        seed2 |= o_s > 0
        m_lungs = orient_2d(np.any((o_s >= 9) & (o_s <= 13), axis=1), ax)
        m_brain = orient_2d(np.any(o_s == 4, axis=1), ax)
        del org, o_s

        # 2. Load CT, cleanly separate patient body from CT scanner table & foam cushions (-220 HU excludes foam/sheets!)
        ct, _, _ = fast_load_nii(f"{case_dir}/ct.nii.gz")
        ct4 = ct[::4, ::4, ::(2 * z_step)].astype(np.float32)
        tissue4 = (ct4 > -220.0) | seed4
        from scipy.ndimage import binary_erosion
        eroded4 = binary_erosion(tissue4, iterations=1) | seed4
        lbl4, _ = cc_label(eroded4)
        bone_lbls = np.unique(lbl4[seed4])
        bone_lbls = bone_lbls[bone_lbls > 0]
        body4 = binary_dilation(np.isin(lbl4, bone_lbls), iterations=2)
        del ct4, tissue4, eroded4, lbl4, seed4

        ct2 = ct[::2, ::2, ::z_step].astype(np.float32)
        del ct
        body2 = np.repeat(np.repeat(np.repeat(body4, 2, axis=0), 2, axis=1), 2, axis=2)
        body2 = body2[:ct2.shape[0], :ct2.shape[1], :ct2.shape[2]]
        del body4
        body2 = (body2 & (ct2 > -280.0)) | seed2
        del seed2

        m_body_2d = keep_largest_cc(fill_small_holes(binary_closing(orient_2d(np.any(body2, axis=1), ax), iterations=1), max_hole_px=200))

        # Bone-forward Beer-Lambert X-ray projection (airy translucent soft-tissue veil + luminous skeletal structure)
        np.clip(ct2, -1000.0, 1600.0, out=ct2)
        mu = (np.maximum(0.0, (ct2 + 1000.0) * 0.00046) + np.maximum(0.0, (ct2 - 140.0) * 0.0044)) * body2
        proj = orient_2d(np.sum(mu, axis=1) * (dy * 0.2), ax)
        del ct2, mu, body2

        # 3. Resample everything to isotropic 2.0 mm/pixel (note X was strided by 2!)
        target_mm = 2.0
        sz, sx = dz_eff / target_mm, (dx * 2.0) / target_mm
        def iso_f(a):
            return nd_zoom(a.astype(np.float32), (sz, sx), order=1)
        def iso_b(a):
            return nd_zoom(a.astype(np.float32), (sz, sx), order=1) > 0.45

        proj_i = iso_f(proj)
        body_i = keep_largest_cc(fill_small_holes(iso_b(m_body_2d), max_hole_px=220))
        skull_i = iso_b(m_skull | m_brain)
        clav_i = iso_b(m_clav_scap)
        arms_i = iso_b(m_arms)
        legs_i = iso_b(m_legs)
        spine_i = iso_b(m_spine)
        tl_spine_i = iso_b(m_tl_spine)
        pelvis_i = iso_b(m_pelvis)
        ribs_e_i = iso_b(m_ribs_even)
        ribs_o_i = iso_b(m_ribs_odd)
        ribs_all_i = iso_b(m_ribs_all)
        sternum_i = iso_b(m_sternum)
        heart_i = keep_largest_cc(binary_fill_holes(iso_b(m_heart)))
        lungs_i = binary_fill_holes(iso_b(m_lungs))

        # 4. Measure roll angle (pelvis -> skull) & gently straighten if needed
        sk_bb = mask_centroid_bbox(skull_i)
        pv_bb = mask_centroid_bbox(pelvis_i)
        bd_bb = mask_centroid_bbox(body_i)
        ht_bb = mask_centroid_bbox(heart_i)
        sp_bb = mask_centroid_bbox(tl_spine_i) or mask_centroid_bbox(spine_i)
        rb_bb = mask_centroid_bbox(ribs_all_i)
        if not all([sk_bb, pv_bb, bd_bb, ht_bb, sp_bb, rb_bb]):
            return {"pid": pid, "skip": "missing_landmarks"}

        dy_axis = pv_bb["cy"] - sk_bb["cy"]
        dx_axis = pv_bb["cx"] - sk_bb["cx"]
        roll_deg = math.degrees(math.atan2(dx_axis, dy_axis)) if dy_axis > 50 else 0.0
        if abs(roll_deg) > 10.0:
            return {"pid": pid, "skip": f"excessive_roll_{roll_deg:.1f}"}
        if abs(roll_deg) > 0.35:
            def rot_f(a):
                return nd_rotate(a, -roll_deg, reshape=False, order=1, mode="constant", cval=0.0)
            def rot_b(a):
                return nd_rotate(a.astype(np.float32), -roll_deg, reshape=False, order=1, mode="constant", cval=0.0) > 0.45
            proj_i = rot_f(proj_i)
            body_i = keep_largest_cc(fill_small_holes(rot_b(body_i), max_hole_px=220))
            skull_i = rot_b(skull_i)
            clav_i = rot_b(clav_i)
            arms_i = rot_b(arms_i)
            legs_i = rot_b(legs_i)
            spine_i = rot_b(spine_i)
            tl_spine_i = rot_b(tl_spine_i)
            pelvis_i = rot_b(pelvis_i)
            ribs_e_i = rot_b(ribs_e_i)
            ribs_o_i = rot_b(ribs_o_i)
            ribs_all_i = rot_b(ribs_all_i)
            sternum_i = rot_b(sternum_i)
            heart_i = keep_largest_cc(binary_fill_holes(rot_b(heart_i)))
            lungs_i = binary_fill_holes(rot_b(lungs_i))
            sk_bb = mask_centroid_bbox(skull_i)
            pv_bb = mask_centroid_bbox(pelvis_i)
            bd_bb = mask_centroid_bbox(body_i)
            ht_bb = mask_centroid_bbox(heart_i)
            sp_bb = mask_centroid_bbox(tl_spine_i) or mask_centroid_bbox(spine_i)
            rb_bb = mask_centroid_bbox(ribs_all_i)

        # 5. Canonical Height normalization: skull crown -> CANON_TOP, feet bottom -> CANON_BOT
        skull_h_mm = (sk_bb["y1"] - sk_bb["y0"]) * target_mm
        if skull_h_mm < 155.0:
            return {"pid": pid, "skip": f"clipped_skull_{skull_h_mm:.0f}mm"}
        y_top = sk_bb["y0"]
        y_bot = bd_bb["y1"]
        height_px = y_bot - y_top
        height_mm = height_px * target_mm
        if height_mm < 1420.0 or height_mm > 2150.0:
            return {"pid": pid, "skip": f"height_out_of_range_{height_mm:.0f}"}

        mid_x = 0.5 * (pv_bb["cx"] + sp_bb["cx"])
        scale_to_canon = CANON_H / height_px

        def to_canon(x, y):
            return CANON_CX + (x - mid_x) * scale_to_canon, CANON_TOP + (y - y_top) * scale_to_canon

        # 6. Extract crisp, compact C1 cubic-Bezier vector contours
        p_body = mask_to_svg_path(body_i, to_canon, sigma=2.2, min_area=320, min_length=70, simplify_tol=1.5, resample_step=6.0, max_contours=3)
        p_skull = mask_to_svg_path(skull_i, to_canon, sigma=1.3, min_area=40, min_length=24, simplify_tol=1.2, resample_step=4.5, max_contours=2)
        p_spine = mask_to_svg_path(spine_i, to_canon, sigma=1.0, min_area=24, min_length=18, simplify_tol=1.2, resample_step=4.8, max_contours=5)
        p_pelvis = mask_to_svg_path(pelvis_i, to_canon, sigma=1.2, min_area=30, min_length=20, simplify_tol=1.2, resample_step=4.5, max_contours=4)
        p_clav = mask_to_svg_path(clav_i, to_canon, sigma=1.0, min_area=20, min_length=16, simplify_tol=1.1, resample_step=4.2, max_contours=6)
        p_arms = mask_to_svg_path(arms_i, to_canon, sigma=1.1, min_area=26, min_length=22, simplify_tol=1.3, resample_step=5.0, max_contours=6)
        p_legs = mask_to_svg_path(legs_i, to_canon, sigma=1.1, min_area=32, min_length=24, simplify_tol=1.35, resample_step=5.5, max_contours=8)
        p_skeleton = p_skull + p_clav + p_spine + p_pelvis + p_arms + p_legs

        p_ribs = (
            mask_to_svg_path(ribs_e_i, to_canon, sigma=0.8, min_area=12, min_length=14, simplify_tol=1.05, resample_step=4.0, max_contours=16)
            + mask_to_svg_path(ribs_o_i, to_canon, sigma=0.8, min_area=12, min_length=14, simplify_tol=1.05, resample_step=4.0, max_contours=16)
            + mask_to_svg_path(sternum_i, to_canon, sigma=0.9, min_area=14, min_length=14, simplify_tol=1.05, resample_step=4.0, max_contours=2)
        )
        p_heart = mask_to_svg_path(heart_i, to_canon, sigma=1.5, min_area=40, min_length=24, simplify_tol=1.15, resample_step=4.5, max_contours=1)
        p_lungs = mask_to_svg_path(lungs_i, to_canon, sigma=1.5, min_area=60, min_length=30, simplify_tol=1.25, resample_step=5.0, max_contours=2)

        # 7. Render normalized DRR radiograph tile with clinical dynamic-range compression & crisp bone edges
        soft_mask = gaussian_filter(body_i.astype(np.float32), sigma=1.2)
        # Soft-feather top 8px of scan FOV so raised hands touching top border never leave a harsh straight cut
        if proj_i.shape[0] > 12:
            ramp = np.linspace(0.0, 1.0, 8, dtype=np.float32)[:, None]
            soft_mask[:8, :] *= ramp
        proj_clean = proj_i * soft_mask
        nz_vals = proj_clean[proj_clean > 0.1]
        p995 = float(np.percentile(nz_vals, 99.5)) if len(nz_vals) else 1.0
        drr = np.clip(proj_clean / max(p995, 1e-5), 0.0, 1.0)
        # Local dynamic-range compression (prevents thick abdomen from washing out spine/ribs)
        low_freq = gaussian_filter(drr, sigma=20.0)
        drr_drc = np.clip(drr - 0.28 * low_freq, 0.0, 1.0)
        nz_drc = drr_drc[proj_clean > 0.1]
        p996 = float(np.percentile(nz_drc, 99.6)) if len(nz_drc) else 1.0
        drr_norm = np.power(np.clip(drr_drc / max(p996, 1e-5), 0.0, 1.0), 0.84)
        # Crisp radiographic bone micro-contrast
        drr_blur = gaussian_filter(drr_norm, sigma=1.6)
        drr_sharp = np.clip(drr_norm + 0.42 * (drr_norm - drr_blur), 0.0, 1.0) * (soft_mask > 0.15)

        # Sample onto exact canonical tile grid via vectorized bilinear interpolation
        gx = np.linspace(TILE_LX0, TILE_LX0 + TILE_LW, TILE_W, dtype=np.float32)
        gy = np.linspace(TILE_LY0, TILE_LY0 + TILE_LH, TILE_H, dtype=np.float32)
        # Invert to_canon: x_px = mid_x + (lx - CANON_CX)/scale_to_canon
        src_x = mid_x + (gx - CANON_CX) / scale_to_canon
        src_y = y_top + (gy - CANON_TOP) / scale_to_canon
        H_i, W_i = drr_sharp.shape
        xx, yy = np.meshgrid(src_x, src_y)
        valid = (xx >= 0) & (xx < W_i - 1) & (yy >= 0) & (yy < H_i - 1)
        x0 = np.clip(np.floor(xx).astype(np.int32), 0, W_i - 2)
        y0 = np.clip(np.floor(yy).astype(np.int32), 0, H_i - 2)
        fx = np.clip(xx - x0, 0.0, 1.0)
        fy = np.clip(yy - y0, 0.0, 1.0)
        tile_f = (
            drr_sharp[y0, x0] * (1 - fx) * (1 - fy)
            + drr_sharp[y0, x0 + 1] * fx * (1 - fy)
            + drr_sharp[y0 + 1, x0] * (1 - fx) * fy
            + drr_sharp[y0 + 1, x0 + 1] * fx * fy
        ) * valid
        tile_u8 = np.clip(tile_f * 255.0, 0, 255).astype(np.uint8)

        os.makedirs(f"{WORK_DIR}/done", exist_ok=True)
        Image.fromarray(tile_u8, mode="L").save(cache_png)

        # 8. Store canonical anatomical landmarks for multi-anchor alignment computation
        def pt(bb):
            cx, cy = to_canon(bb["cx"], bb["cy"])
            w = (bb["x1"] - bb["x0"]) * scale_to_canon
            h = (bb["y1"] - bb["y0"]) * scale_to_canon
            return [round(cx, 2), round(cy, 2), round(w, 2), round(h, 2)]

        rec = {
            "id": pid,
            "sex": meta.get("sex", ""),
            "age": meta.get("age"),
            "hmm": round(height_mm, 1),
            "roll": round(roll_deg, 2),
            "lm": {
                "skull": pt(sk_bb),
                "heart": pt(ht_bb),
                "spine": pt(sp_bb),
                "pelvis": pt(pv_bb),
                "ribs": pt(rb_bb),
            },
            "b": p_body,
            "sk": p_skeleton,
            "r": p_ribs,
            "h": p_heart,
            "lu": p_lungs,
        }
        with open(cache_json, "w") as f:
            json.dump(rec, f)
        print(f"OK {pid}: h={height_mm:.0f}mm roll={roll_deg:+.1f}° ({time.time()-t0:.1f}s)", flush=True)
        return rec
    finally:
        # Clean up large CT file immediately to keep disk usage tiny
        ct_path = f"{case_dir}/ct.nii.gz"
        if os.path.exists(ct_path) and not os.path.islink(ct_path):
            os.remove(ct_path)


def compute_alignments(records):
    """Compute smooth [tx, ty, s] transforms for all 6 alignment modes."""
    med_h_mm = float(np.median([r["hmm"] for r in records]))
    med_sk_h = float(np.median([r["lm"]["skull"][3] for r in records]))
    med_sk_y = float(np.median([r["lm"]["skull"][1] for r in records]))
    med_ht_x = float(np.median([r["lm"]["heart"][0] for r in records]))
    med_ht_y = float(np.median([r["lm"]["heart"][1] for r in records]))
    med_rb_w = float(np.median([r["lm"]["ribs"][2] for r in records]))
    med_sp_y = float(np.median([r["lm"]["spine"][1] for r in records]))
    med_sp_h = float(np.median([r["lm"]["spine"][3] for r in records]))
    med_pv_y = float(np.median([r["lm"]["pelvis"][1] for r in records]))
    med_pv_w = float(np.median([r["lm"]["pelvis"][2] for r in records]))

    def make_tf(cx, cy, target_x, target_y, s):
        s = max(0.72, min(1.38, s))
        tx = target_x - cx * s
        ty = target_y - cy * s
        return [round(tx, 2), round(ty, 2), round(s, 4)]

    for r in records:
        sk = r["lm"]["skull"]
        ht = r["lm"]["heart"]
        sp = r["lm"]["spine"]
        pv = r["lm"]["pelvis"]
        rb = r["lm"]["ribs"]

        s_scale = r["hmm"] / med_h_mm
        # Floor baseline anchored at CANON_BOT, midline at CANON_CX
        al_scale = make_tf(CANON_CX, CANON_BOT, CANON_CX, CANON_BOT, s_scale)
        al_skull = make_tf(sk[0], sk[1], CANON_CX, med_sk_y, med_sk_h / max(sk[3], 10.0))
        al_heart = make_tf(ht[0], ht[1], med_ht_x, med_ht_y, med_rb_w / max(rb[2], 30.0))
        al_spine = make_tf(sp[0], sp[1], CANON_CX, med_sp_y, med_sp_h / max(sp[3], 40.0))
        al_pelvis = make_tf(pv[0], pv[1], CANON_CX, med_pv_y, med_pv_w / max(pv[2], 30.0))

        r["al"] = {
            "skull": al_skull,
            "heart": al_heart,
            "spine": al_spine,
            "pelvis": al_pelvis,
            "scale": al_scale,
        }


def strip_top_fov_edges(svg_path):
    """Open contour cleanly where raised arms meet the flat top CT scan FOV border."""
    import re
    if not svg_path:
        return svg_path
    token_re = re.compile(r"([MCZ])([^MCZ]*)")
    out = []
    cx = cy = 0.0
    sub_open = False
    for cmd, body in token_re.findall(svg_path):
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", body)]
        if cmd == "M":
            cx, cy = nums[0], nums[1]
            out.append(f"{cmd}{body}")
            sub_open = True
        elif cmd == "C":
            x2, y2 = nums[4], nums[5]
            dx = abs(x2 - cx)
            dy = abs(y2 - cy)
            is_flat_top = (cy <= 157.5 and y2 <= 157.5 and dy < 1.8 and dx > 8.0)
            is_upper_fov = (cy <= 150.0 and y2 <= 150.0 and dx > 10.0 and (dy / dx) < 0.08)
            is_rot_top = (149.0 <= cy <= 164.5 and 149.0 <= y2 <= 164.5 and dx > 24.0 and (dy / dx) < 0.09)
            if is_flat_top or is_upper_fov or is_rot_top:
                out.append(f"M{x2:g},{y2:g}")
                sub_open = False
            else:
                out.append(f"{cmd}{body}")
            cx, cy = x2, y2
        elif cmd == "Z":
            if sub_open:
                out.append("Z")
    return "".join(out)


def pack_atlas_and_write(records):
    os.makedirs(OUT_DIR, exist_ok=True)
    n = len(records)
    # Keep both atlas dimensions <= 4096px for universal desktop & mobile canvas support
    cols = min(16, max(1, int(math.ceil(math.sqrt(n * TILE_H / TILE_W)))))
    rows = int(math.ceil(n / cols))
    atlas = Image.new("L", (cols * TILE_W, rows * TILE_H), 0)

    items = []
    for idx, r in enumerate(records):
        pid = r["id"]
        tile = Image.open(f"{WORK_DIR}/done/{pid}.png").convert("L")
        col = idx % cols
        row = idx // cols
        sx = col * TILE_W
        sy = row * TILE_H
        atlas.paste(tile, (sx, sy))
        items.append({
            "id": pid,
            "s": r["sex"],
            "hm": r["hmm"],
            "b": strip_top_fov_edges(r["b"]),
            "sk": strip_top_fov_edges(r["sk"]),
            "r": r["r"],
            "h": r["h"],
            "lu": r["lu"],
            "ar": [sx, sy, TILE_W, TILE_H, TILE_LX0, TILE_LY0, TILE_LW, TILE_LH],
            "al": r["al"],
        })

    atlas_webp = f"{OUT_DIR}/drr_atlas.webp"
    atlas.save(atlas_webp, format="WEBP", quality=86, method=6)
    print(f"Packed atlas {atlas.size} -> {atlas_webp} ({os.path.getsize(atlas_webp)/1e6:.2f} MB)")

    dataset = {
        "title": "Palimpsest 04",
        "subtitle": f"ENHANCE.PET 1.6k · {len(items)} Whole-Body Human Radiographs",
        "viewBox": [0, 0, int(LOGICAL_W), int(LOGICAL_H)],
        "count": len(items),
        "atlas": {
            "src": "drr_atlas.webp",
            "width": atlas.width,
            "height": atlas.height,
            "tileW": TILE_W,
            "tileH": TILE_H,
        },
        "items": items,
    }
    out_json = f"{OUT_DIR}/bodies.json"
    with open(out_json, "w") as f:
        json.dump(dataset, f, separators=(",", ":"))
    print(f"Wrote {out_json} ({os.path.getsize(out_json)/1e6:.2f} MB) with {len(items)} bodies")


if __name__ == "__main__":
    import openpyxl

    audit = json.load(open(f"{SCRATCH}/pb_audit.json"))
    wb = openpyxl.load_workbook(f"{SCRATCH}/PT-details.xlsx", read_only=True)
    pt_meta = {
        str(r[0]).strip().zfill(4): {
            "src": r[1],
            "diag": r[2],
            "sex": r[3] or "",
            "age": r[4],
            "ht": r[6],
        }
        for r in list(wb.active.iter_rows(values_only=True))[1:]
        if r[0]
    }

    pose_arg = sys.argv[1] if len(sys.argv) > 1 else "AUTO"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 120

    # Strict curation: complete head-to-feet, straight symmetric posture
    candidates = [
        r for r in audit
        if r["has_skull"] and r["has_clav"] and r["has_femur"] and r["has_tibia"] and r["has_feet"]
        and r["tilt_mm"] < 60.0
    ]

    if pose_arg == "AUTO":
        down = [r for r in candidates if r["arm_pose"] == "DOWN"]
        up = [r for r in candidates if r["arm_pose"] == "UP"]
        chosen_pose = "DOWN" if len(down) >= 30 else ("DOWN" if len(down) >= len(up) else "UP")
    else:
        chosen_pose = pose_arg

    selected = [r for r in candidates if r["arm_pose"] == chosen_pose]
    # Prefer unclipped skulls & feet and straightest posture, balanced across sex
    selected.sort(key=lambda r: (r["skull_clipped"], r["foot_clipped"], r["tilt_mm"]))
    fem = [r for r in selected if pt_meta.get(r["pid"], {}).get("sex") == "F"]
    mal = [r for r in selected if pt_meta.get(r["pid"], {}).get("sex") == "M"]
    oth = [r for r in selected if pt_meta.get(r["pid"], {}).get("sex") not in ("F", "M")]
    balanced = []
    for i in range(max(len(fem), len(mal))):
        if i < len(fem):
            balanced.append(fem[i])
        if i < len(mal):
            balanced.append(mal[i])
    balanced.extend(oth)
    selected = balanced[:limit]
    n_f = sum(1 for r in selected if pt_meta.get(r["pid"], {}).get("sex") == "F")
    n_m = sum(1 for r in selected if pt_meta.get(r["pid"], {}).get("sex") == "M")
    print(f"Selected {len(selected)} curated full-body scans (arm_pose={chosen_pose}, F={n_f}, M={n_m})", flush=True)

    os.makedirs(f"{WORK_DIR}/raw", exist_ok=True)
    os.makedirs(f"{WORK_DIR}/done", exist_ok=True)

    tasks = [(r["pid"], pt_meta.get(r["pid"], {})) for r in selected]
    records = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(process_case, tasks):
            if res and "skip" not in res:
                records.append(res)
            elif res:
                print(f"SKIP {res['pid']}: {res['skip']}", flush=True)

    print(f"Finished processing {len(records)}/{len(tasks)} bodies in {time.time()-t0:.1f}s", flush=True)
    compute_alignments(records)
    pack_atlas_and_write(records)
