# Palimpsest 04

A frameless minimalist artwork layering **49** aligned whole-body human X-ray radiographs and `0.5px` single-line anatomical drawings derived from the open-access **ENHANCE.PET 1.6k** whole-body CT collection.

Each body was selected strictly from complete, straight, symmetric upright total-body scans with intact, unclipped skulls (`1576–1948 mm`), de-rotated to pure vertical, stripped of the CT scanner table and headrests, and projected into a physics-based frontal **Digitally Reconstructed Radiograph (DRR)** paired with smooth cubic-Bezier anatomical contours — **Body** silhouette, **Skeleton**, **Ribs**, **Heart**, and **Lungs**. Every body loads and layers simultaneously on a HiDPI HTML5 `<canvas>` backed by a dual-tinted `ImageBitmap` radiographic atlas and pre-compiled `Path2D` geometry.

Live: https://rigal-dev.github.io/palimpsest-04/

## Interaction

- **Align (bottom center, or keys `1`–`6`):** smoothly transitions all bodies (`800ms` retargetable cubic easing) to align by **Height** (normalized crown-to-heel), **Skull**, **Heart**, **Spine**, **Pelvis**, or **Scale** (true 1:1 physical human height on a shared floor baseline).
- **Show (bottom center):** independently fade **Skeleton**, **Lungs** (shown by default), **X-Ray**, **Body**, **Ribs**, and **Heart**.
- **Light / Dark mode** (top right, or press `D`): switches between deep radiographic lightbox mode (luminous bone on obsidian) and warm archival paper with carbon-ink hairlines and tonal wash.
- **Scroll, pinch, or use `−` / `+`** to zoom (50%–600%) and drag to pan while re-rasterizing crisp `0.5px` screen-space hairlines at native resolution.

## Open Data & Attribution

Derived from **ENHANCE.PET 1.6k — Whole-/Total-Body [18F]FDG-PET/CT with CT-Derived Segmentations**, hosted on the AWS Registry of Open Data (`https://registry.opendata.aws/enhance-pet-1-6k/`):

> Ferrara, D., Pires, M., et al. *Sharing a whole-/total-body [18F]FDG-PET/CT dataset with CT-derived segmentations — an ENHANCE.PET initiative.* Scientific Data **13**, 869 (2026).

The curated total-body cohort originates from the AutoPET Challenge subset (University Hospital Tübingen & LMU Munich) distributed under **CC BY-NC 4.0** (non-commercial use with attribution).
