#!/usr/bin/env python3
"""Per-pixel textureness maps using the structure tensor's minimum eigenvalue.

For each pixel: can a small window around it be localized uniquely?
  plain region  -> both eigenvalues small -> score ~ 0
  single edge   -> one large, one small   -> score small
  texture/corner-> both large             -> score large
Same quantity as the Shi-Tomasi corner detector.
"""
import argparse, glob, json, os
import cv2
import numpy as np

EXTS = (".png", ".jpg", ".jpeg")


def list_images(folder):
    return sorted(f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(EXTS))


def to_unit_float(img):
    maxval = np.iinfo(img.dtype).max if np.issubdtype(img.dtype, np.integer) else 1.0
    return img.astype(np.float32) / maxval


def min_eigen_textureness(gray, win, contrast_eps=None, norm_power=2.0):
    ix = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    iy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    if contrast_eps is not None:
        mu = cv2.boxFilter(gray, -1, (win, win))
        d = (mu + contrast_eps) ** (norm_power / 2.0)
        ix, iy = ix / d, iy / d
    sxx = cv2.boxFilter(ix * ix, -1, (win, win))
    syy = cv2.boxFilter(iy * iy, -1, (win, win))
    sxy = cv2.boxFilter(ix * iy, -1, (win, win))
    half_trace = 0.5 * (sxx + syy)
    root = np.sqrt(np.maximum(0.25 * (sxx - syy) ** 2 + sxy ** 2, 0))
    return np.maximum(half_trace - root, 0)


def load(path, mask_path, downscale):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    mask = None
    if img.shape[2] == 4:
        mask = to_unit_float(img[:, :, 3]) > 0.5
        img = img[:, :, :3]
    elif mask_path is not None:
        m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = to_unit_float(m) > 0.5
    rgb = to_unit_float(img)
    if downscale > 1:
        h, w = rgb.shape[:2]
        size = (w // downscale, h // downscale)
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        if mask is not None:
            mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    return rgb, mask


def visualize(rgb, score, mask, tau):
    bgr = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    log = np.log10(score + 1e-10)
    lo, hi = np.percentile(log, [1, 99])
    norm = np.clip((log - lo) / max(hi - lo, 1e-6), 0, 1)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    overlay = bgr.copy()
    low = score < tau
    if mask is not None:
        low &= mask
    overlay[low] = (0.5 * overlay[low] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
    return np.hstack([bgr, heat, overlay])


def pct(values):
    return {f"p{p}": float(v) for p, v in zip([5, 25, 50, 75, 95], np.percentile(values, [5, 25, 50, 75, 95]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder of input images")
    ap.add_argument("--mask_dir", default=None, help="optional folder of masks (used if images have no alpha)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--win", type=int, default=7, help="window size in pixels (matching-window scale)")
    ap.add_argument("--downscale", type=int, default=1, help="2 matches 2DGS training at -r 2")
    ap.add_argument("--tau", type=float, default=None, help="low-texture threshold; default = 25th percentile inside mask")
    ap.add_argument("--contrast_eps", type=float, default=None, help="if set, divide gradients by local mean brightness + eps (contrast-normalized, like NCC)")
    ap.add_argument("--norm_power", type=float, default=2.0, help="with --contrast_eps: 2 = divide by brightness^2 (contrast), 1 = divide by brightness (noise-normalized)")
    ap.add_argument("--vis_every", type=int, default=5, help="save a visualization for every Nth image")
    args = ap.parse_args()

    images = list_images(args.images)
    if not images:
        raise SystemExit(f"No images found in {args.images}")
    masks = list_images(args.mask_dir) if args.mask_dir and os.path.isdir(args.mask_dir) else []
    if masks and len(masks) != len(images):
        print(f"WARNING: {len(masks)} masks vs {len(images)} images, ignoring mask folder")
        masks = []

    os.makedirs(os.path.join(args.out, "scores"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "vis"), exist_ok=True)

    data, inside, everything = [], [], []
    for i, path in enumerate(images):
        rgb, mask = load(path, masks[i] if masks else None, args.downscale)
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        score = min_eigen_textureness(gray, args.win, args.contrast_eps, args.norm_power)
        name = os.path.splitext(os.path.basename(path))[0]
        np.save(os.path.join(args.out, "scores", f"{name}.npy"), score.astype(np.float32))
        everything.append(score[::4, ::4].ravel())
        if mask is not None:
            inside.append(score[mask][::10])
        data.append((name, rgb, score, mask))
    print(f"Processed {len(images)} images at {data[0][1].shape[1]}x{data[0][1].shape[0]} | masks: {'yes' if inside else 'no'}")

    everything = np.concatenate(everything)
    inside = np.concatenate(inside) if inside else None
    ref = inside if inside is not None else everything
    tau, tau_source = (args.tau, "user") if args.tau is not None else (float(np.percentile(ref, 25)), "auto: 25th percentile inside mask")

    for i, (name, rgb, score, mask) in enumerate(data):
        if i % args.vis_every == 0:
            cv2.imwrite(os.path.join(args.out, "vis", f"{name}.png"), visualize(rgb, score, mask, tau))

    summary = {
        "num_images": len(images), "resolution_wh": [data[0][1].shape[1], data[0][1].shape[0]],
        "window": args.win, "contrast_eps": args.contrast_eps, "norm_power": args.norm_power, "downscale": args.downscale, "tau": tau, "tau_source": tau_source,
        "percentiles_all_pixels": pct(everything),
        "percentiles_inside_mask": pct(inside) if inside is not None else None,
        "low_texture_fraction_inside_mask": float((inside < tau).mean()) if inside is not None else None,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
