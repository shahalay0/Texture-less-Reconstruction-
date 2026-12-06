# CLAUDE.md: Textureless 3D Reconstruction project (complete handoff)

This file is the full memory of the project: goal, every step, every error and its fix, every decision and why,
all results, and the future plan. It was written for a teammate (and their Claude) taking over.
If you are Claude: read this whole file before acting. Where it gives exact commands or settings, use them as given.
Never re-tune a fixed setting on test results (see "Fairness rules").

Project dates: started 2026-11-30, experiments finished 2026-12-02, handoff written 2026-12-05.
Course: open-ended class final project, topic "handling textureless imagery in 3D dense reconstruction".
Team of 4; deadline about two weeks after 2026-11-30.
Repo: https://github.com/shahalay0/Texture-less-Reconstruction- (private; ask the owner for access).

---------------------------------------------------------------------------------------------------------------------

## 0. Status in one screen

DONE:
- Environment + full 2DGS pipeline (train -> mesh -> official DTU evaluation), reproducible scripts.
- Faithful 2DGS baseline on 8 DTU scans (0.778 mm mean Chamfer vs 0.811 mm in the paper).
- Texture measure (noise-normalized structure tensor) + ranking of all 15 DTU scans; predicts 2DGS error (Spearman 0.79).
- Our method: texture-gated StableNormal normal prior inside 2DGS training (patch to train.py).
- DTU: 8 method runs (uniform vs gated prior, 4 scans) + held-out scan69 + lambda tuning + post-hoc fusion ablation.
- Replica controlled experiment: 1 room, 4 texture levels (100/30/10/0%), 3 conditions = 12 runs, all evaluated.
- Figures, tables, mesh error renders, GIFs. Report draft written (Claude Doc; export to PDF/Word from its UI).
- Backup: code + report_assets pushed to GitHub.

NOT DONE (optional, see section 13):
- Slides. Repo README. Reference checking in the report.
- Repeated runs (noise estimate). Region-wise metrics. Depth priors during training. Real indoor scenes (ETH3D).

HEADLINE RESULTS:
- DTU: gated prior beats uniform prior on all 5 scans tested; ties plain 2DGS on average (0.764 vs 0.759 mm);
  helps on hard scan83 (-8%) and held-out scan69 (-13%).
- Replica: removing texture raises 2DGS Chamfer 11.98 -> 17.09 cm (+43%); priors cut mean error 15.26 -> 10.84 cm
  (gated, -29%) / 11.35 cm (uniform, -26%).
- Post-hoc monocular depth fusion (training-free) hurts on all 8 DTU scans; gating limits the damage.
- Normal priors make plain walls flat but leave them at the wrong distance (10+ cm): orientation is fixed, position is not.

---------------------------------------------------------------------------------------------------------------------

## 1. Goal and story

Problem: multi-view reconstruction matches the same patch across photos. On plain (textureless) surfaces every
depth looks equally photo-consistent, so geometry is unconstrained (holes, floaters, bumps).

Idea: monocular geometric priors (a network predicting normals or depth from one image) know walls are flat, but
blur detail where photos are already reliable. So apply the prior ONLY where the image lacks texture:
weight the prior loss per pixel by a gate w = exp(-s / tau), s = texture score.

Baseline method: 2D Gaussian Splatting (2DGS, Huang et al. SIGGRAPH 2024), repo github.com/hbb1/2d-gaussian-splatting.

Story of the results (use this framing in report/slides):
1. Texture predicts failure (DTU correlation; Replica controlled sweep).
2. Priors must act during training (post-hoc fusion always hurts).
3. Priors help in proportion to how textureless a scene is (large gains on Replica, neutral on DTU objects).
4. Gating is the safer way to apply priors: never loses badly, robust to lambda, protects real geometry.
5. Remaining limitation: normal priors fix wall orientation, not wall position -> future work: depth priors in training.

---------------------------------------------------------------------------------------------------------------------

## 2. Hardware and compute used (and lessons)

- Laptop: Windows + WSL2 Ubuntu 22.04, GTX 1650 4 GB, 32 GB RAM. ~60-95 min per 30k DTU run, ~30-36 min per Replica run.
  4 GB was enough for 2DGS training at -r 2 (DTU) and -r 1 (Replica 600x340).
- Colab free T4 (16 GB): ~27-29 min per 30k DTU run (17-18 it/s), ~14 min per Replica run (36-40 it/s).
- Colab lessons: free GPU quota runs out (hit after ~3-4 h/day); sessions disconnect mid-run (lost 2 of 6 runs once);
  a connected idle GPU runtime still burns quota -> Runtime -> "Disconnect and delete runtime" when done.
  Do NOT use multiple Google accounts to dodge limits (Colab FAQ forbids it). Each teammate's own account is fine.
- Google Drive of the owner is nearly full -> notebooks now keep outputs inside Colab and download to the laptop.
- Kaggle (~30 GPU h/week, background runs via "Save Version") was planned as backup but never set up.
- Macs cannot run 2DGS training (CUDA only). A Mac teammate can do CPU work (texture maps, rendering, writing)
  and train on Colab/Kaggle.

---------------------------------------------------------------------------------------------------------------------

## 3. Repository layout (~/textureless-recon)

```
textureless-recon/
  CLAUDE.md, PROMPTS.md, README.md
  scripts/
    setup_2dgs.sh               one-shot env setup (conda env tl2dgs, torch 2.1.2 cu118, CUDA 11.8, 2DGS build)
    run_dtu_scene.sh            DTU: train -> mesh -> official eval -> append results/dtu_results.csv
    eval_all_downloads.sh       DTU: evaluate Colab model zips "<tag>__scan<N>.zip" from Windows Downloads
    texture_map.py              per-pixel texture score (structure tensor), summaries, visualizations
    check_normal_convention.py  find axis convention of prior normals vs a trained 2DGS model (48 flips)
    fuse_depth.py, fuse_eval.sh Option B: training-free texture-gated depth fusion + eval (negative result)
    depth_priors.py             Depth Anything V2 Large depth for DTU scans (env depthenv)
    normal_priors.py            StableNormal-turbo on laptop (DOES NOT WORK on GTX 16xx: fp16 NaN; use Colab)
    render_replica.py           Open3D ray-cast renderer of Replica room0 at texture levels (+ --check)
    colmap_init.py              COLMAP known-pose triangulation -> points3d.ply init per render folder
    run_replica.sh              Replica: train -> mesh -> eval_replica.py -> results/replica_results.csv
    eval_replica.py             Replica metrics (Chamfer cm, F-score 2/5 cm), visibility-aware
    eval_replica_downloads.sh   Replica: evaluate Colab model zips "<tag>__t<level>.zip"
    diag_replica.py, diag_replica_depth.py   diagnostics (GT-vs-GT, true-depth TSDF, 2DGS depth error)
    make_figures.py             all plots + results/figures/tables.md
    render_figures_3d.py        mesh/error renders + GIFs (Open3D ray casting)
    render_flythrough_gray.py   gray-shaded flythrough GIF
    progress.sh                 live progress view for Replica runs
    drive_cleanup_check.py      compares a Drive listing with local copies
    make_handoff.sh             builds the handoff zips
  patches/2dgs_gated_prior.patch   ALL changes to 2DGS (method + bug fixes), apply with git apply
  notebooks/                    Colab notebooks (training, priors, method runs)
  report_assets/                results CSVs, tables.md, all figures/GIFs (backed up in git)
  third_party/2d-gaussian-splatting/   upstream 2DGS clone (not in git; re-clone + apply patch)
  data/                         datasets (not in git)
    dtu/DTU/scan*/               preprocessed DTU from 2DGS authors (images with alpha mask, mask/, sparse/, cameras.npz)
    dtu_gt/SampleSet/MVS Data/   official DTU ground truth; Points/stl moved inside; symlink dtu_gt/MVSData
    replica/                     room0 mesh (cull_replica_mesh/room0.ply), room0/traj.txt, 1 sample frame+depth
    replica_render/room0_tXXX/   our renders: images/, depth/*.npy, transforms_train.json, points3d.ply (COLMAP), colmap/
  priors/
    stablenormal/scan*/          StableNormal normals for DTU (float16 .npy, (3,H,W), raw model convention)
    stablenormal_replica/tXXX/   StableNormal normals for Replica renders
    depth/scan*/                 Depth Anything V2 depth for DTU (Option B only)
  results/                      everything produced (not in git; tables + figures copied to report_assets/)
```

Machine-specific paths to fix on a new machine:
- Windows Downloads path is hard-coded as /mnt/c/Users/Admin/Downloads in: eval_all_downloads.sh,
  eval_replica_downloads.sh, drive_cleanup_check.py, make_handoff.sh. Fix with:
  `WINUSER=$(cmd.exe /c "echo %USERNAME%" 2>/dev/null | tr -d '\r'); grep -rl "/mnt/c/Users/Admin" scripts | xargs sed -i "s#/mnt/c/Users/Admin#/mnt/c/Users/$WINUSER#g"`
- Conda base: scripts use `conda info --base` with fallback $HOME/yes (the owner's Miniconda was accidentally installed at ~/yes). Harmless.
- TORCH_CUDA_ARCH_LIST="7.5" in setup is for GTX 16xx/RTX 20xx/T4. Use 8.6 (RTX 30xx), 8.9 (RTX 40xx), 8.0 (A100), 12.0 (RTX 50xx) or remove the line.
- All scripts assume the project lives at ~/textureless-recon.

---------------------------------------------------------------------------------------------------------------------

## 4. Environment setup from scratch (WSL2 Ubuntu or native Linux with NVIDIA GPU)

Use WSL2 on Windows if native Linux has NVIDIA driver trouble (it crashed on the owner's laptop before).
Never work under /mnt/c in WSL (very slow); use ~.

### 4.1 Main env `tl2dgs` (2DGS)
`bash scripts/setup_2dgs.sh` does all of this (re-runnable, skips done steps):
- apt: git wget build-essential ninja-build; gcc-11 if system gcc > 11 (CUDA 11.8 needs <= 11).
- conda env tl2dgs, python 3.10.
- torch==2.1.2 torchvision==0.16.2 from https://download.pytorch.org/whl/cu118
- conda install -c nvidia/label/cuda-11.8.0 cuda-toolkit (gives nvcc inside the env)
- pip: "setuptools<70" wheel "numpy<2" plyfile tqdm opencv-python "open3d==0.18.0" trimesh scikit-image mediapy lpips
- clone https://github.com/hbb1/2d-gaussian-splatting --recursive into third_party/
- build: CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST=7.5 pip install --no-build-isolation submodules/diff-surfel-rasterization submodules/simple-knn
Then (NOT in setup script):
```
cd ~/textureless-recon/third_party/2d-gaussian-splatting && git apply ~/textureless-recon/patches/2dgs_gated_prior.patch
pip install scikit-learn scipy matplotlib gdown
```
The patch contains: our prior loss + args, the np.byte -> np.uint8 loader fix, the evaluate_single_scene.py
`parseradd_argument` typo fix. If git apply fails (upstream changed), check out the upstream commit recorded in the
handoff MANIFEST.txt, or apply by hand (section 6.4 describes every change).

### 4.2 Second env `depthenv` (Depth Anything V2, StableNormal) - keep separate so 2DGS never breaks
```
conda create -n depthenv python=3.11 && conda activate depthenv
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate pillow numpy diffusers
pip install -U torchvision     # REQUIRED: transformers upgrades torch, leaving torchvision mismatched
```
StableNormal does NOT work on GTX 16xx GPUs (fp16 overflow -> every normal map NaN). Generate normals on Colab.

### 4.3 COLMAP
Owner has COLMAP 3.9.1 with CUDA built in WSL (/usr/local/bin/colmap). Any COLMAP >= 3.8 works for colmap_init.py
(it uses CPU SIFT: --SiftExtraction.use_gpu 0, and QT_QPA_PLATFORM=offscreen).

### 4.4 Sanity checks after setup
- `python -c "import torch, diff_surfel_rasterization, simple_knn._C; print(torch.cuda.is_available())"` -> True
- Open3D TSDF test: Open3D 0.20 silently produced EMPTY meshes; 0.18.0 works. If a mesh has 0 vertices, check the Open3D version.

---------------------------------------------------------------------------------------------------------------------

## 5. Data (how to get each piece)

1. DTU preprocessed (from 2DGS authors' Drive folder https://drive.google.com/drive/folders/1SJFgt8qhQomHX55Q4xSvYE2C6-8tFll9):
   file dtu.tar.gz (3.3 GB), Drive id 1ODiOu72tAGPTnhVn0cFZ9MvymDgcoHxQ:
   `cd ~/textureless-recon/data/dtu && gdown 1ODiOu72tAGPTnhVn0cFZ9MvymDgcoHxQ -O dtu.tar.gz && tar -xzf dtu.tar.gz`
   (new gdown has no --fuzzy flag; pass the id). 15 scans: 24 37 40 55 63 65 69 83 97 105 106 110 114 118 122.
   Images 1554x1162 RGBA (mask in alpha), trained at -r 2 = 777x581.
2. DTU ground truth (official, ~13 GB): browsers block these http links; use wget:
   ```
   mkdir -p data/dtu_gt && cd data/dtu_gt
   wget -c http://roboimagedata2.compute.dtu.dk/data/MVS/SampleSet.zip
   wget -c http://roboimagedata2.compute.dtu.dk/data/MVS/Points.zip
   unzip -q SampleSet.zip && unzip -q Points.zip
   mkdir -p "SampleSet/MVS Data/Points/stl" && mv -n Points/stl/* "SampleSet/MVS Data/Points/stl/"
   ln -sfn "$PWD/SampleSet/MVS Data" MVSData      # the space in "MVS Data" breaks 2DGS's eval script
   ```
   Always pass --DTU ~/textureless-recon/data/dtu_gt/MVSData.
3. Replica room0: the official NICE-SLAM server (cvg-data.inf.ethz.ch) timed out, so we used the Hugging Face mirror
   voviktyl/Replica-SLAM (third-party mirror) and only 4 files:
   ```
   python -c "from huggingface_hub import hf_hub_download as d
   for f in ['cull_replica_mesh/room0.ply','room0/traj.txt','room0/results/frame000000.jpg','room0/results/depth000000.png']:
       d('voviktyl/Replica-SLAM', f, repo_type='dataset', local_dir='data/replica')"
   ```
   Mesh: 954,492 vertices with vertex colors, room 7.8 x 4.7 x 2.8 m (z up). traj.txt: 2000 camera-to-world 4x4 poses (OpenCV).
   Camera: 1200x680, fx=fy=600, depth png scale 6553.5.
4. Everything else (renders, priors, models) is in the handoff zips, or regenerate with the scripts.

---------------------------------------------------------------------------------------------------------------------

## 6. Pipelines (exact commands)

All from ~/textureless-recon with `conda activate tl2dgs` unless noted.

### 6.1 DTU baseline (official 2DGS settings, read from scripts/dtu_eval.py)
`bash scripts/run_dtu_scene.sh <scan> [tag] [iterations] [extra train args]`
- train: -r 2 --depth_ratio 1.0 --lambda_dist 1000 --test_iterations -1, 30000 iterations
- mesh (render.py): --skip_train --skip_test --depth_ratio 1.0 --num_cluster 1 --voxel_size 0.004 --sdf_trunc 0.016 --depth_trunc 3.0
- eval: scripts/eval_dtu/evaluate_single_scene.py (culls with masks, transforms to DTU world coords) -> last line "acc comp chamfer" (mm)
- appends tag,scan,iterations,accuracy_mm,completeness_mm,chamfer_mm,train_min,date to results/dtu_results.csv
Colab: notebooks/2dgs_dtu_colab.ipynb trains only (Open3D meshing is broken on Colab's Python); download the zip,
evaluate on the laptop with scripts/eval_all_downloads.sh (zip name must be <tag>__scan<N>.zip).

### 6.2 Texture maps
`python scripts/texture_map.py --images data/dtu/DTU/scan<N>/images --mask_dir data/dtu/DTU/scan<N>/mask --out results/texture_nn/scan<N> --downscale 2 --contrast_eps 0.02 --norm_power 1 --tau 1.2163521751062945e-04`
- outputs scores/*.npy (float32, H x W at training size), vis/*.png (photo | heatmap | magenta low-texture overlay), summary.json
- Replica: same without --mask_dir and --downscale (renders are already training size), out results/texture_replica/tXXX
- Three versions were tried (section 9, day 1): absolute (dark = plain, wrong), contrast-normalized (/brightness^2, amplifies
  noise in dark areas), noise-normalized (/brightness, --norm_power 1): CHOSEN.
- tau = 1.2163521751062945e-04 = 25th percentile of scan105 in-mask scores (noise-normalized). Fixed for every scene.

### 6.3 Normal priors (StableNormal-turbo) - on Colab T4
notebooks/priors_stablenormal_colab.ipynb. Key points:
- Do NOT `pip install git+https://github.com/Stable-X/StableNormal.git` (pinned deps -> pip builds old pandas from source for 20+ min, fails).
  Instead: `pip install diffusers accelerate gdown` + `torch.hub.load("Stable-X/StableNormal", "StableNormal_turbo", trust_repo=True)`.
- Newer diffusers moved diffusers.models.controlnet -> alias before loading:
  `sys.modules["diffusers.models.controlnet"] = importlib.import_module("diffusers.models.controlnets.controlnet")`
- Resize image to training size, predict, resize back, n = rgb/255*2-1, normalize, save float16 (3,H,W) .npy named after the image.
- ~0.8-1.3 s/image on T4. Check for broken maps (all pixels = (-0.577,-0.577,-0.577)) after download.
- Axis convention: run scripts/check_normal_convention.py against a trained 2DGS model. Result on BOTH datasets: `-x-y-z`
  (DTU mean cos 0.952, 88% within 25 deg; Replica 0.841, 60%; runner-up 0.67 / 0.33).
  Pass it as `--prior_flip=-x-y-z` WITH the "=" (argparse treats "-x-y-z" as a flag otherwise).

### 6.4 Our method: the 2DGS patch (patches/2dgs_gated_prior.patch)
arguments/__init__.py (OptimizationParams) new options:
`lambda_prior=0.0, prior_dir="", prior_gate="texture" (or "uniform"), texture_dir="", gate_tau=1.2163521751062945e-04, prior_flip="+x+y+z", prior_start=0`
train.py:
- load_priors(cams, opt): per camera loads prior .npy, applies flip, resizes if needed, mask = gt_alpha_mask (or ones),
  gate g = 1 (uniform) or exp(-score/gate_tau) (texture); stores (normals fp16, g*mask fp16, n_mask_pixels) on CPU.
- after the dist_loss line:
  ```
  n_view = (rend_normal.permute(1,2,0) @ viewpoint_cam.world_view_transform[:3,:3]).permute(2,0,1)   # world -> camera
  prior_error = 1 - (n_view * n_prior).sum(dim=0, keepdim=True)
  prior_loss = opt.lambda_prior * (gate * prior_error).sum() / n_pix      # divide by ALL mask pixels (fair vs uniform)
  total_loss = loss + dist_loss + normal_loss + prior_loss
  ```
- progress bar shows "prior=".
Run with prior:
`bash scripts/run_dtu_scene.sh 65 texture_l0.1 30000 --lambda_prior 0.1 --prior_dir $PWD/priors/stablenormal/scan65 --prior_gate texture --texture_dir $PWD/results/texture_nn/scan65/scores --prior_flip=-x-y-z`
(uniform: --prior_gate uniform, no texture_dir). Check the log for "[prior] loaded N normal priors".

### 6.5 Option B (training-free depth fusion) - NEGATIVE RESULT
- depth: `conda activate depthenv && python scripts/depth_priors.py 105 69 65 ...` (Depth Anything V2 Large, ~1.2 s/img on GTX 1650)
- `bash scripts/fuse_eval.sh <scan> <model_dir> <baseline|gated|uniform> [tau_mult] [tag]`
- fuse_depth.py: renders 2DGS depth per view, robust affine fit of prior to 2DGS depth on textured in-mask pixels,
  tries depth and inverse-depth readings, blends w*prior + (1-w)*2DGS, TSDF fusion. baseline mode reproduced 0.64011 vs 0.64013 mm.

### 6.6 Replica controlled experiment
1. Render: `python scripts/render_replica.py --check` (must report ~1.6 mm median depth diff vs Replica's depth),
   then `python scripts/render_replica.py --levels 1.0,0.3,0.1,0.0 --frames 0:1000:10`
   (100 frames, 600x340, f=300, 2x supersampling, two ceiling point lights with shadows + ambient 0.35, noise sigma 0.01,
   albedo = mean + t*(color - mean); outputs NeRF-synthetic format that 2DGS reads directly).
2. Texture maps (6.2). 3. Normal priors on Colab (zip images, upload, notebook cell, download). 
4. Init: `python scripts/colmap_init.py data/replica_render/room0_t100 ... _t000` (known-pose triangulation; points: 5989/4265/3634/3478).
5. Train/eval: `bash scripts/run_replica.sh <100|030|010|000> <tag> [prior args]`
   - train: -r 1 --depth_ratio 1.0 --lambda_dist 100 (authors' stated real-scene value), 30k it
   - mesh: --num_cluster 1 --voxel_size 0.01 --sdf_trunc 0.04 --depth_trunc 6.0 (meters)
   - eval_replica.py: 1M points per mesh; completeness uses GT points visible in >=1 view (depth test 3 cm);
     accuracy against the FULL GT mesh; reconstruction cropped to camera frustums (floaters still count).
     Upper bound (true depth fused with same settings): 0.77 / 0.70 cm.
   - Colab variant: notebooks/method_runs_colab.ipynb Replica cells; evaluate with scripts/eval_replica_downloads.sh (<tag>__t<level>.zip).
6. Progress: `bash scripts/progress.sh` (refreshes every 30 s).

### 6.7 Figures
`python scripts/make_figures.py; python scripts/render_figures_3d.py; python scripts/render_flythrough_gray.py`
-> results/figures (copy to report_assets/ and commit).

---------------------------------------------------------------------------------------------------------------------

## 7. Fixed settings (do not change for the existing comparisons)

| setting | value | where it came from |
|---|---|---|
| prior weight lambda | 0.1 (both uniform and gated) | scan69 7k tuning, fixed rule |
| gate tau | 1.2163521751062945e-04 | 25th pct of scan105 (image statistics only) |
| gate function | w = exp(-s/tau) | design |
| texture measure | 7x7 structure tensor min eigenvalue, grads / (local mean + 0.02) | visual comparison of 3 variants |
| prior normals | StableNormal-turbo, flip -x-y-z | convention check |
| prior start | iteration 0 | design |
| DTU 2DGS | official dtu_eval.py settings | authors |
| Replica 2DGS | lambda_dist 100, -r 1; mesh voxel 1 cm, sdf_trunc 4 cm, depth_trunc 6 m | authors' TnT values scaled to meters |
| Replica init | COLMAP known-pose triangulation | random init failed (section 10) |
| DTU test scans | 65, 83 (textureless), 24, 55 (textured); scan69 held-out | texture ranking, fixed before runs |

Fairness rules (keep them): tune only on held-out scenes; fix scene selection and settings before results; same
settings for uniform and gated; report failed runs (scan40 laptop run, random-init Replica baseline) instead of hiding them.

---------------------------------------------------------------------------------------------------------------------

## 8. All results

### 8.1 DTU baseline reproduction (Chamfer mm) and texture
| scan | low-texture % | ours | paper | authors' reproduction |
|---|---|---|---|---|
| 55 | 1.0 | 0.414 | 0.39 | 0.37 |
| 40 | 2.6 | 0.355 (Colab rerun) | 0.39 | 0.33 |
| 105 | 25.0 | 0.640 | 0.76 | 0.67 |
| 24 | 26.9 | 0.492 | 0.48 | 0.46 |
| 63 | 42.0 | 1.011 | 1.01 | 0.95 |
| 83 | 45.6 | 1.279 | 1.36 | 1.25 |
| 97 | 50.8 | 1.177 | 1.27 | 1.24 |
| 65 | 68.1 | 0.852 | 0.83 | 0.86 |
| mean | | 0.778 | 0.811 | |
Other scans' low-texture %: 69 41.4, 110 35.9, 114 25.1, 122 24.8, 106 23.9, 118 21.1, 37 7.4.
Correlation low-texture % vs Chamfer: ours rho 0.79 (p 0.02, 8 scans); paper rho 0.67 (p 0.006, 15); authors' repro rho 0.75 (p 0.001).
scan69 baseline: 0.822 (paper 0.81).

### 8.2 DTU method comparison, 30k, lambda 0.1 (Chamfer mm)
| scan | 2DGS | uniform | gated |
|---|---|---|---|
| 65 | 0.852 | 0.975 | 0.896 |
| 83 | 1.279 | 1.209 | 1.182 |
| 24 | 0.492 | 0.590 | 0.538 |
| 55 | 0.414 | 0.463 | 0.441 |
| mean | 0.759 | 0.809 | 0.764 |
| 69 held-out | 0.822 | 0.763 | 0.716 |

### 8.3 scan69 lambda tuning, 7k iterations (Chamfer mm); no prior 1.187
| lambda | uniform | gated |
|---|---|---|
| 0.1 | 0.860 | 0.892 |
| 0.5 | 0.938 | 0.898 |
| 2.0 | 1.177 | 0.986 |
Also scan105 at 7k: no prior 1.113, uniform 0.751, gated 0.779.

### 8.4 Option B post-hoc depth fusion (Chamfer mm)
| scan | 2DGS | gated fusion | uniform fusion |
|---|---|---|---|
| 55 | 0.41 | 0.44 | 3.36 |
| 40 | 0.35 | 0.44 | 2.15 |
| 105 | 0.64 | 1.01 | 2.77 |
| 24 | 0.49 | 1.15 | 4.19 |
| 63 | 1.01 | 1.97 | 2.80 |
| 83 | 1.28 | 1.68 | 3.41 |
| 97 | 1.18 | 2.22 | 5.52 |
| 65 | 0.85 | 1.46 | 2.66 |
| mean | 0.78 | 1.30 | 3.36 |
Aligned monocular depth error 0.87% median (several mm). Gated replaced 14.3% of object pixels on scan105.

### 8.5 Replica (room0, 100 views)
Pipeline stats: low-texture pixels 84.7 / 91.5 / 92.9 / 93.1 %; COLMAP points 5989 / 4265 / 3634 / 3478 (100/30/10/0 %).
Chamfer cm (F-score at 5 cm):
| texture | 2DGS | uniform | gated |
|---|---|---|---|
| 100% | 11.98 (45.8) | 8.62 (60.5) | 8.22 (61.7) |
| 30% | 14.83 (38.6) | 14.15 (44.7) | 10.67 (48.7) |
| 10% | 17.13 (34.5) | 10.43 (50.8) | 12.47 (43.9) |
| 0% | 17.09 (34.9) | 12.18 (46.2) | 12.00 (43.9) |
| mean | 15.26 (38.5) | 11.35 (50.6) | 10.84 (49.6) |
At 30%: uniform accuracy 9.23 / completeness 19.06 cm (lost geometry); gated 9.94 / 11.40; 2DGS 16.88 / 12.77.
Random-init baseline at 100%: 13.70 cm (excluded; documented).
All raw numbers: report_assets/dtu_results.csv and replica_results.csv.

---------------------------------------------------------------------------------------------------------------------

## 9. Chronological log (what we did and why)

Day 1 (2026-11-30)
- Chose 2DGS as baseline (accurate surfaces, official DTU eval). Planned DTU + controlled Replica.
- WSL2 setup; setup_2dgs.sh written; fixed pkg_resources, Open3D, paths (section 10).
- 7k test on scan105 -> pipeline works (2.16 mm at 7k with auto mesh settings; not comparable).
- Downloaded DTU GT; fixed "MVS Data" space and eval typo; read official settings from scripts/dtu_eval.py.
- Built run_dtu_scene.sh; laptop scan24 (0.49 mm) and Colab scan105/65 baselines match the paper.
- Texture measure: 3 variants compared visually on scan105 -> noise-normalized chosen. Ranked 15 scans; picked 8.
- Found correlation with paper numbers (rho 0.67-0.75). Designed gated normal prior; chose StableNormal
  (its paper already used it on 2DGS DTU = our uniform baseline; our novelty = the gate).
- Generated StableNormal priors on Colab (fixed install + diffusers alias). Wrote and applied the train.py patch.
- Convention check -> -x-y-z (mean cos 0.952). 7k functional test OK.
- Overnight: 7k controls on scan105 (no prior 1.113, uniform 0.751, gated 0.779) + baselines 40, 55, 97, 83.

Day 2 (2026-12-01)
- scan40 laptop run diverged (15.7 mm, 1.08M Gaussians, loss 0.091, distortion 12-20x higher by 7k). Data fine.
  Colab rerun healthy: 0.355 mm. Diagnosed as one-off early divergence.
- scan63 baseline 1.011 (laptop). Colab hit GPU quota once.
- lambda tuning on held-out scan69 (7 runs at 7k): uniform best at 0.1, gated best at 0.1; uniform collapses at large lambda.
- Option B (training-free depth fusion) tried because training-time results were mixed at 7k and compute was tight:
  Depth Anything V2 priors on laptop (separate env), sanity check reproduced baseline exactly, then gated/uniform
  fusion made every scan worse -> documented as negative result.
- scan69 30k check: gated 0.716 < uniform 0.763 < 2DGS 0.822 -> went back to training-time prior as main method.
- Overnight: 8 main runs (65, 83, 24, 55 x uniform/gated). Result: gated beats uniform everywhere; ties 2DGS on average.

Day 3 (2026-12-02)
- Replica: Blender download blocked (403) and Ubuntu's Blender is 3.0.1 -> wrote an Open3D ray-cast renderer instead
  (simpler, exact depth, full lighting control). Camera check 1.6 mm. Rendered 4 levels.
- StableNormal on GTX 1650 produced NaN everywhere -> normals on Colab (0 broken).
- First Replica baseline (random init) 13.7 cm; diagnostics: eval upper bound 0.7 cm OK; GT-vs-GT exposed an
  accuracy-metric flaw (fixed: accuracy vs full GT); 2DGS depth 7.4 cm off, almost always too close = floaters;
  PSNR 38 dB. Switched to COLMAP known-pose init (standard for 2DGS) -> 12.0 cm.
  Interpretation: real rooms are mostly plain walls even at 100% texture (85% low-texture pixels).
- Gated test at 100%: 8.22 cm (-31%) -> green light for remaining 11 runs (split laptop + Colab; Colab disconnected
  after 4, laptop finished the rest). Full table in 8.5.
- Figures, mesh error renders (revealed flat-but-misplaced walls), GIFs, report draft, GitHub push.

---------------------------------------------------------------------------------------------------------------------

## 10. Errors met and fixes (search here first when something breaks)

| symptom | cause | fix |
|---|---|---|
| `ModuleNotFoundError: pkg_resources` building 2DGS extensions | new setuptools vs torch 2.1.2 | `pip install "setuptools<70"` |
| gcc too new for CUDA 11.8 | Ubuntu 24.04 gcc 13 | install gcc-11, export CC=gcc-11 CXX=g++-11 |
| mesh "0 vertices" / Write PLY failed | Open3D 0.20 TSDF broken | `pip install open3d==0.18.0` (o3d_test.py flat-wall test) |
| command chain stopped silently after training | `tee` into missing folder; `&&` chain | mkdir results first; scripts use `set -eo pipefail` |
| `eval.py: unrecognized arguments: Data` | space in "MVS Data", unquoted path in os.system | symlink dtu_gt/MVSData |
| evaluate_single_scene.py crash | upstream typo `parseradd_argument` | sed fix (in patch) |
| `gdown: unrecognized arguments: --fuzzy` | new gdown | pass the file id |
| DTU GT links do nothing in browser | http links blocked by browser | wget |
| "Could not find cuda drivers... GPU will not be used" on Colab | TensorFlow warning, not PyTorch | ignore |
| no progress bar in Colab | %%bash buffers tqdm | use `!` / get_ipython().system |
| Open3D broken on Colab (py3.12/3.13) | no working wheels | train only on Colab; mesh+eval on laptop |
| StableNormal pip install runs 20 min then fails on pandas | pinned old deps | torch.hub + `pip install diffusers accelerate` |
| `No module named diffusers.models.controlnet` | module moved in new diffusers | sys.modules alias (6.3) |
| `--prior_flip: expected one argument` | value starts with "-" | `--prior_flip=-x-y-z` |
| "Could not recognize scene type!" + 0 MB zips (Colab) | scene_dir() matched texture/ folder named scanN | glob only */DTU/scanN; fail if no point_cloud |
| Colab "connecting" forever / usage limit | free GPU quota | wait ~1 day, laptop, Kaggle |
| `operator torchvision::nms does not exist` | transformers upgraded torch, torchvision stale | `pip install -U torchvision` in depthenv |
| StableNormal maps all identical (-0.577,...) + "invalid value encountered in cast" | fp16 NaN on GTX 16xx | run on Colab T4 |
| Blender download 403 | blender.org blocks non-browser downloads | apt blender 3.0.1; finally not needed (Open3D renderer) |
| Replica ETH server timeout | server unreachable | HF mirror voviktyl/Replica-SLAM |
| `Cannot handle this data type: (1, 1, 3), |i1` | 2DGS Blender loader uses np.byte | np.uint8 (in patch) |
| `sample_points_uniformly(): incompatible function arguments` | Open3D 0.18 has no seed arg | o3d.utility.random.seed(0) |
| GT-vs-GT accuracy 3.6 cm | accuracy compared to visible-only GT | compare to full GT (fixed) |
| Replica baseline 13.7 cm, PSNR 38 dB, depth too close | random init -> floaters | COLMAP known-pose triangulation init |
| scan40 15.7 mm, sheets/curtains mesh | rare early divergence (distortion 0.02 by 7k) | rerun; check distort ~0.001-0.002 by 7k |
| Colab disconnect mid-queue | free tier | per-run download right after each run; resume missing runs |
| Drive full | 2 GB left | outputs stay in Colab, download directly; drive_cleanup_check.py |
| `git push` password rejected | GitHub needs a token | fine-grained PAT (Contents: read/write) as password |
| shell shows `>` after paste | pasted command cut off | Ctrl+C, paste shorter command |
| laptop runs stall overnight | Windows sleep | Settings -> Power -> Sleep: Never while plugged in |

---------------------------------------------------------------------------------------------------------------------

## 11. Interpretations to keep (and to say in the report)

- 7k vs 30k: before 7k, 2DGS's own normal loss is off, so any prior everywhere helps (uniform looked better at 7k).
  After 7k, 2DGS handles textured regions itself and an extra prior there smooths detail away (gated wins at 30k).
- DTU is only partly textureless and 2DGS is sub-mm there, so priors can mostly only hurt; Replica rooms are mostly
  plain, so priors help a lot.
- Post-hoc depth replacement fails because monocular depth (even aligned) is less precise than multi-view geometry,
  and per-view alignments disagree at fusion.
- Normal priors constrain orientation, not distance: walls end flat but 10+ cm off; textured objects are accurate.
  The picture frame is accurate at 100% texture and drifts at 0% = direct evidence of the texture effect.
- Shadows act as matchable texture at 0% (COLMAP still finds 3478 points). Limitation to mention.

## 12. Honest caveats
Single runs (Replica noise ~ +-2 cm judging by uniform 30% vs 10%); one synthetic room; tau from a test scan's
image statistics (not errors); lambda tuned at 7k; references in the report written from memory (verify).

---------------------------------------------------------------------------------------------------------------------

## 13. Future work: plans with concrete steps

### 13.1 Repeated runs (cheapest, strengthens gated vs uniform) - ~2-6 GPU h
Rerun Replica 30% and 10% (uniform + gated) 2 more times each with different seeds. 2DGS sets seeds in
utils/general_utils.safe_state (torch.manual_seed(0)); add a `--seed` arg or vary it via an env var, else reruns are
near-identical except GPU nondeterminism. Report mean +- std. Do NOT change lambda/tau.

### 13.2 Region-wise metrics - CPU, ~half a day
Split evaluation points into low- and high-texture surface: project each GT point into the views that see it,
average the texture score there, threshold with tau; compute accuracy/completeness per class. Expect priors to help
on low-texture points and gating to protect high-texture points. Implement as an option in eval_replica.py (and for DTU,
on the culled mesh in DTU world coords via cameras.npz).

### 13.3 Depth priors during training (fixes flat-but-misplaced walls) - main research extension
- Get Depth Anything V2 (or Metric3D v2) depth per view (scripts/depth_priors.py works; Replica: point it at renders).
- Per view, align scale+shift (inverse depth) to the projected COLMAP sparse points visible in that view (robust LS).
- Add loss: lambda_depth * mean over gated pixels of |1/D_render - a*P + b| (or log-depth L1), gate = same w.
  Code goes next to the normal prior in train.py (surf_depth from render_pkg).
- Tune lambda_depth on a held-out scene (e.g. Replica room1 or office0 with the same renderer), never on room0.
- Expected: wall distance error drops; check with the mesh error renders.

### 13.4 Real indoor scenes: ETH3D high-res multi-view (verify details on www.eth3d.net before starting)
Why: real photos + laser-scan ground truth + plain walls. Candidate indoor scenes (check the list on the site):
"office", "pipes", "kicker", "delivery_area", "electro", "terrains".
Steps:
1. Download the "high-res multi-view training" data for 1-2 indoor scenes: undistorted DSLR images + COLMAP-format
   calibration (cameras.txt / images.txt / points3D.txt) + laser scan ground truth (scan_clean/*.ply with an
   alignment file to the DSLR frame). Sizes: tens of images of ~6000x4000 per scene.
2. Arrange for 2DGS (COLMAP loader): <scene>/images/*.JPG + <scene>/sparse/0/{cameras,images,points3D}.txt
   (2DGS/3DGS read .txt). Train with -r 4 (or 8) for memory. Few images per scene = risk of sparse-view failure:
   check the baseline first.
3. Texture maps (no masks) + StableNormal normals at the training resolution (Colab) + convention check (expect -x-y-z).
4. Train 3 conditions with the SAME lambda 0.1 and tau (no retuning). Indoor mesh: voxel ~1-2 cm in scene units
   (check scale), depth_trunc a bit beyond the farthest wall.
5. Evaluate: ETH3D official "multi-view evaluation" tool (C++, github.com/ETH3D/multi-view-evaluation) on a point cloud
   sampled from the mesh, aligned to the scan; report accuracy/completeness/F1 at 2, 5, 10 cm.
Budget: ~1.5-2 days incl. setup; 2 scenes x 3 conditions = 6 runs.
ScanNet++ is an alternative (many real rooms) but needs an access application and large downloads.

### 13.5 Other
Feed-forward baselines (MASt3R / VGGT) on Replica levels; second Replica room; Kaggle setup for more GPU time.

---------------------------------------------------------------------------------------------------------------------

## 14. Handoff package (what the zips contain and how to restore)

Built by scripts/make_handoff.sh on the owner's laptop:
- textureless_handoff_core_<date>.zip:
  repo/ (git snapshot incl. scripts, patches, notebooks, report_assets, CLAUDE.md, PROMPTS.md),
  data/replica (room0 mesh + traj + sample), data/replica_render (4 levels: images, depth, transforms, points3d, colmap/tri),
  priors/ (StableNormal DTU 6 scans + Replica 4 levels; Depth Anything DTU 9 scans),
  results tables + texture summaries + figures, MANIFEST.txt (sizes, 2DGS upstream commit).
  NOT included (download/regenerate): DTU images (3.3 GB), DTU GT (13 GB), texture score .npy (regenerate in minutes).
- textureless_handoff_checkpoints_<date>.zip (optional): every trained model folder (latest point_cloud iteration +
  cfg_args + cameras.json) under results/. Meshes are not included: regenerate with render.py (mesh settings in 6.1/6.6).
Restore:
```
mkdir -p ~/textureless-recon && cd ~/textureless-recon
unzip /path/textureless_handoff_core_<date>.zip -d /tmp/h && cp -r /tmp/h/*/repo/. . && cp -r /tmp/h/*/{data,priors,results} .
unzip /path/textureless_handoff_checkpoints_<date>.zip -d /tmp/c && cp -r /tmp/c/*/results/. results/
bash scripts/setup_2dgs.sh   # then section 4.1 extras (patch, scikit-learn, scipy, matplotlib, gdown)
```
Then download DTU + GT (section 5) and regenerate texture scores (6.2) before any DTU prior run.
Model folders store absolute Colab/laptop paths in cfg_args; always pass -s with your local scene path (render.py honors it).
