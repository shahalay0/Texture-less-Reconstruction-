# Textureless 3D Reconstruction

Setup: bash scripts/setup_2dgs.sh (WSL2/Ubuntu)

Run one DTU scan: bash scripts/run_dtu_scene.sh <scan> [tag] [iterations]

Notes:
- Use open3d==0.18.0 (0.20 produces empty meshes)
- DTU ground truth path: data/dtu_gt/MVSData (symlink, avoids the space in 'MVS Data')
- Colab: training only, mesh + eval on laptop
