# Prompts for teammates (paste into Claude)

Best tool: **Claude Code** (it reads CLAUDE.md automatically from the repo root and can run the commands).
Claude chat also works: create a Project, upload CLAUDE.md (and PROMPTS.md) as project knowledge, then paste a prompt.
Fill in the parts in <angle brackets>.

---

## 1. Onboarding (always first)

```
Read CLAUDE.md completely. Then give me, in under 15 lines:
1) what the project is and its main results,
2) what is finished and what is left,
3) the risks you see for running it on my machine.
My machine: <Windows + WSL2 / Linux / Mac>, GPU: <model and VRAM or "none">, disk free: <GB>.
Do not run anything yet. Ask me if something in CLAUDE.md is unclear.
```

## 2. Set up my machine from the handoff zip

```
I have the handoff zips at <path to textureless_handoff_core_*.zip> (and <checkpoints zip, if any>).
Following CLAUDE.md sections 4, 5 and 14: restore the project to ~/textureless-recon, set up the tl2dgs environment,
apply the 2DGS patch, fix the machine-specific paths (Windows username, TORCH_CUDA_ARCH_LIST for my GPU <model>),
and run the sanity checks in 4.4. Before each long download or install, tell me its size/time and wait for my OK.
Give me single chained commands and explain what each step does before I run it.
```

## 3. Verify the pipeline by reproducing one known number

```
Using CLAUDE.md section 6.1, reproduce the DTU scan24 baseline (expected Chamfer about 0.49 mm, paper 0.48).
First download DTU and the DTU ground truth (section 5) if missing. If my GPU is slow or has <4 GB, use the Colab
notebook instead and evaluate the downloaded model on my machine. Compare my number with CLAUDE.md section 8.1 and
tell me if anything is off.
```

## 4. Re-evaluate the handed-over checkpoints (no training needed)

```
The checkpoints zip is restored under ~/textureless-recon/results. Regenerate the meshes and re-evaluate
<DTU run(s), e.g. texture_l0.1 scan83 / all Replica runs> with the exact mesh settings in CLAUDE.md 6.1/6.6,
then compare with the tables in section 8. Report any difference larger than 0.01 mm (DTU) or 0.2 cm (Replica).
```

## 5. Future work: repeated runs (noise estimate)

```
Do CLAUDE.md section 13.1. Add a --seed option to 2DGS training (find where safe_state sets the seed), keep every
other setting fixed (lambda 0.1, tau, flip -x-y-z, Replica settings), and rerun Replica 30% and 10% for uniform and gated
with 2 new seeds each. Then report mean and std per cell and say whether gated vs uniform differences exceed the noise.
Plan GPU use across my laptop/Colab and tell me the total time first.
```

## 6. Future work: real indoor scenes (ETH3D)

```
Do CLAUDE.md section 13.4 for 1-2 indoor ETH3D high-res scenes. First check the current ETH3D website for the
exact download files, scene list and the evaluation tool, and confirm the sizes with me. Keep lambda = 0.1 and tau
fixed (no retuning on ETH3D). Steps: download -> arrange COLMAP format for 2DGS -> baseline run to check it works with
few views -> texture maps -> StableNormal normals on Colab -> convention check -> uniform and gated runs -> official
ETH3D evaluation. Write results into a new results/eth3d_results.csv and a short summary I can paste into the report.
```

## 7. Future work: depth priors during training

```
Do CLAUDE.md section 13.3. Design and implement a texture-gated depth prior in the 2DGS patch (next to the normal
prior), aligned per view to the COLMAP sparse points. Tune lambda_depth only on a held-out Replica room rendered with
scripts/render_replica.py (not room0). Then run it on Replica room0 at all 4 texture levels and compare with the
existing table in CLAUDE.md 8.5, focusing on the wall-distance error visible in the mesh error renders.
```

## 8. Region-wise metrics

```
Do CLAUDE.md section 13.2: add low-texture vs high-texture split metrics to scripts/eval_replica.py, re-evaluate the 12
Replica meshes, and make one table + one plot. Tell me if the result supports "priors help on plain surfaces, gating
protects textured ones".
```

## 9. Writing tasks

```
Using CLAUDE.md sections 1, 8, 11 and 12 and the figures in report_assets/figures, draft <the slides (12-15 slides,
10-minute talk) / the repo README / the limitations section>. Use only numbers from CLAUDE.md, and keep the honest
caveats (single runs, one synthetic room, normal priors do not fix wall distance).
```

## 10. When something breaks

```
I got this error while doing <step>: <paste the last 30 lines>. Check CLAUDE.md section 10 first; if it is listed,
apply that fix. If not, diagnose it step by step without changing any fixed experiment settings (section 7).
```
