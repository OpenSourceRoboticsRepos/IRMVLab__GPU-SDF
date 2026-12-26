# GPU-SDF: replication notes

Code of "Leveraging Geometric Prior Uncertainty and Complementary Constraints for High-Fidelity Neural Indoor
Surface Reconstruction" (ICRA 2026, arXiv 2602.23926). It trains one neural signed distance field per indoor scene from
posed RGB images plus monocular depth and normal priors, and extracts a mesh. It builds on ND-SDF.

## Architecture
- `exp_runner.py`: training (DDP, needs `torchrun`), rendering, mesh extraction
- `models/system.py`: `ImplicitReconSystem`: sampling, volume rendering, normal deflection field, edge field, multi-view consistency
- `models/fields.py`: SDF (tiny-cuda-nn hash grid + MLP), colour and edge networks, density
- `models/hash_encoder/`: own CUDA hash encoder, JIT-compiled by `backend.py`; its use in `fields.py` is commented out
- `models/grid.py`: not imported by any other file; needs `helixsurf`, which is not in the repository
- `models/loss.py`: losses with prior uncertainty
- `dataset/base_dataset.py`: MonoSDF layout plus `TEED_field/`, `depth_uncer/`, `normal_x_uncer/`, `normal_y_uncer/`
- `evals/`: mesh scoring for Replica, ScanNet, ScanNet++
- `confs/`: one YAML file per dataset

## Docker (added for the replication)
- `Dockerfile`: CUDA 11.6, Python 3.8, torch 1.13.1, nerfacc 0.3.5, tiny-cuda-nn v1.6
- `docker/fetch_data.py <data>`: released Replica meshes (Google Drive) and the MonoSDF ground truth
- `docker/model_check.py`: imports, hash encoder gradients, one forward pass of the untrained model
- `docker/score_meshes.py`: runs `evals/replica_eval/evaluate.py` on the released meshes, compares with Table I
- `docker/run_demo.sh`: both checks; prints `[demo] RESULT: PASS|FAIL`

Build and run commands are in the header of `Dockerfile`. A CUDA GPU is needed. No training is run.
