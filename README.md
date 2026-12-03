# Extending REST3D for Deformable Objects

An experimental extension of [REST3D](https://shirleymaxx.github.io/REST3D/) that integrates Newton Physics to support rigid bodies and deformable objectscloth in scenes reconstructed from a single image.

## Overview

The original REST3D pipeline reconstructs and stabilizes rigid objects. This project investigates extending that pipeline to cloth while retaining its scene reconstruction and placement optimization framework.

## Modifications

- Extended the VLM scene-tree output with object physics types, materials and estimated physical properties.
- Replaced Isaac Gym with Newton Physics for the experimental stabilization stage.
- Added rigid collision proxies and particle-based cloth meshes using the VBD solver.
- Extended stability, velocity, penetration and layout losses to evaluate cloth particles.
- Implemented global joint CEM placement optimization and interactive replay with Viser.

## Installation

Follow the original REST3D `INSTALL.md` for reconstruction dependencies and configure `GEMINI_API_KEY` before running. The Newton stage uses a separate Python environment (`rest3d_newton`) with Newton, Warp, Trimesh, fast-simplification and Viser. A CUDA-capable GPU is recommended. The experimental environment used Newton 1.8.0.

## Quick start

Run from the repository root. Replace the input path with your image.

### 1. Reconstruct the scene

```bash
conda activate rest3d
INPUT=demo/custom_cartoon_simpson.jpeg
STEM=$(basename "${INPUT%.*}")
CUDA_VISIBLE_DEVICES=0 python scripts/infer_scenetree.py --image_folder "$INPUT"
CUDA_VISIBLE_DEVICES=0 python scripts/infer_scene3d.py --image_folder "$INPUT"
```

Outputs: `output/${STEM}/stage2/`, including canonical meshes and scene-tree metadata.

### 2. Optimize placement with Newton

```bash
conda activate rest3d_newton
PYTHONPATH="$(pwd):${PYTHONPATH}" CUDA_VISIBLE_DEVICES=0 \
python scripts/stable_scene_newton.py \
    --scene_dir "output/${STEM}/stage2" \
    --output_dir "output/${STEM}/stage3_newton"
```

Outputs include `initial_scene/`, `global_scene/` and `optimization_results.json`.

### 3. Replay the simulation

```bash
PYTHONPATH="$(pwd):${PYTHONPATH}" CUDA_VISIBLE_DEVICES=0 \
python scripts/replay_in_newton.py \
    --scene_dir "output/${STEM}/stage2" \
    --output_dir "output/${STEM}/stage3_newton" \
    --settle_steps 120 --viser
```

Open the URL printed by Viser to inspect the simulation. Replay starts from the optimized initial placement.

## Experiments and findings

| Experiment | Observation |
|---|---|
| Manually generated cloth | Clean regular meshes supported cloth motion under gravity. |
| Dense reconstructed T-shirt | 293,024 vertices and 586,008 triangles; expensive to simulate. |
| Mesh simplification | Reduced to 5,000 vertices and 10,000 triangles; observed connectivity problems and unrealistic deformation. |
| Increased stiffness | Increasing stiffness alone did not resolve excessive stretching. |
| Regular cloth proxy | A 33 × 33 grid (1,089 particles, 2,048 triangles) produced more plausible napkin motion with a fixed table, but did not preserve the original geometry. |

## Optimization configuration

| Parameter | Original REST3D | Experimental configuration |
|---|---:|---:|
| CEM iterations per episode | 15 | 1 |
| Episodes | 2 | 1 |
| Candidates per iteration | 2,048 | 16 |
| Simulation frames per candidate | 60 | 120 |
| Intermediate velocity evaluation frame | 15 | 60 |
| Configured global candidate evaluations | 61,440 | 16 |

The reduced budget reflects the cost of cloth simulation and sequential candidate evaluation. Earlier experiments used different settings.

## Limitations and future work

This is an experimental integration, not a general solution for physically accurate deformable reconstruction. The current rectangular cloth proxy is unsuitable for preserving complex garment shapes. Dynamic rigid-cloth interaction remains unresolved; the fixed-table experiment uses a scene-specific simplification. Material properties are estimated rather than measured, and the current loss can penalize natural draping. Full hierarchical optimization is not implemented in the Newton stage.

Future work includes simulation-ready mesh preprocessing, separate visual and simulation meshes, improved material estimation and contact handling, and deformation-aware stability losses.

## Original work and acknowledgements

This project builds on **REST3D: Reconstructing Physically Stable 3D Scenes from a Single Image (SIGGRAPH Asia 2026)** by Xiaoxuan Ma, Jiashun Wang, Nicolás Ugrinovic, Yehonathan Litman and Kris Kitani, Carnegie Mellon University.

[Paper](https://arxiv.org/abs/2605.30338) · [Project page](https://shirleymaxx.github.io/REST3D/) · [Interactive 3D](https://shirleymaxx.github.io/REST3D/#interactive)

Acknowledgements: [SAM 3](https://github.com/facebookresearch/sam3), [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects), [Isaac Gym](https://developer.nvidia.com/isaac-gym), and Newton Physics.

## Citation

```bibtex
@article{ma2026rest3d,
  title = {REST3D: Reconstructing Physically Stable 3D Scenes from a Single Image},
  author = {Ma, Xiaoxuan and Wang, Jiashun and Ugrinovic, Nicol{\'a}s and Litman, Yehonathan and Kitani, Kris},
  journal = {arXiv preprint arXiv:2605.30338},
  year = {2026}
}
```

## License

The original REST3D project is released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for non-commercial use. Retain the original attribution and license notices when distributing modifications. See the repository's `LICENSE` file. External dependencies may have separate licenses. For commercial licensing of the original project, contact [the original author](mailto:xiaoxuam@andrew.cmu.edu).
