import argparse
import logging
import os

import numpy as np

from rest3d.config.stable_scene_cfg import StableSceneCfg
from rest3d.models.scene_layout import SceneLayout
from rest3d.models.newton_env import NewtonSceneEnv
from rest3d.models.newton_cem import optimize_placements
from rest3d.models.newton_export import (
    export_scene_meshes,
    save_optimization_results
)


logger = logging.getLogger("stable_scene_opt")


def config_args():

    parser = argparse.ArgumentParser(
        description="Newton-based scene stabilization"
    )

    parser.add_argument(
        "--scene_dir",
        type=str,
        required=True
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True
    )

    cli = parser.parse_args()

    cfg = StableSceneCfg()

    args = argparse.Namespace(**vars(cfg))

    args.output_dir = cli.output_dir

    args.scene_canon_dir = os.path.join(
        cli.scene_dir,
        "scene_canon"
    )

    return args

def global_scene_optimize(args, layout):

    logger.info("[Newton] Building physics scene")

    env = NewtonSceneEnv(args, layout)

    env.build_scene()

    # Preserve the original canonicalized scene
    canonical_states = env.get_object_states()

    # Optimize all movable objects jointly
    object_names = env.movable_names

    logger.info(
        f"Optimizing {len(object_names)} objects"
    )

    logger.info(f"Objects: {object_names}")

    logger.info(
        f"CEM search dimension: {len(object_names) * 6}"
    )

    # Run global CEM optimization
    best_action, best_reward, best_components = (
        optimize_placements(
            env,
            object_names,
            canonical_states,
            args,
            num_iterations=args.cem_iters_joint
        )
    )

    logger.info(f"Best reward: {best_reward}")
    logger.info(f"Best loss components: {best_components}")

    # Reconstruct and simulate the best candidate
    env.reset()

    env.apply_candidate(
        best_action,
        object_names
    )

    initial_states = env.get_object_states()

    env.simulate(args.total_settle_steps)

    final_states = env.get_object_states()

    return (
        env,
        best_action,
        initial_states,
        final_states,
        best_components
    )

def main():

    args = config_args()

    os.makedirs(args.output_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )

    layout = SceneLayout(args)

    (
        env,
        best_action,
        initial_states,
        final_states,
        best_components
    ) = global_scene_optimize(args, layout)

    # Export optimized initial scene
    export_scene_meshes(
        env,
        initial_states,
        os.path.join(
            args.output_dir,
            "initial_scene",
            "obj_files"
        )
    )

    # Export physically settled scene
    export_scene_meshes(
        env,
        final_states,
        os.path.join(
            args.output_dir,
            "global_scene",
            "obj_files"
        )
    )

    save_optimization_results(
        env,
        best_action,
        initial_states,
        final_states,
        best_components,
        args.output_dir
    )

    logger.info("[Newton] Optimization completed")


if __name__ == "__main__":
    main()

