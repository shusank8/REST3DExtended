import argparse
import os

import trimesh
import numpy as np


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scene_dir",
        type=str,
        required=True
    )

    args = parser.parse_args()

    scene = trimesh.Scene()

    rng = np.random.default_rng(42)

    for filename in sorted(os.listdir(args.scene_dir)):

        if not filename.endswith(".obj"):
            continue

        if filename == "scene.obj":
            continue

        mesh_path = os.path.join(
            args.scene_dir,
            filename
        )

        mesh = trimesh.load(
            mesh_path,
            force="mesh",
            process=False
        )

        color = rng.integers(
            60, 230, size=3
        )

        mesh.visual.face_colors = [
            *color.tolist(), 255
        ]

        scene.add_geometry(
            mesh,
            node_name=filename
        )

    scene.show()


if __name__ == "__main__":
    main()