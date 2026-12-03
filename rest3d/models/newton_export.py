import os
import json
import logging

import numpy as np
import trimesh

from scipy.spatial.transform import Rotation

logger = logging.getLogger("stable_scene_opt")

def export_scene_meshes(env, object_states, output_dir):

    os.makedirs(output_dir, exist_ok=True)

    scene_meshes = []

    for name, state in object_states.items():

        physics_type = state["physics_type"]

        if physics_type == "rigid":

            info = env.rigid_objects[name]

            local_vertices = info["vertices"]
            faces = info["faces"]

            position = state["position"]
            quaternion = state["rotation"]

            rotation = Rotation.from_quat(quaternion)

            vertices = (
                rotation.apply(local_vertices)
                + position
            )

        elif physics_type == "deformable_surface":

            info = env.deformable_objects[name]

            vertices = state["vertices"]
            faces = info["faces"]

        else:
            continue

        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            process=False
        )

        mesh_path = os.path.join(
            output_dir,
            f"{name}.obj"
        )

        mesh.export(mesh_path)

        scene_meshes.append(mesh)

        logger.info(f"Exported: {mesh_path}")

    if scene_meshes:

        combined_mesh = trimesh.util.concatenate(
            scene_meshes
        )

        combined_mesh.export(
            os.path.join(output_dir, "scene.obj")
        )



def save_optimization_results(
    env,
    best_action,
    initial_states,
    final_states,
    best_components,
    output_dir
):

    os.makedirs(output_dir, exist_ok=True)

    def serialize_state(state):

        return {
            key: value.tolist()
            if isinstance(value, np.ndarray)
            else value
            for key, value in state.items()
        }

    results = {
        "optimization_type": "global_joint_cem",
        "up_axis": "Y",
        "quaternion_order": "xyzw",
        "object_order": list(env.movable_names),
        "best_action": np.asarray(best_action).tolist(),
        "loss_components": best_components,
        "objects": {}
    }

    for name in final_states:

        info = env.node_info[name]

        results["objects"][name] = {
            "physics_type": final_states[name]["physics_type"],
            "material": info.get("material", "unknown"),
            "parent": env.layout.parent_of.get(name),
            "relation": info.get("relation"),
            "physical_properties": info.get(
                "physical_properties", {}
            ),
            "initial_state": serialize_state(
                initial_states[name]
            ),
            "final_state": serialize_state(
                final_states[name]
            )
        }

    output_path = os.path.join(
        output_dir,
        "optimization_results.json"
    )

    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    logger.info(f"Saved results: {output_path}")

