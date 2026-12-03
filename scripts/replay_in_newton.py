import argparse
import json
import time
import numpy as np
import viser

from pathlib import Path

from rest3d.config.stable_scene_cfg import StableSceneCfg
from rest3d.models.scene_layout import SceneLayout
from rest3d.models.newton_env import NewtonSceneEnv


def config_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--scene_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--settle_steps", type=int, default=120)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--viser", action="store_true")

    return parser.parse_args()


def record_simulation(cli):

    args = argparse.Namespace(**vars(StableSceneCfg()))

    args.scene_canon_dir = str(
        Path(cli.scene_dir) / "scene_canon"
    )

    output_dir = Path(cli.output_dir)

    with open(output_dir / "optimization_results.json") as f:
        results = json.load(f)

    layout = SceneLayout(args)

    env = NewtonSceneEnv(args, layout)

    env.build_scene()
    env.reset()

    action = np.asarray(results["best_action"])
    object_names = results["object_order"]

    env.apply_candidate(action, object_names)

    all_states = []

    print("[Replay] Starting Newton simulation")

    for frame in range(cli.settle_steps + 1):

        states = env.get_object_states()

        all_states.append({
            name: {
                key: value.copy()
                if isinstance(value, np.ndarray)
                else value
                for key, value in state.items()
            }
            for name, state in states.items()
        })

        if frame < cli.settle_steps:
            env.simulate(1)

        if frame % 10 == 0:
            print(
                f"[Replay] Frame "
                f"{frame}/{cli.settle_steps}"
            )

    np.save(
        output_dir / "replay_states.npy",
        np.asarray(all_states, dtype=object)
    )

    print("[Replay] Physics recording complete")

    return env, all_states


def visualize(env, all_states, cli):

    server = viser.ViserServer(
        host="0.0.0.0",
        port=cli.port
    )

    server.scene.set_up_direction("+y")

    server.scene.add_grid(
        "/ground",
        width=20.0,
        height=20.0,
        plane="xz"
    )

    handles = {}

    # Create rigid objects
    for name, info in env.rigid_objects.items():

        handles[name] = server.scene.add_mesh_simple(
            name=f"/scene/{name}",
            vertices=np.asarray(
                info["vertices"],
                dtype=np.float32
            ),
            faces=np.asarray(
                info["faces"],
                dtype=np.uint32
            ),
            color=(180, 140, 100)
        )

    # Create deformable objects
    for name, info in env.deformable_objects.items():

        handles[name] = server.scene.add_mesh_simple(
            name=f"/scene/{name}",
            vertices=np.asarray(
                all_states[0][name]["vertices"],
                dtype=np.float32
            ),
            faces=np.asarray(
                info["faces"],
                dtype=np.uint32
            ),
            color=(70, 180, 200),
            side="double"
        )

    n_frames = len(all_states)

    def set_frame(index):

        states = all_states[int(index)]

        with server.atomic():

            # Update rigid body transformations
            for name in env.rigid_objects:

                state = states[name]

                position = state["position"]
                quat = state["rotation"]

                handles[name].position = tuple(
                    position.tolist()
                )

                handles[name].wxyz = (
                    float(quat[3]),
                    float(quat[0]),
                    float(quat[1]),
                    float(quat[2])
                )

            # Update cloth particle positions
            for name in env.deformable_objects:

                handles[name].vertices = np.asarray(
                    states[name]["vertices"],
                    dtype=np.float32
                )

        server.flush()

    frame_slider = server.gui.add_slider(
        "Frame",
        min=0,
        max=n_frames - 1,
        step=1,
        initial_value=0
    )

    fps_slider = server.gui.add_slider(
        "FPS",
        min=1,
        max=60,
        step=1,
        initial_value=cli.fps
    )

    play = server.gui.add_checkbox(
        "Play",
        initial_value=False
    )

    loop = server.gui.add_checkbox(
        "Loop",
        initial_value=False
    )

    restart = server.gui.add_button("Restart")

    @frame_slider.on_update
    def _on_frame(event):
        set_frame(frame_slider.value)

    @restart.on_click
    def _on_restart(event):
        play.value = False
        frame_slider.value = 0
        set_frame(0)

    set_frame(0)

    print("[Viser] Replay ready")
    print(f"[Viser] Port: {cli.port}")

    try:

        while True:

            if play.value:

                next_frame = int(frame_slider.value) + 1

                if next_frame >= n_frames:

                    if loop.value:
                        next_frame = 0
                    else:
                        play.value = False
                        continue

                frame_slider.value = next_frame

                set_frame(next_frame)

                time.sleep(
                    1.0 / max(1, fps_slider.value)
                )

            else:
                time.sleep(0.02)

    except KeyboardInterrupt:
        print("[Viser] Replay stopped")


def main():

    cli = config_args()

    env, all_states = record_simulation(cli)

    if cli.viser:
        visualize(env, all_states, cli)


if __name__ == "__main__":
    main()