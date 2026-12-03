import argparse
import time
import traceback
import numpy as np
import viser

from pathlib import Path
from replay_in_newton import record_simulation

scenes = {}

for path in sorted(
    Path("output").glob(
        "*/stage3_newton*/optimization_results.json"
    )
):
    name = f"{path.parts[1]} / {path.parts[2]}"
    scenes[name] = (
        str(Path("output") / path.parts[1] / "stage2"),
        str(path.parent)
    )

if not scenes:
    raise RuntimeError("No experiments found")

server = viser.ViserServer(
    host="0.0.0.0",
    port=8080
)

server.scene.set_up_direction("+y")

server.scene.add_grid(
    "/ground",
    width=20.0,
    height=20.0,
    plane="xz"
)

selector = server.gui.add_dropdown(
    "Experiment",
    options=list(scenes),
    initial_value=list(scenes)[0]
)

load = server.gui.add_button("Load and simulate")

status = server.gui.add_text(
    "Status",
    initial_value="Select an experiment",
    disabled=True
)

frame = server.gui.add_slider(
    "Frame",
    min=0,
    max=120,
    step=1,
    initial_value=0
)

fps = server.gui.add_slider(
    "FPS",
    min=1,
    max=60,
    step=1,
    initial_value=30
)

play = server.gui.add_checkbox(
    "Play", initial_value=False
)

loop = server.gui.add_checkbox(
    "Loop", initial_value=False
)

restart = server.gui.add_button("Restart")

cache = {}
handles = {}
active = None
pending = None


def set_frame(index):

    if active is None:
        return

    data = cache[active]
    states = data["states"][int(index)]

    with server.atomic():

        for name in data["rigid"]:

            state = states[name]
            q = state["rotation"]

            handles[name].position = tuple(
                state["position"]
            )

            handles[name].wxyz = (
                float(q[3]),
                float(q[0]),
                float(q[1]),
                float(q[2])
            )

        for name in data["cloth"]:

            handles[name].vertices = np.asarray(
                states[name]["vertices"],
                dtype=np.float32
            )

    server.flush()


def load_scene(name):

    global active

    play.value = False
    selector.disabled = True
    load.disabled = True

    try:

        if name not in cache:

            status.value = "Running Newton simulation..."

            scene_dir, output_dir = scenes[name]

            cli = argparse.Namespace(
                scene_dir=scene_dir,
                output_dir=output_dir,
                settle_steps=120,
                fps=30,
                port=8080,
                viser=True
            )

            env, states = record_simulation(cli)

            cache[name] = {
                "states": states,
                "rigid": {
                    n: {
                        "vertices": info["vertices"].copy(),
                        "faces": info["faces"].copy()
                    }
                    for n, info in env.rigid_objects.items()
                },
                "cloth": {
                    n: {
                        "faces": info["faces"].copy()
                    }
                    for n, info in env.deformable_objects.items()
                }
            }

            del env

        data = cache[name]

        active = None

        for handle in handles.values():
            handle.remove()

        handles.clear()

        for n, info in data["rigid"].items():

            handles[n] = server.scene.add_mesh_simple(
                name=f"/scene/{n}",
                vertices=np.asarray(
                    info["vertices"], dtype=np.float32
                ),
                faces=np.asarray(
                    info["faces"], dtype=np.uint32
                ),
                color=(180, 140, 100),
                side="double"
            )

        for n, info in data["cloth"].items():

            handles[n] = server.scene.add_mesh_simple(
                name=f"/scene/{n}",
                vertices=np.asarray(
                    data["states"][0][n]["vertices"],
                    dtype=np.float32
                ),
                faces=np.asarray(
                    info["faces"], dtype=np.uint32
                ),
                color=(70, 180, 200),
                side="double"
            )

        active = name
        frame.value = 0
        set_frame(0)

        status.value = f"Ready: {name}"

    except Exception as error:

        status.value = f"Error: {error}"
        traceback.print_exc()

    finally:

        selector.disabled = False
        load.disabled = False


@load.on_click
def _(event):

    global pending
    pending = selector.value


@restart.on_click
def _(event):

    play.value = False
    frame.value = 0


print("[Viser] Multi-scene replay ready")

last_frame = -1

while True:

    if pending is not None:

        name = pending
        pending = None

        load_scene(name)
        last_frame = -1

    if active is not None:

        if play.value:

            next_frame = int(frame.value) + 1

            if next_frame > 120:

                if loop.value:
                    next_frame = 0
                else:
                    play.value = False
                    next_frame = 120

            frame.value = next_frame

        if int(frame.value) != last_frame:

            set_frame(frame.value)
            last_frame = int(frame.value)

    time.sleep(
        1.0 / max(1, fps.value)
        if play.value else 0.02
    )

