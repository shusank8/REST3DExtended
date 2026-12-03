import time
from pathlib import Path

import numpy as np
import trimesh
import viser

root = Path("output")

# Find all completed Newton experiments
scenes = {}

for folder in sorted(root.glob("*/stage3_newton*/global_scene/obj_files")):
    if list(folder.glob("*.obj")):
        name = f"{folder.parts[1]} / {folder.parts[2]}"
        scenes[name] = folder

if not scenes:
    raise RuntimeError("No completed Newton scenes found.")

print("Available scenes:")
for name in scenes:
    print(name)

server = viser.ViserServer(
    host="0.0.0.0",
    port=8080
)

server.scene.set_up_direction("+y")

handles = []

selector = server.gui.add_dropdown(
    "Select experiment",
    options=list(scenes.keys()),
    initial_value=list(scenes.keys())[0]
)

def load_scene(name):

    for handle in handles:
        handle.remove()

    handles.clear()

    folder = scenes[name]

    rng = np.random.default_rng(42)

    for path in sorted(folder.glob("*.obj")):

        if path.name == "scene.obj":
            continue

        mesh = trimesh.load(
            path,
            force="mesh",
            process=False
        )

        if any(word in path.name.lower()
               for word in ["cloth", "shirt", "napkin", "rug"]):
            color = (50, 190, 180)
        else:
            color = tuple(
                int(x) for x in rng.integers(80, 220, size=3)
            )

        handle = server.scene.add_mesh_simple(
            name=f"/objects/{path.stem}",
            vertices=np.asarray(mesh.vertices),
            faces=np.asarray(mesh.faces),
            color=color,
            side="double"
        )

        handles.append(handle)

    print(f"Displaying: {name}")

@selector.on_update
def _(_event):
    load_scene(selector.value)

load_scene(selector.value)

print("Viewer ready on port 8080")

while True:
    time.sleep(0.1)

