import os
import logging

import numpy as np
import trimesh
import warp as wp
import newton
from scipy.spatial.transform import Rotation

from rest3d.utils.mesh import load_trimesh_any

logger = logging.getLogger("stable_scene_opt")


class NewtonSceneEnv:

    def __init__(self, args, layout):

        self.args = args
        self.layout = layout

        self.device = args.newton_device
        self.fps = args.newton_fps
        self.substeps = args.newton_substeps

        self.frame_dt = 1.0 / self.fps
        self.dt = self.frame_dt / self.substeps

        self.obj_dir = layout.obj_dir
        self.file_prefix = layout.file_prefix
        self.base_dy = layout.base_dy

        self.node_info = layout.node_info

        self.fixed_names = sorted(layout.all_fixed_names)
        self.movable_names = sorted(layout.all_movable_names)

        # Move the table from movable to fixed objects
        table_name = "wooden_table_000"

        if table_name in self.movable_names:
            self.movable_names.remove(table_name)

            if table_name not in self.fixed_names:
                self.fixed_names.append(table_name)

        self.object_names = (
            self.fixed_names + self.movable_names
        )

        self.rigid_objects = {}
        self.deformable_objects = {}

        self.model = None
        self.solver = None
        self.state_0 = None
        self.state_1 = None
        self.control = None
        self.collision_pipeline = None
        self.contacts = None
    
    def load_object_mesh(self, name):

        mesh_path = os.path.join(
            self.obj_dir,
            f"{self.file_prefix}{name}.obj"
        )

        mesh = load_trimesh_any(mesh_path)

        vertices = np.asarray(
            mesh.vertices, dtype=np.float32
        ).copy()

        faces = np.asarray(
            mesh.faces, dtype=np.int32
        ).copy()

        vertices[:, 1] += self.base_dy

        return vertices, faces

    def get_physical_properties(self, name):

        info = self.node_info[name]

        return info.get("physical_properties", {})

    def build_scene(self):

        with wp.ScopedDevice(self.device):

            self.builder = newton.ModelBuilder(
                up_axis="Y",
                gravity=wp.vec3(0.0, -9.81, 0.0)
            )

            self.builder.add_ground_plane()

            self.rigid_objects.clear()
            self.deformable_objects.clear()

            # Add all scene objects
            for name in self.object_names:

                info = self.node_info[name]

                physics_type = info.get(
                    "physics_type", "unknown"
                )

                if physics_type == "deformable_surface":

                    self.add_deformable_object(name)

                else:

                    if physics_type != "rigid":
                        logger.warning(
                            f"{name}: treating {physics_type} as rigid"
                        )

                    self.add_rigid_object(name)

            # Graph coloring for VBD
            self.builder.color(include_bending=True)

            # Finalize the physics model
            self.model = self.builder.finalize()

            # Soft contact parameters
            self.model.soft_contact_ke = 1e4
            self.model.soft_contact_kd = 1e2
            self.model.soft_contact_mu = 0.5

            # Initialize solver
            self.solver = newton.solvers.SolverVBD(
                model=self.model,
                iterations=self.args.newton_iterations,
                particle_enable_self_contact=(
                    self.args.cloth_self_contact
                ),
                particle_self_contact_margin=(
                    self.args.cloth_self_contact_margin
                ),
                particle_self_contact_gap=(
                    self.args.cloth_self_contact_gap
                ),
                rigid_body_contact_buffer_size=1024,
                rigid_body_particle_contact_buffer_size=8192
            )

            # Simulation states
            self.state_0 = self.model.state()
            self.state_1 = self.model.state()

            self.control = self.model.control()

            # Collision pipeline
            self.collision_pipeline = newton.CollisionPipeline(
                self.model,
                rigid_contact_max=4096,
                soft_contact_max=4096
            )

            self.contacts = self.collision_pipeline.contacts()

            logger.info(
                f"[Newton] Built scene with "
                f"{len(self.rigid_objects)} rigid objects and "
                f"{len(self.deformable_objects)} deformable objects"
            )

    def add_rigid_object(self, name):

        vertices, faces = self.load_object_mesh(name)



        properties = self.get_physical_properties(name)

        is_fixed = name in self.fixed_names or name == "wooden_table_000"

        # Calculate object center
        center = vertices.mean(axis=0)

        # Convert world-space vertices to local coordinates
        local_vertices = vertices - center

        # Physical properties
        density = properties.get("density")
        friction = properties.get("friction")
        mass = properties.get("mass")

        if density is None:
            density = 1000.0

        if friction is None:
            friction = 0.5

        collision_vertices, collision_faces = self.create_rigid_proxy(
            local_vertices,
            faces
        )

        print(
            f"[Rigid Proxy] {name}: "
            f"{len(faces)} -> {len(collision_faces)} triangles"
        )

        mesh = newton.Mesh(
            vertices=collision_vertices,
            indices=collision_faces.flatten()
        )

        cfg = newton.ModelBuilder.ShapeConfig(
            density=float(density),
            mu=float(friction),
            restitution=0.0
        )

        transform = wp.transform(
            wp.vec3(*center.tolist()),
            wp.quat_identity()
        )

        if is_fixed:

            body = -1
            shape_transform = transform

        else:

            body = self.builder.add_body(
                xform=transform,
                label=name
            )

            shape_transform = wp.transform(
                wp.vec3(0.0, 0.0, 0.0),
                wp.quat_identity()
            )

        shape = self.builder.add_shape_mesh(
            body=body,
            xform=shape_transform,
            mesh=mesh,
            cfg=cfg,
            label=name
        )

        self.rigid_objects[name] = {
            "body": body,
            "shape": shape,
            "vertices": local_vertices,
            "faces": faces,
            "initial_position": center,
            "initial_rotation": np.array(
                [0.0, 0.0, 0.0, 1.0]
            ),
            "fixed": is_fixed,
            "estimated_mass": mass,
            "density": density,
            "friction": friction
        }

    def add_deformable_object(self, name):

        vertices, faces = self.load_object_mesh(name)

        # Generate clean procedural cloth
        vertices, faces = self.create_cloth_proxy(
            vertices,
            nx=33,
            nz=33
        )

                # Load supporting table geometry
        parent_name = self.layout.parent_of.get(name)

        if parent_name == "wooden_table_000":
            table_vertices, _ = self.load_object_mesh(
                parent_name
            )

        # Find tabletop height (Y-up)
            table_top_y = table_vertices[:, 1].max()

            # Initialize cloth 2 cm above tabletop
            vertices[:, 1] = table_top_y + 0.02

            print(f"[Cloth] Table height: {table_top_y:.4f}")
        print(f"[Cloth] Initial height: {vertices[0, 1]:.4f}")

        print(
            f"[Clean Cloth] {name}: "
            f"{len(vertices)} vertices, "
            f"{len(faces)} triangles"
        )

        properties = self.get_physical_properties(name)

        def get_param(key, default):
            value = properties.get(key)
            return default if value is None else float(value)

        surface_density = get_param("surface_density", 0.2)

        tri_ke = get_param("tri_ke", 1e3)
        tri_ka = get_param("tri_ka", 1e3)
        tri_kd = get_param("tri_kd", 1e2)

        edge_ke = get_param("edge_ke", 1e-2)
        edge_kd = get_param("edge_kd", 0.0)

        friction = get_param("friction", 0.5)

        particle_start = len(self.builder.particle_q)

        self.builder.add_cloth_mesh(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0, 0.0, 0.0),

            vertices=[
                wp.vec3(*v.tolist()) for v in vertices
            ],
            indices=faces.flatten().tolist(),

            density=surface_density,

            tri_ke=tri_ke,
            tri_ka=tri_ka,
            tri_kd=tri_kd,

            edge_ke=edge_ke,
            edge_kd=edge_kd,

            particle_radius=self.args.cloth_particle_radius,

            label=name
        )

        particle_end = len(self.builder.particle_q)

        self.deformable_objects[name] = {
            "particle_start": particle_start,
            "particle_end": particle_end,
            "vertices": vertices.copy(),
            "faces": faces.copy(),
            "initial_position": vertices.mean(axis=0),
            "surface_density": surface_density,
            "friction": friction,
            "fixed": name in self.fixed_names
        }
    def simulate(self, num_frames=None):

        if num_frames is None:
            num_frames = self.args.total_settle_steps

        with wp.ScopedDevice(self.device):

            for _ in range(num_frames):

                for _ in range(self.substeps):

                    self.state_0.clear_forces()

                    self.collision_pipeline.collide(
                        self.state_0,
                        self.contacts
                    )

                    self.solver.step(
                        self.state_0,
                        self.state_1,
                        self.control,
                        self.contacts,
                        self.dt
                    )

                    self.state_0, self.state_1 = (
                        self.state_1, self.state_0
                    )

    def get_object_states(self):

        object_states = {}

        # Rigid body states
        if self.rigid_objects:

            body_q = (
                self.state_0.body_q.numpy()
                if self.state_0.body_q is not None
                else None
            )

            body_qd = (
                self.state_0.body_qd.numpy()
                if self.state_0.body_qd is not None
                else None
            )

            for name, info in self.rigid_objects.items():

                body = info["body"]

                if info["fixed"]:

                    position = info["initial_position"].copy()
                    rotation = info["initial_rotation"].copy()

                    linear_velocity = np.zeros(3)
                    angular_velocity = np.zeros(3)

                else:

                    position = body_q[body, :3].copy()
                    rotation = body_q[body, 3:7].copy()

                    linear_velocity = body_qd[body, :3].copy()
                    angular_velocity = body_qd[body, 3:6].copy()

                object_states[name] = {
                    "physics_type": "rigid",
                    "position": position,
                    "rotation": rotation,
                    "linear_velocity": linear_velocity,
                    "angular_velocity": angular_velocity
                }

        # Deformable particle states
        if self.deformable_objects:

            particle_q = self.state_0.particle_q.numpy()
            particle_qd = self.state_0.particle_qd.numpy()

            for name, info in self.deformable_objects.items():

                start = info["particle_start"]
                end = info["particle_end"]

                positions = particle_q[start:end].copy()
                velocities = particle_qd[start:end].copy()

                object_states[name] = {
                    "physics_type": "deformable_surface",
                    "position": positions.mean(axis=0),
                    "vertices": positions,
                    "velocities": velocities
                }

        return object_states

    def reset(self):

        with wp.ScopedDevice(self.device):

            self.state_0 = self.model.state()
            self.state_1 = self.model.state()

            self.control = self.model.control()

            self.contacts = self.collision_pipeline.contacts()

            self.solver = newton.solvers.SolverVBD(
                model=self.model,
                iterations=self.args.newton_iterations,
                particle_enable_self_contact=(
                    self.args.cloth_self_contact
                ),
                particle_self_contact_margin=(
                    self.args.cloth_self_contact_margin
                ),
                particle_self_contact_gap=(
                    self.args.cloth_self_contact_gap
                ),
                rigid_body_contact_buffer_size=1024,
                rigid_body_particle_contact_buffer_size=8192
            )
    def apply_candidate(self, action, object_names):

        action = np.asarray(action).reshape(
            len(object_names), 6
        )

        with wp.ScopedDevice(self.device):

            # here

            body_q = (
                self.state_0.body_q.numpy().copy()
                if self.state_0.body_q is not None
                else None
            )

            particle_q = (
                self.state_0.particle_q.numpy().copy()
                if self.state_0.particle_q is not None
                else None
            )

            for i, name in enumerate(object_names):

                delta_pos = action[i, :3]
                delta_rot = action[i, 3:6]

                rotation = Rotation.from_rotvec(delta_rot)

                # Rigid object
                if name in self.rigid_objects:

                    info = self.rigid_objects[name]

                    if info["fixed"]:
                        continue

                    body = info["body"]

                    body_q[body, :3] = (
                        info["initial_position"] + delta_pos
                    )

                    body_q[body, 3:7] = rotation.as_quat()

                # Deformable object
                elif name in self.deformable_objects:

                    info = self.deformable_objects[name]

                    if info["fixed"]:
                        continue

                    start = info["particle_start"]
                    end = info["particle_end"]

                    vertices = info["vertices"]
                    center = info["initial_position"]

                    local_vertices = vertices - center

                    transformed_vertices = (
                        rotation.apply(local_vertices)
                        + center
                        + delta_pos
                    )

                    particle_q[start:end] = transformed_vertices

            # here

            if body_q is not None:
                self.state_0.body_q.assign(body_q)
                self.state_1.body_q.assign(body_q)

            if particle_q is not None:
                self.state_0.particle_q.assign(particle_q)
                self.state_1.particle_q.assign(particle_q)


    def evaluate_candidate(self, action, object_names):

        self.reset()

        self.apply_candidate(action, object_names)

        # Initial state
        initial_states = self.get_object_states()
        initial_penetration = self.get_penetration()

        # Intermediate simulation
        early_frames = self.args.vel_settle_steps

        self.simulate(early_frames)

        intermediate_states = self.get_object_states()

        # Remaining simulation
        remaining_frames = (
            self.args.total_settle_steps - early_frames
        )

        self.simulate(remaining_frames)

        # Final state
        final_states = self.get_object_states()
        final_penetration = self.get_penetration()

        return (
            initial_states,
            intermediate_states,
            final_states,
            initial_penetration,
            final_penetration
        )

    def get_rigid_penetration(self):

        with wp.ScopedDevice(self.device):

            # Refresh contacts for the current state
            self.collision_pipeline.collide(
                self.state_0,
                self.contacts
            )

            count = int(
                self.contacts.rigid_contact_count.numpy()[0]
            )

            count = min(
                count,
                self.contacts.rigid_contact_max
            )

            if count == 0:
                return 0.0

            # Allocate storage for signed distances
            distances = wp.zeros(
                self.contacts.rigid_contact_max,
                dtype=wp.float32,
                device=self.device
            )

            # Calculate signed contact distances
            newton.eval_rigid_contact_kinematics(
                self.model,
                self.state_0,
                self.contacts,
                out_distance=distances
            )

            signed_distances = distances.numpy()[:count]

            # Convert negative distances to penetration depths
            penetration = np.maximum(
                0.0,
                -signed_distances
                - self.args.penetration_tolerance
            )

            return float(penetration.sum())
    def get_cloth_penetration(self):

        with wp.ScopedDevice(self.device):

            self.collision_pipeline.collide(
                self.state_0,
                self.contacts
            )

            count = int(
                self.contacts.soft_contact_count.numpy()[0]
            )

            count = min(
                count,
                self.contacts.soft_contact_max
            )

            if count == 0:
                return 0.0

            particle_q = self.state_0.particle_q.numpy()
            body_q = (
            self.state_0.body_q.numpy()
            if self.state_0.body_q is not None
            else None
            )

            particle_radius = self.model.particle_radius.numpy()
            shape_body = self.model.shape_body.numpy()
            shape_margin = self.model.shape_margin.numpy()

            contact_particles = (
                self.contacts.soft_contact_particle.numpy()[:count]
            )

            contact_shapes = (
                self.contacts.soft_contact_shape.numpy()[:count]
            )

            contact_points = (
                self.contacts.soft_contact_body_pos.numpy()[:count]
            )

            contact_normals = (
                self.contacts.soft_contact_normal.numpy()[:count]
            )

            total_penetration = 0.0

            for i in range(count):

                particle_id = int(contact_particles[i])
                shape_id = int(contact_shapes[i])

                if particle_id < 0 or shape_id < 0:
                    continue

                body_id = int(shape_body[shape_id])

                p = particle_q[particle_id]
                q = contact_points[i]
                n = contact_normals[i]

                # Convert body-local contact point to world space
                if body_id >= 0:

                    body_position = body_q[body_id, :3]
                    body_rotation = body_q[body_id, 3:7]

                    rotation = Rotation.from_quat(body_rotation)

                    q = rotation.apply(q) + body_position

                radius = particle_radius[particle_id]
                margin = shape_margin[shape_id]

                signed_distance = (
                    np.dot(p - q, n)
                    - radius
                    - margin
                )

                penetration = max(
                    0.0,
                    -signed_distance
                    - self.args.penetration_tolerance
                )

                total_penetration += penetration

            return float(total_penetration)


    def get_penetration(self):

        return {
            "rigid": self.get_rigid_penetration(),
            "cloth": self.get_cloth_penetration()
        }

    def create_cloth_proxy(self, vertices, nx=21, nz=21):

        min_bound = vertices.min(axis=0)
        max_bound = vertices.max(axis=0)

        x_min, y_min, z_min = min_bound
        x_max, y_max, z_max = max_bound

        y_center = (y_min + y_max) / 2.0

        x_coords = np.linspace(x_min, x_max, nx)
        z_coords = np.linspace(z_min, z_max, nz)

        proxy_vertices = []

        for z in z_coords:
            for x in x_coords:
                proxy_vertices.append([x, y_center, z])

        proxy_faces = []

        for j in range(nz - 1):
            for i in range(nx - 1):

                v0 = j * nx + i
                v1 = v0 + 1
                v2 = v0 + nx
                v3 = v2 + 1

                proxy_faces.append([v0, v3, v1])
                proxy_faces.append([v0, v2, v3])

        return (
            np.asarray(proxy_vertices, dtype=np.float32),
            np.asarray(proxy_faces, dtype=np.int32)
        )
    
    def create_rigid_proxy(self, vertices, faces, target_faces=1000):

        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            process=False
        )

        if len(mesh.faces) > target_faces:

            mesh = mesh.simplify_quadric_decimation(
                face_count=target_faces
            )

        return (
            np.asarray(mesh.vertices, dtype=np.float32),
            np.asarray(mesh.faces, dtype=np.int32)
        )