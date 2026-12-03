import numpy as np


def quaternion_distance(q1, q2):

    q1 = q1 / max(np.linalg.norm(q1), 1e-8)
    q2 = q2 / max(np.linalg.norm(q2), 1e-8)

    dot = np.abs(np.dot(q1, q2))
    dot = np.clip(dot, 0.0, 1.0)

    return 2.0 * np.arccos(dot)


def stability_loss(
    initial_states,
    final_states,
    object_names,
    args
):

    loss = 0.0

    for name in object_names:

        initial = initial_states[name]
        final = final_states[name]

        if initial["physics_type"] == "rigid":

            position_error = np.linalg.norm(
                final["position"] - initial["position"]
            )

            rotation_error = quaternion_distance(
                initial["rotation"],
                final["rotation"]
            )

            loss += (
                args.pose_stab_weight * position_error
                + args.rot_stab_weight * rotation_error
            )

        elif initial["physics_type"] == "deformable_surface":

            displacement = (
                final["vertices"] - initial["vertices"]
            )

            particle_error = np.linalg.norm(
                displacement, axis=1
            ).mean()

            loss += (
                args.cloth_stab_weight * particle_error
            )

    return float(loss)


def velocity_loss(
    intermediate_states,
    final_states,
    object_names,
    args
):

    loss = 0.0

    for name in object_names:

        intermediate = intermediate_states[name]
        final = final_states[name]

        if intermediate["physics_type"] == "rigid":

            speed = np.linalg.norm(
                intermediate["linear_velocity"]
            )

            loss += args.vel_weight * speed

        elif intermediate["physics_type"] == "deformable_surface":

            intermediate_speed = np.linalg.norm(
                intermediate["velocities"], axis=1
            ).mean()

            final_speed = np.linalg.norm(
                final["velocities"], axis=1
            ).mean()

            loss += (
                args.cloth_vel_weight * intermediate_speed
                + args.cloth_final_vel_weight * final_speed
            )

    return float(loss)

def layout_loss(
    canonical_states,
    final_states,
    object_names,
    args
):

    loss = 0.0

    for name in object_names:

        canonical = canonical_states[name]
        final = final_states[name]

        if canonical["physics_type"] == "rigid":

            position_error = np.linalg.norm(
                final["position"] - canonical["position"]
            )

            rotation_error = quaternion_distance(
                final["rotation"],
                canonical["rotation"]
            )

            loss += (
                args.pose_layout_weight * position_error
                + args.rot_layout_weight * rotation_error
            )

        elif canonical["physics_type"] == "deformable_surface":

            displacement = (
                final["vertices"] - canonical["vertices"]
            )

            particle_error = np.linalg.norm(
                displacement, axis=1
            ).mean()

            loss += (
                args.cloth_layout_weight * particle_error
            )

    return float(loss)

def penetration_loss(
    initial_penetration,
    final_penetration,
    args):

    initial_loss = (
        initial_penetration["rigid"]
        + args.cloth_pen_weight
        * initial_penetration["cloth"]
    )

    final_loss = (
        final_penetration["rigid"]
        + args.cloth_pen_weight
        * final_penetration["cloth"]
    )

    loss = (
        args.place_geo_pen_weight * initial_loss
        + args.settled_geo_pen_weight * final_loss
    )

    return float(loss)

def total_loss(
    canonical_states,
    initial_states,
    intermediate_states,
    final_states,
    initial_penetration,
    final_penetration,
    object_names,
    args):

    e_stab = stability_loss(
        initial_states,
        final_states,
        object_names,
        args
    )

    e_vel = velocity_loss(
        intermediate_states,
        final_states,
        object_names,
        args
    )

    e_layout = layout_loss(
        canonical_states,
        final_states,
        object_names,
        args
    )

    e_pen = penetration_loss(
        initial_penetration,
        final_penetration,
        args
    )

    total = e_stab + e_vel + e_layout + e_pen

    loss_components = {
        "stability": e_stab,
        "velocity": e_vel,
        "layout": e_layout,
        "penetration": e_pen,
        "total": total
    }

    return float(total), loss_components