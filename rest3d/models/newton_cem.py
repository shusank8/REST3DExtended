import logging
import numpy as np

from rest3d.models.cem_optimizer import CEMOptimizer
from rest3d.models.newton_loss import total_loss

logger = logging.getLogger("stable_scene_opt")


def evaluate_action(
    env,
    action,
    object_names,
    canonical_states,
    args
):

    (
        initial_states,
        intermediate_states,
        final_states,
        initial_penetration,
        final_penetration
    ) = env.evaluate_candidate(
        action,
        object_names
    )

    loss, components = total_loss(
        canonical_states,
        initial_states,
        intermediate_states,
        final_states,
        initial_penetration,
        final_penetration,
        object_names,
        args
    )

    reward = -loss

    return reward, components


def optimize_placements(
    env,
    object_names,
    canonical_states,
    args,
    num_iterations
):

    n_objects = len(object_names)

    if n_objects == 0:
        return np.empty(0), 0.0, {}

    cem = CEMOptimizer(
        args,
        n_objects=n_objects
    )

    best_reward = -np.inf
    best_components = None

    for iteration in range(num_iterations):

        # Generate candidate placements
        candidates = cem.sample()

        rewards = np.full(
            len(candidates),
            -np.inf,
            dtype=np.float64
        )

        # Evaluate each candidate
        for i, action in enumerate(candidates):

            reward, components = evaluate_action(
                env,
                action,
                object_names,
                canonical_states,
                args
            )

            if not np.isfinite(reward):
                continue

            rewards[i] = reward

            if reward > best_reward:

                best_reward = reward
                best_components = components.copy()

        valid = np.isfinite(rewards)

        if valid.sum() < cem.n_elite:
            raise RuntimeError(
                "Insufficient valid CEM candidates"
            )

        # Update sampling distribution
        cem.update(
            candidates[valid],
            rewards[valid]
        )

        logger.info(
            f"[Newton CEM] "
            f"Iteration {iteration + 1}/{num_iterations} | "
            f"Best loss: {-best_reward:.6f}"
        )

        logger.info(
            f"Loss components: {best_components}"
        )

    best_action, mean_action = cem.get_final_action()

    return best_action, best_reward, best_components