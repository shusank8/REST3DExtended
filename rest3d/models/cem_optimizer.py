import numpy as np

class CEMOptimizer:
    def __init__(self, args, n_objects=1):
        self.args       = args
        self.n_objects  = n_objects
        self.act_dim    = n_objects * args.act_dim
        self.pop_size   = args.cem_pop_size
        self.n_elite    = max(1, int(args.cem_pop_size * args.cem_elite_frac))
        self.cem_iters_joint    = args.cem_iters_joint
        self.cem_iters_subtree  = args.cem_iters_subtree
        self.reward_threshold   = getattr(args, "reward_threshold", -0.01)
        self.keep_best          = getattr(args, "keep_best", False)
        self.update_use_only_best = getattr(args, "update_use_only_best", False)
        self.std_update_mode    = getattr(args, "std_update_mode", "topk_std")
        self.decay_std_rate     = getattr(args, "decay_std_rate", 0.95)
        self.cem_final_best     = getattr(args, "cem_final_best", False)
        init_mean_6 = np.array([
            getattr(args, "init_trans_x_mean",   0.0),
            getattr(args, "init_trans_y_mean",   0.0),
            getattr(args, "init_trans_z_mean",   0.0),
            getattr(args, "init_rot_roll_mean",  0.0),
            getattr(args, "init_rot_pitch_mean", 0.0),
            getattr(args, "init_rot_yaw_mean",   0.0),
        ], dtype=np.float32)
        init_std_6 = np.array([
            getattr(args, "init_trans_x_std",   0.5),
            getattr(args, "init_trans_y_std",   0.1),
            getattr(args, "init_trans_z_std",   0.5),
            getattr(args, "init_rot_roll_std",  0.5),
            getattr(args, "init_rot_pitch_std", 0.5),
            getattr(args, "init_rot_yaw_std",   0.5),
        ], dtype=np.float32)
        self._init_mean = np.tile(init_mean_6, n_objects)
        self._init_std  = np.tile(init_std_6,  n_objects)
        self._global_best_reward = -np.inf
        self._best_action = None
        self._best_reward = -np.inf
        self.reset()

    def reset(self):
        self.mean = self._init_mean.copy()
        self.std  = self._init_std.copy()
        self._last_elites = None
        self._prev_elites = None

    def warm_start(self, mode, alpha=0.8):
        prev_mean   = self.mean.copy()
        prev_std    = self.std.copy()
        prev_elites = self._last_elites
        self._last_elites = None
        if mode == "prev_mean":
            self.mean = prev_mean
            self.std  = self._init_std.copy()
            self._prev_elites = None
        elif mode == "prev_mean_std":
            self.mean = prev_mean
            self.std  = prev_std
            self._prev_elites = None
        elif mode == "momentum":
            self.mean = alpha * prev_mean + (1.0 - alpha) * self._init_mean
            self.std  = self._init_std.copy()
            self._prev_elites = None
        elif mode == "icem":
            self.mean = prev_mean
            self.std  = prev_std
            self._prev_elites = prev_elites
        elif mode == "warm_start_best":
            if self._best_action is not None:
                self.mean = self._best_action.copy()
            else:
                self.mean = prev_mean
            self.std  = self._init_std.copy()
            self._prev_elites = None

    def sample(self, n=None):
        n = n if n is not None else self.pop_size
        samples = np.random.randn(n, self.act_dim) * self.std + self.mean
        prev = self._prev_elites
        if prev is not None:
            n_carry = min(len(prev), n)
            samples[-n_carry:] = prev[-n_carry:]
            self._prev_elites = None
        return samples

    def _nes_rank_utilities(self, n):
        return (np.arange(n, dtype=np.float32) - (n - 1) * 0.5) / n

    def update(self, samples, rewards):
        idx_best = int(np.argmax(rewards))
        if rewards[idx_best] > self._best_reward:
            self._best_reward = float(rewards[idx_best])
            self._best_action = samples[idx_best].copy()
        update_mode = getattr(self.args, "cem_update_mode", "cem")
        if update_mode == "nes":
            if self.keep_best and self._best_action is not None:
                aug_samples = np.vstack([samples, self._best_action[None]])
                aug_rewards = np.append(rewards, self._best_reward)
            else:
                aug_samples = samples
                aug_rewards = rewards
            n_aug = len(aug_samples)
            sort_idx = np.argsort(aug_rewards)
            utils    = self._nes_rank_utilities(n_aug)
            u = np.empty(n_aug, dtype=np.float32)
            u[sort_idx] = utils
            d = self.act_dim
            eta_mu    = getattr(self.args, "nes_lr_mu", 1.0)
            eta_sigma = getattr(self.args, "nes_lr_sigma",
                                (3.0 + np.log(d)) / (5.0 * np.sqrt(d)))
            eps = (aug_samples - self.mean) / (self.std + 1e-8)
            grad_mu    = (u[:, None] * eps).mean(axis=0)
            grad_sigma = (u[:, None] * (eps ** 2 - 1.0)).mean(axis=0)
            self.mean = self.mean + eta_mu * self.std * grad_mu
            self.std  = np.maximum(self.std * np.exp(eta_sigma * 0.5 * grad_sigma), 1e-5)
            elite_idx = np.argpartition(rewards, -self.n_elite)[-self.n_elite:]
            self._last_elites = samples[elite_idx].copy()
        else:
            elite_idx = np.argpartition(rewards, -self.n_elite)[-self.n_elite:]
            elites = samples[elite_idx].copy()
            if self.keep_best and self._best_action is not None:
                worst = np.argmin(rewards[elite_idx])
                elites[worst] = self._best_action
            if self.update_use_only_best:
                self.mean = elites[-1].copy()
                if self.std_update_mode == "same_std":
                    pass
                elif self.std_update_mode == "decay_std":
                    self.std = self.std * self.decay_std_rate
                else:
                    self.std = elites.std(axis=0) + 1e-5
            else:
                self.mean = elites.mean(axis=0)
                self.std  = elites.std(axis=0) + 1e-5
            self._last_elites = elites.copy()

    def converged(self, rewards):
        return float(np.max(rewards)) > self.reward_threshold

    def get_final_action(self):
        if self._best_action is not None:
            return self._best_action.copy(), self.mean.copy()
        return None, self.mean.copy()


# ===================================================================
# Result saving / export
# ===================================================================

