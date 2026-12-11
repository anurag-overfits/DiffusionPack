import torch
import numpy as np


class DDIM:
    """
    DDIM sampler — Song et al. (2020), https://arxiv.org/abs/2010.02502.
    eta=0 → fully deterministic; eta=1 → recovers DDPM variance.
    add_noise is identical to DDPM and is only used during training.
    """

    def __init__(self, generator, num_training_steps, schedule, beta_start=0.0001, beta_end=0.02, eta=0.0):
        if schedule.lower() == "cosine":
            s = 0.008
            t = np.linspace(0, num_training_steps, num_training_steps + 1)
            f_t = np.cos((t / num_training_steps + s) / (1 + s) * (np.pi / 2)) ** 2
            betas = np.clip(1 - (f_t[1:] / f_t[:-1]), 0, 0.999)
            self.betas = torch.tensor(betas, dtype=torch.float32)
        else:
            self.betas = torch.tensor(
                np.linspace(beta_start ** 0.5, beta_end ** 0.5, num_training_steps) ** 2,
                dtype=torch.float32,
            )

        self.alphas = 1.0 - self.betas
        self.prod_alphas = torch.cumprod(self.alphas, dim=0)
        self.final_alpha_cumprod = torch.tensor(1.0)

        self.generator = generator
        self.num_training_steps = num_training_steps
        self.eta = eta
        self.time_steps = torch.from_numpy(np.arange(0, num_training_steps)[::-1].copy())

    def set_inference_timesteps(self, num_inference_steps):
        self.num_inference_steps = num_inference_steps
        step_ratio = self.num_training_steps // num_inference_steps
        timesteps = (np.arange(0, num_inference_steps) * step_ratio).round()[::-1].copy().astype(np.int64)
        self.time_steps = torch.from_numpy(timesteps)

    def get_previous_timestep(self, time_step):
        return time_step - (self.num_training_steps // self.num_inference_steps)

    def _get_variance(self, timestep, prev_timestep):
        alpha_prod_t      = self.prod_alphas[timestep]
        alpha_prod_t_prev = self.prod_alphas[prev_timestep] if prev_timestep >= 0 else self.final_alpha_cumprod
        beta_prod_t       = 1 - alpha_prod_t
        beta_prod_t_prev  = 1 - alpha_prod_t_prev
        return (beta_prod_t_prev / beta_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)

    def step(self, time_step, x_t, predicted_noise, dimensions=None, guide=None, cost_function=None, **kwargs):
        """
        One DDIM reverse step (epsilon prediction).

        Args:
            time_step:        scalar int tensor, current diffusion step t
            x_t:              noisy sample  [B, N, 3]
            predicted_noise:  ε_θ(x_t, t)  [B, N, 3]
            eta_tensor:       optional per-sample stochasticity [B, 1, 1] via kwargs
                              (use key "eta_tensor" — distinct from the guide's "eta" scalar)
        Returns:
            x_{t-1}:  [B, N, 3]
        """
        with torch.no_grad():
            prev_t = self.get_previous_timestep(time_step)

            alpha_prod_t = self.prod_alphas[time_step].to(x_t.device, dtype=x_t.dtype)
            alpha_prod_t_prev = (
                self.prod_alphas[prev_t].to(x_t.device, dtype=x_t.dtype)
                if prev_t >= 0
                else self.final_alpha_cumprod.to(x_t.device, dtype=x_t.dtype)
            )
            beta_prod_t = 1 - alpha_prod_t

            pred_original_sample = (x_t - beta_prod_t ** 0.5 * predicted_noise) / alpha_prod_t ** 0.5

            if kwargs.get("clipping", False):
                pred_original_sample = pred_original_sample.clamp(
                    kwargs.get("clip_min", -1), kwargs.get("clip_max", 1)
                )

            eta_tensor = kwargs.get("eta_tensor", None)
            variance = self._get_variance(time_step, prev_t).to(x_t.device, dtype=x_t.dtype)
            if eta_tensor is not None:
                std_dev_t = eta_tensor.to(x_t.device, dtype=x_t.dtype) * variance ** 0.5
            else:
                std_dev_t = self.eta * variance ** 0.5

            pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t ** 2).clamp(min=0) ** 0.5 * predicted_noise
            prev_sample = alpha_prod_t_prev ** 0.5 * pred_original_sample + pred_sample_direction

            if self.eta > 0 or eta_tensor is not None:
                noise = torch.randn(x_t.shape, generator=self.generator, device=x_t.device, dtype=x_t.dtype)
                prev_sample = prev_sample + std_dev_t * noise

        return prev_sample

    def add_noise(self, input, time_step):
        """Forward diffusion q(x_t | x_0) — used during training only."""
        alpha_prod = self.prod_alphas.to(device=input.device, dtype=input.dtype)
        time_step  = time_step.to(device=input.device)

        sqrt_alpha_prod = alpha_prod[time_step] ** 0.5
        sqrt_alpha_prod = sqrt_alpha_prod.flatten()
        while len(sqrt_alpha_prod.shape) < len(input.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)

        sqrt_one_minus_alpha_prod = (1.0 - alpha_prod[time_step]) ** 0.5
        sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.flatten()
        while len(sqrt_one_minus_alpha_prod.shape) < len(input.shape):
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)

        noise = torch.randn_like(input)
        return sqrt_alpha_prod * input + sqrt_one_minus_alpha_prod * noise, noise
