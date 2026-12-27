"""
optimizers.py — Four custom optimizers for Part 2

Category 1 (AdamW variant):       CustomAdamW
Category 2 (Variance-reduced):    Adan
Category 3 (Memory-efficient):    Adafactor
Category 4 (Matrix-based):        Muon

All subclass torch.optim.Optimizer directly — no torch.nn.optim usage.
"""

import math
from typing import Iterable, Optional, Tuple

import torch
from torch.optim import Optimizer


# ────────────────────────────────────────────────────────────────────
# 1. Custom AdamW  (Loshchilov & Hutter 2019)
# ────────────────────────────────────────────────────────────────────

class CustomAdamW(Optimizer):
    """
    Decoupled weight-decay Adam.
    
    Update rules:
      m_t = β1 * m_{t-1} + (1-β1) * g
      v_t = β2 * v_{t-1} + (1-β2) * g^2
      θ  -= lr * (m_t/(1-β1^t)) / (sqrt(v_t/(1-β2^t)) + eps)
      θ  -= lr * wd * θ   (decoupled weight decay)
    """

    def __init__(self, params: Iterable, lr: float = 1e-3,
                 betas: Tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                m, v = state["m"], state["v"]
                state["step"] += 1
                t = state["step"]

                # EMA updates
                m.mul_(b1).add_(grad, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)

                # Bias correction
                bc1 = 1.0 - b1 ** t
                bc2 = 1.0 - b2 ** t
                adjusted_lr = lr / bc1
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)

                # Adam step
                p.addcdiv_(m, denom, value=-adjusted_lr)

                # Decoupled weight decay
                if wd > 0:
                    p.mul_(1.0 - lr * wd)

        return loss


# ────────────────────────────────────────────────────────────────────
# 2. Adan  (Xie et al. 2022 — variance-reduced via Nesterov gradient)
# ────────────────────────────────────────────────────────────────────

class Adan(Optimizer):
    """
    Adaptive Nesterov Momentum.
    
    Maintains three EMAs:
      m — gradient EMA
      v — gradient-difference EMA  (g_k - g_{k-1})
      n — second moment of Nesterov gradient g + β2 * Δg
      
    Update:
      η = lr / (sqrt(n_hat) + eps)
      θ = (θ - η * (m_hat + β2 * v_hat)) / (1 + wd * η)
    """

    def __init__(self, params: Iterable, lr: float = 1e-3,
                 betas: Tuple[float, float, float] = (0.98, 0.92, 0.99),
                 eps: float = 1e-8, weight_decay: float = 0.02):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            b1, b2, b3 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["n"] = torch.zeros_like(p)
                    state["prev_grad"] = grad.clone()

                state["step"] += 1
                k = state["step"]
                m, v, n = state["m"], state["v"], state["n"]
                prev_grad = state["prev_grad"]

                # Gradient difference
                delta = grad - prev_grad

                # Three EMA updates
                m.mul_(b1).add_(grad, alpha=1.0 - b1)
                v.mul_(b2).add_(delta, alpha=1.0 - b2)

                # Nesterov gradient estimate
                g_nesterov = grad + b2 * delta
                n.mul_(b3).addcmul_(g_nesterov, g_nesterov, value=1.0 - b3)

                # Bias correction
                m_hat = m / (1.0 - b1 ** k)
                v_hat = v / (1.0 - b2 ** k)
                n_hat = n / (1.0 - b3 ** k)

                # Per-element adaptive lr
                eta = lr / (n_hat.sqrt() + eps)

                # Direction: m_hat + β2 * v_hat
                direction = m_hat + b2 * v_hat

                # Update with adaptive weight decay
                wd_factor = 1.0 + wd * eta
                p.div_(wd_factor)
                p.addcmul_(direction, eta / wd_factor, value=-1.0)

                state["prev_grad"].copy_(grad)

        return loss


# ────────────────────────────────────────────────────────────────────
# 3. Adafactor  (Shazeer & Stern 2018 — factored second moments)
# ────────────────────────────────────────────────────────────────────

def _rms(x: torch.Tensor) -> float:
    return x.norm().item() / math.sqrt(max(1, x.numel()))


class Adafactor(Optimizer):
    """
    Memory-efficient optimizer with factored 2nd-moment estimates.
    
    For 2D params, stores row + column factors instead of full v.
    Uses relative learning rate by default (no lr tuning needed).
    """

    def __init__(self, params: Iterable, lr: Optional[float] = None,
                 eps: Tuple[float, float] = (1e-30, 1e-3),
                 clip_threshold: float = 1.0, decay_rate: float = 0.8,
                 beta1: Optional[float] = None, weight_decay: float = 0.0,
                 scale_parameter: bool = True, relative_step: bool = True):
        defaults = dict(lr=lr, eps=eps, clip_threshold=clip_threshold,
                       decay_rate=decay_rate, beta1=beta1,
                       weight_decay=weight_decay, scale_parameter=scale_parameter,
                       relative_step=relative_step)
        super().__init__(params, defaults)

    @staticmethod
    def _decay_rate(step, rate):
        return min(1.0 - step ** (-rate), 1.0 - 1.0 / (step + 1))

    def _get_lr(self, group, state, param):
        if group["relative_step"]:
            min_step = 1e-6 if group["scale_parameter"] else 1e-2
            rel_lr = max(min_step, group["eps"][1])
            if group["scale_parameter"]:
                return rel_lr * max(group["eps"][1], _rms(param))
            return rel_lr
        return group["lr"]

    @staticmethod
    def _reconstruct_factored(row_factor, col_factor):
        """V_hat = row_factor * col_factor / mean(col_factor)"""
        rf = (row_factor / row_factor.mean(dim=-1, keepdim=True)).rsqrt_()
        cf = col_factor.rsqrt()
        return torch.outer(rf.flatten(), cf.flatten())

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            eps1, eps2 = group["eps"]
            clip_threshold = group["clip_threshold"]
            beta1 = group["beta1"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                use_factored = grad.dim() >= 2

                if len(state) == 0:
                    state["step"] = 0
                    if use_factored:
                        state["row_var"] = torch.zeros(grad.shape[:-1], device=p.device, dtype=p.dtype)
                        state["col_var"] = torch.zeros(grad.shape[:-2] + grad.shape[-1:], device=p.device, dtype=p.dtype)
                    else:
                        state["full_var"] = torch.zeros_like(p)
                    if beta1 is not None:
                        state["exp_avg"] = torch.zeros_like(p)

                state["step"] += 1
                rho = self._decay_rate(state["step"], group["decay_rate"])
                lr = self._get_lr(group, state, p)

                # Second moment update
                if use_factored:
                    rv, cv = state["row_var"], state["col_var"]
                    rv.mul_(rho).add_(grad.pow(2).mean(dim=-1), alpha=1.0 - rho)
                    cv.mul_(rho).add_(grad.pow(2).mean(dim=-2), alpha=1.0 - rho)
                    update = self._reconstruct_factored(rv, cv) * grad
                else:
                    fv = state["full_var"]
                    fv.mul_(rho).addcmul_(grad, grad, value=1.0 - rho)
                    update = grad / (fv + eps1).sqrt()

                # Clip update by RMS
                u_rms = _rms(update)
                if u_rms > clip_threshold:
                    update.mul_(clip_threshold / u_rms)

                # Optional momentum
                if beta1 is not None:
                    exp_avg = state["exp_avg"]
                    exp_avg.mul_(beta1).add_(update, alpha=1.0 - beta1)
                    update = exp_avg

                # Weight decay
                if wd > 0:
                    p.mul_(1.0 - lr * wd)

                p.add_(update, alpha=-lr)

        return loss


# ────────────────────────────────────────────────────────────────────
# 4. Muon  (Kosson et al. 2024 — spectral steepest descent)
# ────────────────────────────────────────────────────────────────────

def _newton_schulz_orthogonalize(G: torch.Tensor, num_iters: int = 5) -> torch.Tensor:
    """
    Approximate G * (G^T G)^{-1/2} via quintic Newton-Schulz iteration.
    This makes the update have unit singular values (spectral norm step).
    """
    assert G.dim() == 2
    orig_dtype = G.dtype
    X = G.float()
    X = X / X.norm(p="fro").clamp(min=1e-12)

    # Quintic coefficients (Keller Jordan's optimized values)
    a, b, c = 3.4445, -4.7750, 2.0315

    transposed = X.shape[0] < X.shape[1]
    if transposed:
        X = X.T

    for _ in range(num_iters):
        A = X.T @ X
        B = b * A + c * (A @ A)
        X = a * X + X @ B

    if transposed:
        X = X.T

    return X.to(orig_dtype)


class Muon(Optimizer):
    """
    Matrix-based optimizer using Newton-Schulz orthogonalization.
    
    For 2D weight matrices: Nesterov momentum + spectral normalization.
    For 1D params (biases, LN): falls back to AdamW internally.
    """

    def __init__(self, params: Iterable, lr: float = 0.02,
                 momentum: float = 0.95, nesterov: bool = True,
                 ns_iters: int = 5,
                 fallback_lr: float = 3e-4,
                 fallback_betas: Tuple[float, float] = (0.9, 0.999),
                 fallback_eps: float = 1e-8,
                 fallback_wd: float = 0.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                       ns_iters=ns_iters, fallback_lr=fallback_lr,
                       fallback_betas=fallback_betas, fallback_eps=fallback_eps,
                       fallback_wd=fallback_wd)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            ns_iters = group["ns_iters"]
            fb_lr = group["fallback_lr"]
            fb_b1, fb_b2 = group["fallback_betas"]
            fb_eps = group["fallback_eps"]
            fb_wd = group["fallback_wd"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                is_matrix = grad.dim() == 2
                # Allow param groups to override
                if "use_muon" in group and not group["use_muon"]:
                    is_matrix = False

                if is_matrix:
                    # ── Muon path: Nesterov + Newton-Schulz ──
                    if len(state) == 0:
                        state["step"] = 0
                        state["momentum_buf"] = torch.zeros_like(grad)

                    state["step"] += 1
                    buf = state["momentum_buf"]

                    buf.mul_(mu).add_(grad)
                    if nesterov:
                        effective = grad + mu * buf
                    else:
                        effective = buf

                    ortho_update = _newton_schulz_orthogonalize(effective, ns_iters)
                    scale = max(1, ortho_update.size(0) / ortho_update.size(1)) ** 0.5
                    p.add_(ortho_update, alpha=-lr * scale)

                else:
                    # ── AdamW fallback for 1D params ──
                    if len(state) == 0:
                        state["step"] = 0
                        state["m"] = torch.zeros_like(p)
                        state["v"] = torch.zeros_like(p)

                    state["step"] += 1
                    t = state["step"]
                    m, v = state["m"], state["v"]

                    m.mul_(fb_b1).add_(grad, alpha=1.0 - fb_b1)
                    v.mul_(fb_b2).addcmul_(grad, grad, value=1.0 - fb_b2)

                    # IMPORTANT: Use group["lr"] here so the scheduler actually warms it up!
                    step_size = lr / (1.0 - fb_b1 ** t)
                    denom = (v.sqrt() / math.sqrt(1.0 - fb_b2 ** t)).add_(fb_eps)

                    p.addcdiv_(m, denom, value=-step_size)
                    if fb_wd > 0:
                        p.mul_(1.0 - lr * fb_wd)

        return loss


class Lion(Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super(Lion, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
                
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                    
                grad = p.grad
                p.data.mul_(1 - group['lr'] * group['weight_decay'])

                state = self.state[p]
                if len(state) == 0:
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avg = state['exp_avg']
                beta1, beta2 = group['betas']

                update = exp_avg * beta1 + grad * (1 - beta1)
                p.data.add_(torch.sign(update), alpha=-group['lr'])
                
                exp_avg.mul_(beta2).add_(grad, alpha=1 - beta2)
                
        return loss

class SophiaH(Optimizer):
    """
    Sophia-H (Simplified proxy using squared gradients as diagonal Hessian approximation).
    A full Sophia implementation requires a second backward pass or Hutchinson's estimator 
    to get the true Hessian diagonal. We approximate it here for simplicity.
    """
    def __init__(self, params, lr=1e-3, betas=(0.965, 0.99), rho=0.04, weight_decay=1e-1):
        defaults = dict(lr=lr, betas=betas, rho=rho, weight_decay=weight_decay)
        super(SophiaH, self).__init__(params, defaults)
        
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
                
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None: continue
                
                grad = p.grad
                p.data.mul_(1 - group['lr'] * group['weight_decay'])
                
                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p)
                    # Proxy for Hessian diagonal (using squared gradients)
                    state['hessian_diag'] = torch.zeros_like(p)
                    
                exp_avg = state['exp_avg']
                hessian_diag = state['hessian_diag']
                beta1, beta2 = group['betas']
                state['step'] += 1
                
                # Update momentum
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                
                # Update Hessian proxy
                hessian_diag.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                # BIAS CORRECTION (Missing in your friend's implementation!)
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                
                exp_avg_hat = exp_avg / bias_correction1
                hessian_diag_hat = hessian_diag / bias_correction2
                
                # Calculate update
                hessian_clamped = torch.maximum(hessian_diag_hat, torch.tensor(group['rho'], device=p.device))
                update = exp_avg_hat / hessian_clamped
                
                # CLIPPING (This is the "Clipped" in Second-order Clipped Stochastic Optimization)
                clip_val = 0.01  # Standard clip value for Sophia
                update = torch.clamp(update, -clip_val, clip_val)
                
                p.data.add_(update, alpha=-group['lr'])
                
        return loss

class MarsAdamW(Optimizer):
    """
    MARS-AdamW: variance-reduced AdamW optimizer.

    Uses the MARS scaled stochastic recursive momentum correction:
        c_t = g_t + gamma * beta1/(1-beta1) * (g_t - g_{t-1})

    The corrected gradient is clipped to unit norm, then used
    for AdamW-style first/second moment updates.

    1D parameters fall back to standard AdamW, as recommended
    by the MARS implementation.
    """

    def __init__(
        self,
        params,
        lr: float = 3e-3,
        betas: tuple = (0.95, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        gamma: float = 0.025,
        optimize_1d: bool = False,
        lr_1d_factor: float = 1.0,
        betas_1d: tuple = (0.9, 0.95),
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            gamma=gamma,
            optimize_1d=optimize_1d,
            lr_1d_factor=lr_1d_factor,
            betas_1d=betas_1d,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            gamma = group["gamma"]
            optimize_1d = group["optimize_1d"]
            lr_1d_factor = group["lr_1d_factor"]
            beta1_1d, beta2_1d = group["betas_1d"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    state["last_grad"] = torch.zeros_like(p)

                state["step"] += 1
                step = state["step"]

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                last_grad = state["last_grad"]

                # ---------------------------------------------------------
                # 1D parameters: AdamW fallback
                # ---------------------------------------------------------
                if grad.dim() < 2 and not optimize_1d:
                    exp_avg.mul_(beta1_1d).add_(
                        grad, alpha=1.0 - beta1_1d
                    )
                    exp_avg_sq.mul_(beta2_1d).addcmul_(
                        grad, grad, value=1.0 - beta2_1d
                    )

                    bias_correction1 = 1.0 - beta1_1d ** step
                    bias_correction2 = 1.0 - beta2_1d ** step

                    denom = (
                        exp_avg_sq.sqrt() /
                        math.sqrt(bias_correction2)
                    ).add_(eps)

                    update = (
                        exp_avg / bias_correction1
                    ) / denom

                    # AdamW decoupled weight decay
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)

                    p.add_(
                        update,
                        alpha=-lr * lr_1d_factor
                    )

                    continue

                # ---------------------------------------------------------
                # MARS path
                # ---------------------------------------------------------

                # First step has no previous-gradient information.
                if step == 1:
                    c_t = grad.clone()
                else:
                    correction = (
                        gamma * beta1 / (1.0 - beta1)
                    )
                    c_t = grad + correction * (grad - last_grad)

                # Clip corrected gradient to unit norm.
                c_norm = torch.norm(c_t)

                if c_norm > 1.0:
                    c_t = c_t / c_norm

                # MARS first moment
                exp_avg.mul_(beta1).add_(
                    c_t,
                    alpha=1.0 - beta1
                )

                # MARS-AdamW second moment
                exp_avg_sq.mul_(beta2).addcmul_(
                    c_t,
                    c_t,
                    value=1.0 - beta2
                )

                # Bias corrections
                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step

                denom = (
                    exp_avg_sq.sqrt() /
                    math.sqrt(bias_correction2)
                ).add_(eps)

                update = (
                    exp_avg / bias_correction1
                ) / denom

                # Decoupled weight decay
                if wd > 0:
                    p.mul_(1.0 - lr * wd)

                p.add_(update, alpha=-lr)

                # Save gradient for next MARS correction
                last_grad.copy_(grad)

        return loss

# ── Registry ──────────────────────────────────────────────────────
OPTIMIZER_REGISTRY = {
    "adamw": CustomAdamW,
    "mars": MarsAdamW,
    "muon": Muon,
    "lion": Lion,
    "sophia": SophiaH,
}
