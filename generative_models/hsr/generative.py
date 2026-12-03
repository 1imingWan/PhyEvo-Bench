"""Closed-form input fusion with a shared, within-location covariance.

Historical ranges and object/background geometry are supplied by the caller. No rendering response
probe, beta search, or terminal rollout is performed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import torch


@dataclass(frozen=True)
class MetricConfig:
    delta: float = 1e-6
    batch_size: int = 2048

    def __post_init__(self):
        if self.delta <= 0 or self.batch_size < 1:
            raise ValueError("Positive covariance regularizer and batch size required")


def full_precision(function):
    @wraps(function)
    def wrapped(first, *args, **kwargs):
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.autocast(device_type=first.device.type, enabled=False):
                return function(first, *args, **kwargs)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous
    return wrapped


@full_precision
def shared_covariance(references, valid, config=MetricConfig()):
    """Each row is a distinct canonical source location, not a target copy.

    references: [source_location, historical_source, channel].
    valid: [source_location, historical_source].
    """
    if references.ndim != 3 or valid.shape != references.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("Expected reference [P,R,d] with boolean validity [P,R]")
    values = references.float()
    if not bool(torch.isfinite(values[valid]).all()):
        raise ValueError("Historical references must be finite")
    dim = values.shape[-1]
    eye = torch.eye(dim, dtype=torch.float32, device=values.device)
    counts = valid.sum(1)
    eligible = counts >= 2
    degrees = int((counts[eligible] - 1).sum().item())
    scatter = torch.zeros((dim, dim), dtype=torch.float32, device=values.device)
    if degrees:
        ids = eligible.nonzero(as_tuple=True)[0]
        for start in range(0, len(ids), config.batch_size):
            take = ids[start:start+config.batch_size]
            batch = values[take]
            supported = valid[take]
            means = torch.where(supported[..., None], batch, torch.zeros_like(batch)).sum(1) / counts[take, None]
            residuals = torch.where(supported[..., None], batch-means[:, None], torch.zeros_like(batch))
            residuals = residuals.reshape(-1, dim)
            scatter += residuals.T @ residuals
        sample = scatter / degrees
        trace = sample.diagonal().sum()
        trace_square = sample.square().sum()
        numerator = (1 - 2 / dim) * trace_square + trace.square()
        denominator = (degrees + 1 - 2 / dim) * (trace_square-trace.square()/dim).clamp_min(0)
        lam = (numerator / denominator).clamp(0, 1) if bool(denominator > 0) else trace.new_tensor(1.0)
        covariance = (1-lam) * sample + (lam*trace/dim + config.delta) * eye
        fallback = False
    else:
        sample = scatter
        covariance = config.delta * eye
        lam = values.new_tensor(1.0)
        fallback = True
    if not bool(torch.isfinite(covariance).all()):
        raise FloatingPointError("Nonfinite shared covariance")
    chol, info = torch.linalg.cholesky_ex(covariance)
    if bool(info != 0):
        raise FloatingPointError("Configured covariance is not positive definite in FP32")
    return covariance, chol, dict(source_locations=len(values),
                                  locations_with_multiple_sources=int(eligible.sum()),
                                  residual_degrees_of_freedom=degrees,
                                  oas_lambda=float(lam), delta=config.delta,
                                  isotropic_no_history_fallback=fallback,
                                  arithmetic_dtype="torch.float32",
                                  sample_covariance=sample.detach().cpu(),
                                  covariance=covariance.detach().cpu())


def squared_distance(difference, chol):
    shape = difference.shape[:-1]
    vectors = difference.float().reshape(-1, difference.shape[-1])
    whitened = torch.linalg.solve_triangular(chol, vectors.T.contiguous(), upper=False)
    return whitened.square().sum(0).reshape(shape).clamp_min(0)


def minimum_input_fusion(current, references, valid, anchors, chol, config=MetricConfig(), *, historical_range):
    if current.ndim != 2 or references.ndim != 3:
        raise ValueError("Expected current [N,d] and references [N,R,d]")
    if references.shape[0] != len(current) or references.shape[-1] != current.shape[-1]:
        raise ValueError("Current and reference geometry differ")
    if valid.shape != references.shape[:2] or anchors.shape != (len(current),):
        raise ValueError("Reference mask or selected source shape mismatch")
    if valid.dtype != torch.bool or anchors.dtype != torch.long:
        raise ValueError("Reference mask must be boolean and anchors int64")
    if not bool(torch.isfinite(current).all()) or not bool(torch.isfinite(references[valid]).all()):
        raise ValueError("Finite input and historical features required")
    if len({v.device for v in [current, references, valid, anchors, chol]}) != 1:
        raise ValueError("Inputs and shared metric must use the same device")
    if historical_range.shape != (len(current),) or historical_range.device != current.device:
        raise ValueError("Historical range shape or device mismatch")
    if not bool(torch.isfinite(historical_range).all()) or bool((historical_range < 0).any()):
        raise ValueError("Historical ranges must be finite and nonnegative")
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast(device_type=current.device.type, enabled=False):
            x = current.float()
            refs = references.float()
            proposal = x.clone()
            count = valid.sum(1)
            records = dict(beta=torch.zeros(len(x), device=x.device),
                           D=torch.zeros(len(x), device=x.device),
                           rho=torch.zeros(len(x), device=x.device),
                           input_distance=torch.zeros(len(x), device=x.device),
                           source_counts=count,
                           selected_reference_valid=torch.zeros(len(x), dtype=torch.bool, device=x.device))
            if references.shape[1] == 0:
                return proposal, records
            available = (count > 0) & (anchors >= 0) & (anchors < refs.shape[1])
            selected_valid = valid[torch.arange(len(x), device=x.device), anchors.clamp(0, refs.shape[1]-1)]
            available &= selected_valid
            records["selected_reference_valid"] = available
            ids = available.nonzero(as_tuple=True)[0]
            for start in range(0, len(ids), config.batch_size):
                take = ids[start:start+config.batch_size]
                rr = refs[take]
                r = rr[torch.arange(len(take), device=x.device), anchors[take]]
                D = squared_distance(x[take]-r, chol)
                rho = historical_range[take].float()
                beta = torch.zeros_like(D)
                outside = D > rho
                beta[outside] = (1-torch.sqrt(rho[outside]/D[outside])).clamp(0, 1)
                mixed = (1-beta[:, None]) * x[take] + beta[:, None] * r
                proposal[take] = mixed
                records["beta"][take] = beta
                records["D"][take] = D
                records["rho"][take] = rho
                records["input_distance"][take] = squared_distance(mixed-r, chol)
            if not bool(torch.isfinite(proposal).all()):
                raise FloatingPointError("Nonfinite reference proposal")
            return proposal, records
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32


def clean_estimate(z, prediction, sigma):
    value = torch.as_tensor(sigma, dtype=z.dtype, device=z.device)
    return z-value*prediction


def reference_input(z, raw_prediction, proposal, sigma):
    value = torch.as_tensor(sigma, dtype=z.dtype, device=z.device)
    if value.numel() != 1 or not bool((value > 0) & (value <= 1)):
        raise ValueError("Reference input requires one original sigma in (0,1]")
    current = clean_estimate(z, raw_prediction, value)
    return z+(1-value)*(proposal-current)


def prediction_at_original_state(z, z_reference, reference_prediction, sigma):
    value = torch.as_tensor(sigma, dtype=z.dtype, device=z.device)
    reference_clean = z_reference-value*reference_prediction
    return (z-reference_clean)/value
