"""Shared input and scoring utilities."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[3]
HISTORY_START, HISTORY_END = 12, 19
FUTURE_START, FUTURE_END = 20, 25

@dataclass(frozen=True)
class CandidateErrors:
    possible: np.ndarray
    impossible: np.ndarray
    frame_spans: np.ndarray

    def __post_init__(self) -> None:
        possible = np.asarray(self.possible, dtype=np.float64).reshape(-1)
        impossible = np.asarray(self.impossible, dtype=np.float64).reshape(-1)
        spans = np.asarray(self.frame_spans, dtype=np.int64)
        if spans.ndim == 1:
            spans = np.stack([spans, spans], axis=1)
        if possible.size == 0 or possible.shape != impossible.shape:
            raise ValueError("candidate errors must be equally shaped non-empty vectors")
        if not np.isfinite(possible).all() or not np.isfinite(impossible).all():
            raise ValueError("candidate errors must be finite")
        if (possible < 0).any() or (impossible < 0).any():
            raise ValueError("candidate errors must be non-negative")
        if spans.shape != (possible.size, 2):
            raise ValueError("frame_spans must have shape [T] or [T, 2]")
        if (spans[:, 1] < spans[:, 0]).any():
            raise ValueError("frame span end cannot precede its start")
        if possible.size > 1 and (spans[1:, 0] <= spans[:-1, 1]).any():
            raise ValueError("frame spans must be ordered and non-overlapping")
        object.__setattr__(self, "possible", possible.copy())
        object.__setattr__(self, "impossible", impossible.copy())
        object.__setattr__(self, "frame_spans", spans.copy())

@dataclass(frozen=True)
class PairRecord:
    pair_id: str
    category: str
    t_ref: int
    possible_path: Path
    impossible_path: Path
    meta_path: Path


def _indexed_pngs(directory: Path) -> dict[int, Path]:
    indexed = {int(path.stem): path for path in directory.glob("*.png")}
    needed = set(range(HISTORY_START, FUTURE_END + 1))
    missing = sorted(needed - indexed.keys())
    if missing:
        raise ValueError(f"Missing frames {missing} in {directory}")
    return indexed


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).copy()


def read_pair_rgb(record: PairRecord) -> tuple[np.ndarray, np.ndarray]:
    videos = []
    for directory in (record.possible_path, record.impossible_path):
        indexed = _indexed_pngs(directory)
        frames = [_read_rgb(indexed[index]) for index in range(HISTORY_START, FUTURE_END + 1)]
        videos.append(np.stack(frames))
    possible, impossible = videos
    if not np.array_equal(possible[:8], impossible[:8]):
        raise AssertionError(f"Non-shared history: {record.pair_id}")
    if np.array_equal(possible[8:], impossible[8:]):
        raise AssertionError(f"Candidate futures do not differ: {record.pair_id}")
    return possible, impossible


def video_tensor(
    frames: np.ndarray,
    resolution: int,
    *,
    imagenet_normalize: bool = False,
    minus_one_to_one: bool = False,
) -> torch.Tensor:
    """Return [1,T,C,H,W] without exposing candidate data to a predictor."""
    value = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float() / 255.0
    value = F.interpolate(
        value, size=(resolution, resolution), mode="bilinear", align_corners=False
    )
    if imagenet_normalize:
        mean = value.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = value.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        value = (value - mean) / std
    if minus_one_to_one:
        value = (value - 0.5) / 0.5
    return value.unsqueeze(0)


def strict_state_report(model: torch.nn.Module, state: dict) -> dict:
    current = model.state_dict()
    common = current.keys() & state.keys()
    mismatch = {
        key: {"model": list(current[key].shape), "checkpoint": list(state[key].shape)}
        for key in common
        if current[key].shape != state[key].shape
    }
    missing = sorted(current.keys() - state.keys())
    unexpected = sorted(state.keys() - current.keys())
    return {
        "model_keys": len(current),
        "checkpoint_keys": len(state),
        "matched_keys": len(common - mismatch.keys()),
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatch": mismatch,
        "strict_match": not missing and not unexpected and not mismatch,
    }


def load_strict(model: torch.nn.Module, state: dict, *, assign: bool = False) -> dict:
    report = strict_state_report(model, state)
    if not report["strict_match"]:
        raise RuntimeError(json.dumps(report))
    loaded = model.load_state_dict(state, strict=True, assign=assign)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError(f"Unexpected strict-load result: {loaded}")
    if any(value.is_meta for value in model.state_dict().values()):
        raise RuntimeError("Strict load left meta tensors in model")
    return report

