import os
import sys
from typing import Any, Dict, List, Optional

import torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SensorConfig
from navsim.common.enums import StateSE2Index
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder

from .deep_monocular_features import DeepMonocularFeatureBuilder


def _append_robotvision_path() -> None:
    robotvision_root = os.environ.get(
        "ROBOTVISION_E2E_ROOT",
        "/anvil/scratch/x-pmathur1/robotvision/src/camera-based-e2e",
    )
    if robotvision_root not in sys.path:
        sys.path.append(robotvision_root)


class DeepMonocularAgent(AbstractAgent):
    """NAVSIM wrapper for DeepMonocularModel inference."""

    def __init__(
        self,
        checkpoint_path: Optional[str],
        trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=5.0, interval_length=0.25),
        sam_model_name: str = "timm/vit_pe_spatial_small_patch16_512.fb",
        n_blocks: int = 4,
        n_proposals: int = 50,
    ):
        super().__init__(trajectory_sampling)
        _append_robotvision_path()

        from models.feature_extractors import SAMFeatures  # pylint: disable=import-error
        from models.monocular import DeepMonocularModel  # pylint: disable=import-error

        self._checkpoint_path = checkpoint_path
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._feature_builder = DeepMonocularFeatureBuilder()
        out_dim = self._trajectory_sampling.num_poses * 2
        self._model = DeepMonocularModel(
            feature_extractor=SAMFeatures(model_name=sam_model_name, frozen=True),
            out_dim=out_dim,
            n_blocks=n_blocks,
            n_proposals=n_proposals,
        )

    def name(self) -> str:
        return self.__class__.__name__

    def initialize(self) -> None:
        if self._checkpoint_path is None:
            raise ValueError("DeepMonocularAgent requires a valid checkpoint_path.")

        _append_robotvision_path()
        from models.base_model import LitModel  # pylint: disable=import-error

        checkpoint: Dict[str, Any] = torch.load(self._checkpoint_path, map_location="cpu")
        if "state_dict" in checkpoint:
            lit_model = LitModel.load_from_checkpoint(
                self._checkpoint_path,
                model=self._model,
                lr=1e-4,
                map_location="cpu",
                weights_only=False,
            )
            self._model = lit_model.model
        else:
            self._model.load_state_dict(checkpoint)

        self._model.to(self._device)
        self._model.eval()
        for param in self._model.parameters():
            param.requires_grad = False

    def get_sensor_config(self) -> SensorConfig:
        history_steps = [3]
        return SensorConfig(
            cam_f0=history_steps,
            cam_l0=False,
            cam_l1=False,
            cam_l2=False,
            cam_r0=False,
            cam_r1=False,
            cam_r2=False,
            cam_b0=False,
            lidar_pc=False,
        )

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        return [self._feature_builder]

    @staticmethod
    def _compute_heading_from_xy(xy: torch.Tensor) -> torch.Tensor:
        # xy shape: (B, T, 2)
        delta = xy[:, 1:, :] - xy[:, :-1, :]
        heading_tail = torch.atan2(delta[..., 1], delta[..., 0])
        heading0 = heading_tail[:, :1]
        return torch.cat([heading0, heading_tail], dim=1)

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        past = features["PAST"].to(self._device)
        images = features["IMAGES"].to(self._device)
        intent = features["INTENT"].to(self._device)

        # DeepMonocular expects a list of camera tensors where images[1] is front.
        # Convert batched (B, N_CAM, C, H, W) to list length N_CAM of (B, C, H, W).
        image_list = [images[:, cam_idx] for cam_idx in range(images.shape[1])]
        model_out = self._model({"PAST": past, "IMAGES": image_list, "INTENT": intent})

        traj_flat = model_out["trajectory"]
        scores = model_out.get("scores")
        t_steps = self._trajectory_sampling.num_poses
        traj = traj_flat.view(traj_flat.size(0), -1, t_steps, 2)
        if scores is None:
            best_idx = torch.zeros(traj.size(0), dtype=torch.long, device=traj.device)
        else:
            best_idx = scores.argmin(dim=1)
        batch_indices = torch.arange(traj.size(0), device=traj.device)
        xy = traj[batch_indices, best_idx]  # (B, T, 2)
        heading_raw = model_out.get("heading")
        if heading_raw is not None:
            heading_all = heading_raw.view(traj.size(0), -1, t_steps)
            heading = heading_all[batch_indices, best_idx]
        else:
            heading = self._compute_heading_from_xy(xy)

        poses = torch.zeros(xy.size(0), xy.size(1), StateSE2Index.size(), device=xy.device, dtype=xy.dtype)
        poses[..., StateSE2Index.X] = xy[..., 0]
        poses[..., StateSE2Index.Y] = xy[..., 1]
        poses[..., StateSE2Index.HEADING] = heading
        return {"trajectory": poses}

