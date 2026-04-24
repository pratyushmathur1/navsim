from typing import Dict, List

import numpy as np
import torch

from navsim.common.dataclasses import AgentInput
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder


class DeepMonocularFeatureBuilder(AbstractFeatureBuilder):
    """Feature builder that adapts NAVSIM AgentInput to DeepMonocularModel inputs."""

    def get_unique_name(self) -> str:
        return "deep_monocular_feature"

    @staticmethod
    def _map_intent(driving_command: np.ndarray) -> int:
        """Map NAVSIM 4-way command vector to Waymo 1-3 intent."""
        if driving_command is None or len(driving_command) == 0:
            return 1
        command_idx = int(np.argmax(np.asarray(driving_command)))
        # NAVSIM commands: left/straight/right/unknown -> Waymo: 2/1/3/1
        if command_idx == 0:
            return 2
        if command_idx == 1:
            return 1
        if command_idx == 2:
            return 3
        return 1

    @staticmethod
    def _resample_to_sixteen(past_array: np.ndarray) -> np.ndarray:
        """Resample NAVSIM history to the 16-step history expected by DeepMonocular."""
        if past_array.shape[0] == 16:
            return past_array.astype(np.float32)

        src_steps = np.linspace(0.0, 1.0, num=past_array.shape[0], dtype=np.float32)
        dst_steps = np.linspace(0.0, 1.0, num=16, dtype=np.float32)
        out = np.zeros((16, past_array.shape[1]), dtype=np.float32)
        for feat_idx in range(past_array.shape[1]):
            out[:, feat_idx] = np.interp(dst_steps, src_steps, past_array[:, feat_idx])
        return out

    def compute_features(self, agent_input: AgentInput) -> Dict[str, torch.Tensor]:
        # Camera: use current front camera.
        cam_f0 = agent_input.cameras[-1].cam_f0.image
        if cam_f0 is None:
            raise ValueError("cam_f0 image is required for DeepMonocularFeatureBuilder.")
        cam_tensor = torch.from_numpy(np.asarray(cam_f0)).permute(2, 0, 1).contiguous()

        # DeepMonocularModel accesses images[1]; provide a 6-camera list-like tensor with front at index 1.
        camera_stack: List[torch.Tensor] = [cam_tensor, cam_tensor, cam_tensor, cam_tensor, cam_tensor, cam_tensor]

        # Build (H, 6): x, y, vx, vy, ax, ay from ego statuses and resample to 16 steps.
        hist = []
        for ego_status in agent_input.ego_statuses:
            hist.append(
                [
                    float(ego_status.ego_pose[0]),
                    float(ego_status.ego_pose[1]),
                    float(ego_status.ego_velocity[0]),
                    float(ego_status.ego_velocity[1]),
                    float(ego_status.ego_acceleration[0]),
                    float(ego_status.ego_acceleration[1]),
                ]
            )
        past = self._resample_to_sixteen(np.asarray(hist, dtype=np.float32))

        intent = self._map_intent(np.asarray(agent_input.ego_statuses[-1].driving_command))

        return {
            "PAST": torch.from_numpy(past),
            # Shape expected by model forward: list-like cameras; stack to (N_CAM, C, H, W).
            "IMAGES": torch.stack(camera_stack, dim=0),
            "INTENT": torch.tensor(intent, dtype=torch.long),
        }

