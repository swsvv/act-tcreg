from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig


@PreTrainedConfig.register_subclass("act_tc")
@dataclass
class ACTTCConfig(ACTConfig):
    """ACT plus a training-only temporal context (TC) loss on the ResNet18 features.

    The ACT model, its inputs at inference time and its action loss are unchanged.
    R = lambda_tc 0 (VICReg terms only), C = lambda_tc > 0.
    """

    # Window: center +- k frames, `tc_stride` dataset frames apart (30 Hz: 10 frames = 0.33 s).
    tc_k: int = 3
    tc_stride: int = 10
    # Number of consecutive centers per clip. 2 is the minimum for the temporal hinge.
    tc_centers: int = 2
    # Number of samples of the batch whose clips enter the auxiliary loss.
    tc_clips: int = 4

    tc_embed_dim: int = 256
    tc_mask_ratio: float = 0.2
    tc_hinge_coeff: float = 0.1
    tc_hinge_margin: float = 0.1

    lambda_tc: float = 0.1
    lambda_var: float = 0.1
    lambda_cov: float = 0.004
    # The projector and the context transformer start from scratch, ACT's own lr is 1e-5.
    tc_lr: float = 1e-4

    def __post_init__(self):
        super().__post_init__()
        if self.tc_centers < 2:
            raise ValueError("tc_centers must be >= 2 (the temporal hinge compares neighbouring centers)")

    @property
    def tc_frames(self) -> int:
        return 2 * self.tc_k + self.tc_centers

    @property
    def image_observation_delta_indices(self) -> list[int]:
        """Images only. The state stays a single step. Index `tc_k` is the current frame (delta 0)."""
        return [(i - self.tc_k) * self.tc_stride for i in range(self.tc_frames)]
