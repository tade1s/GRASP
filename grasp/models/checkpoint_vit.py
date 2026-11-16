"""Memory-bounded native ViTDet with audited ImageNet MAE initialization."""
import torch
from torch.utils.checkpoint import checkpoint
from mmengine.logging import MMLogger
from mmdet.registry import MODELS
from grasp.vendor.vitdet.vit import ViT, get_abs_pos


@MODELS.register_module()
class CheckpointViT(ViT):
    """Same architecture/weights; recompute blocks during backward."""

    def init_weights(self):
        if self.init_cfg is None:
            raise RuntimeError(
                'ViTDet training requires pretrained MAE backbone')
        payload = torch.load(self.init_cfg['checkpoint'],
                             map_location='cpu',
                             weights_only=False)
        state = payload['model']
        expected = self.state_dict()
        required = {k for k in expected if '.rel_pos_' not in k}
        missing = required - state.keys()
        mismatch = [
            k for k in required & state.keys()
            if state[k].shape != expected[k].shape
        ]
        if missing or mismatch:
            raise RuntimeError(
                f'Incomplete MAE encoder: {missing}, {mismatch}')
        compatible = {k: v for k, v in state.items() if k in expected}
        loaded = self.load_state_dict(compatible, strict=False)
        if any('.rel_pos_' not in k for k in loaded.missing_keys):
            raise RuntimeError(loaded)
        self.pretrain_audit = dict(
            loaded_keys=len(compatible),
            loaded_parameters=sum(v.numel() for v in compatible.values()),
            new_zero_relative_position_keys=loaded.missing_keys,
            unused_pretrain_keys=sorted(state.keys() - compatible.keys()),
            checkpoint=str(self.init_cfg['checkpoint']),
            dataset='ImageNet-1K',
            method='MAE self-supervised',
            coco_detector_initialization=False)
        MMLogger.get_current_instance().info(
            f'MAE_INIT_AUDIT {self.pretrain_audit}')
        self._is_init = True

    def forward(self, x):
        x = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + get_abs_pos(self.pos_embed, self.pretrain_use_cls_token,
                                (x.shape[1], x.shape[2]))
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x.permute(0, 3, 1, 2)
