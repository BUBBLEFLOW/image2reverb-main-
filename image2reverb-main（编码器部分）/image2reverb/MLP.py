import torch
import torch.nn as nn


class MultimodalFusionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1460, 730),
            nn.ReLU(),
            nn.Linear(730, 365)
        )

    def _apply_mask(self, x, mask):
        if mask is None:
            return x
        return x * mask.to(device=x.device, dtype=x.dtype)

    def forward(
        self,
        f_normalized,
        sp_normalized,
        rever_normalized,
        room_feat_normalized,
        modality_mask=None,
    ):
        if modality_mask is not None:
            f_normalized = self._apply_mask(f_normalized, modality_mask.get("image"))
            sp_normalized = self._apply_mask(sp_normalized, modality_mask.get("speech"))
            rever_normalized = self._apply_mask(rever_normalized, modality_mask.get("reverb"))
            room_feat_normalized = self._apply_mask(room_feat_normalized, modality_mask.get("room"))

        f_flat = f_normalized.view(f_normalized.size(0), -1)
        sp_flat = sp_normalized.view(sp_normalized.size(0), -1)
        rever_flat = rever_normalized.view(rever_normalized.size(0), -1)
        room_flat = room_feat_normalized.view(room_feat_normalized.size(0), -1)
        combined = torch.cat([f_flat, sp_flat, rever_flat, room_flat], dim=1)

        fused = self.mlp(combined)
        return fused.unsqueeze(-1).unsqueeze(-1)
