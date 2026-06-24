# losses_tts.py

import torch
import torch.nn as nn


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    pred/target: [B, T, C] or [B, T]
    mask: [B, T] True for valid positions
    """
    mask_f = mask.float()
    if pred.dim() == 3:
        mask_f = mask_f.unsqueeze(-1)
    loss = (pred - target) ** 2
    loss = loss * mask_f
    denom = mask_f.sum().clamp_min(1.0)
    if pred.dim() == 3:
        denom = denom * pred.size(-1)
    return loss.sum() / denom


class TTSDistillationLoss(nn.Module):
    def __init__(self, alpha_teacher: float = 0.5, hidden_weight: float = 0.1):
        super().__init__()
        self.alpha_teacher = alpha_teacher
        self.hidden_weight = hidden_weight

    def forward(self, student_out, teacher_out, gt_mel, gt_duration, mel_mask, text_mask):
        s_mel = student_out["mel"]
        s_dur = student_out["log_duration"]
        t_mel = teacher_out["mel"].detach()

        hard_mel = masked_mse(s_mel, gt_mel, mel_mask)
        soft_mel = masked_mse(s_mel, t_mel, mel_mask)
        dur_loss = masked_mse(s_dur, gt_duration, text_mask)

        loss = (1.0 - self.alpha_teacher) * hard_mel + self.alpha_teacher * soft_mel + dur_loss

        hidden_loss = s_mel.new_tensor(0.0)
        s_enc = student_out.get("encoder_hidden", None)
        t_enc = teacher_out.get("encoder_hidden", None)

        if s_enc is not None and t_enc is not None:
            n = min(len(s_enc), len(t_enc))
            for i in range(n):
                hidden_loss = hidden_loss + masked_mse(s_enc[i], t_enc[i].detach(), text_mask)
            hidden_loss = hidden_loss / max(n, 1)
            loss = loss + self.hidden_weight * hidden_loss

        return {
            "loss": loss,
            "hard_mel": hard_mel.detach(),
            "soft_mel": soft_mel.detach(),
            "dur_loss": dur_loss.detach(),
            "hidden_loss": hidden_loss.detach(),
        }
