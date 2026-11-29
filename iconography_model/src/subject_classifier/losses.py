import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. 반드시 import torch보다 먼저 실행해야 한다.

import torch
import torch.nn as nn


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss for Multi-Label Classification (Ben-Baruch et al., 2020).

    plan §6.2: class 불균형(72개 subject 중 다수가 희귀) 대응을 위해 쓴다.
    외부 mask를 곱해, ArtDL 샘플은 annotation이 있는 10개 class에만 loss를 계산한다 (plan §6.1 masked loss).
    """

    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits, targets, mask=None):
        """logits, targets, mask: (B, C). mask는 1=loss에 포함, 0=제외."""
        prob = torch.sigmoid(logits)
        prob_pos = prob
        prob_neg = 1 - prob
        if self.clip is not None and self.clip > 0:
            prob_neg = (prob_neg + self.clip).clamp(max=1)

        loss_pos = targets * torch.log(prob_pos.clamp(min=self.eps))
        loss_neg = (1 - targets) * torch.log(prob_neg.clamp(min=self.eps))

        pt_pos = prob_pos * targets
        pt_neg = prob_neg * (1 - targets)
        focal_weight = torch.pow(1 - pt_pos - pt_neg, self.gamma_pos * targets + self.gamma_neg * (1 - targets))

        loss = -(loss_pos + loss_neg) * focal_weight
        if mask is not None:
            loss = loss * mask
            denom = mask.sum().clamp(min=1.0)
        else:
            denom = loss.numel()
        return loss.sum() / denom


if __name__ == "__main__":
    torch.manual_seed(0)
    logits = torch.randn(4, 72)
    targets = (torch.rand(4, 72) > 0.9).float()
    mask = torch.ones(4, 72)
    mask[:, 40:] = 0  # ArtDL 샘플이 62개 subject에 loss를 안 계산하는 예시
    loss_fn = AsymmetricLoss()
    print("masked ASL:", loss_fn(logits, targets, mask).item())
    print("unmasked ASL:", loss_fn(logits, targets).item())
