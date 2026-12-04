import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # GPU 3번으로 고정함

import torch
import torch.nn as nn


class SubjectClassifierMLP(nn.Module):
    """image embedding(768) + style one-hot*prob(20) + uncertain flag(1) + 객체 max score(70)
    -> 72개 subject logits. 2-layer MLP(hidden 512, dropout 0.3). sigmoid는 loss/inference에서 적용함."""

    def __init__(self, image_embed_dim=768, num_style_classes=20, num_object_classes=70,
                 num_subjects=72, hidden_dim=512, dropout=0.3):
        super().__init__()
        self.image_embed_dim = image_embed_dim
        self.num_style_classes = num_style_classes
        self.num_object_classes = num_object_classes
        self.num_subjects = num_subjects

        input_dim = image_embed_dim + num_style_classes + 1 + num_object_classes
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_subjects),
        )

    def forward(self, x):
        return self.net(x)

    @staticmethod
    def build_input(image_embedding, style_onehot_prob, uncertain_flag, object_scores):
        """[image; style; uncertain; object] 순서로 이어붙임. 모두 1-D 텐서."""
        return torch.cat([image_embedding, style_onehot_prob, uncertain_flag, object_scores], dim=-1)


if __name__ == "__main__":
    model = SubjectClassifierMLP()
    dummy = torch.randn(2, model.image_embed_dim + model.num_style_classes + 1 + model.num_object_classes)
    out = model(dummy)
    print("output shape:", out.shape)  # (2, 72)
