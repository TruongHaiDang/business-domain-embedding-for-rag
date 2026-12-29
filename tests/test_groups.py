import numpy as np
import torch

from train_groups import attribute, contrastive, metrics


def test_attribute():
    assert attribute("Luật — Điều 2. Khoản 1: xem điểm b", "tax") == "Khoản"
    assert attribute("Luật — Điều 3. Khoản 2, điểm đ: ...", "tax") == "Điểm"
    assert attribute("Villa Resort | Huế", "vihorec") is None
    assert attribute("Khách sạn A | Đà Lạt", "vihorec") == "Hotel"


def test_contrastive():
    z = torch.eye(2).repeat_interleave(3, 0).requires_grad_()
    y = torch.tensor([0, 0, 0, 1, 1, 1])
    loss = contrastive(z, y)
    assert loss < contrastive(z, y.roll(1))
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_gallery():
    v = np.eye(2).repeat(6, axis=0)
    y = np.arange(2).repeat(6)
    assert metrics(v, y, np.r_[0:5, 6:11], np.array([5, 11]))["macro_p5"] == 1
