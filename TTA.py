import torch


class MONAITTAPredictor:
    """
    Stable 3D TTA predictor using invertible flip symmetry.
    Input : (B, C, H, W, D)
    Output: (N_TTA, B, C, H, W, D)
    """

    def __init__(self, model, device=None):
        self.model = model
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

        # -----------------------------
        # ONLY FORWARD TRANSFORMS
        # (NO inverse stored → avoids mismatch)
        # -----------------------------
        self.tta_transforms = [
            ("id", lambda x: x),

            ("flip_h", lambda x: torch.flip(x, dims=(2,))),
            ("flip_w", lambda x: torch.flip(x, dims=(3,))),
            ("flip_d", lambda x: torch.flip(x, dims=(4,))),

            ("flip_hw", lambda x: torch.flip(x, dims=(2, 3))),
            ("flip_hd", lambda x: torch.flip(x, dims=(2, 4))),
            ("flip_wd", lambda x: torch.flip(x, dims=(3, 4))),
            ("flip_hwd", lambda x: torch.flip(x, dims=(2, 3, 4))),
        ]

    def _check_input(self, x):
        assert isinstance(x, torch.Tensor)
        assert x.ndim == 5, f"Expected (B,C,H,W,D), got {x.shape}"

    def _inverse_flip(self, x, name):
        """
        Flip inversion MUST match transform name explicitly.
        This avoids ambiguity in multi-axis flips.
        """
        if name == "id":
            return x
        if name == "flip_h":
            return torch.flip(x, dims=(2,))
        if name == "flip_w":
            return torch.flip(x, dims=(3,))
        if name == "flip_d":
            return torch.flip(x, dims=(4,))
        if name == "flip_hw":
            return torch.flip(x, dims=(2, 3))
        if name == "flip_hd":
            return torch.flip(x, dims=(2, 4))
        if name == "flip_wd":
            return torch.flip(x, dims=(3, 4))
        if name == "flip_hwd":
            return torch.flip(x, dims=(2, 3, 4))

        raise ValueError(f"Unknown transform: {name}")

    @torch.no_grad()
    def predict(self, x):

        self._check_input(x)
        x = x.to(self.device)

        preds = []

        for name, transform in self.tta_transforms:

            # -------------------------
            # forward transform
            # -------------------------
            aug_x = transform(x)

            logits = self.model(aug_x)

            # IMPORTANT: inverse BEFORE softmax
            logits = self._inverse_flip(logits, name)

            probs = torch.softmax(logits, dim=1)

            preds.append(probs.cpu())

        return torch.stack(preds, dim=0)