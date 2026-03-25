import torch
import torch.nn as nn
import torch.fft as fft
import torch.nn.functional as F


class SpectralLayer(nn.Module):
    def __init__(self, in_size, out_size):
        super().__init__()
        self.in_h, self.in_w = in_size
        self.out_h, self.out_w = out_size
        self.w = nn.Parameter(
            torch.randn(self.in_h, self.in_w, dtype=torch.complex64) * 0.05
        )
        self.b = nn.Parameter(torch.zeros(1, 1, self.in_h, self.in_w))

    def _resize_spectrum(self, x_shifted):
        if self.out_h < self.in_h:
            start = (self.in_h - self.out_h) // 2
            x_resized = x_shifted[:, :, start : start + self.out_h, :]
        else:
            pad = (self.out_h - self.in_h) // 2
            x_resized = F.pad(x_shifted, (0, 0, pad, pad))  # pad top/bottom
        if self.out_w < self.in_w:
            start = (self.in_w - self.out_w) // 2
            x_resized = x_resized[:, :, :, start : start + self.out_w]
        else:
            pad = (self.out_w - self.in_w) // 2
            x_resized = F.pad(x_resized, (pad, pad, 0, 0))  # pad left/right

        return x_resized

    def forward(self, x):
        x_freq = fft.fft2(x)
        x_freq_transform = x_freq * self.w + self.b
        x_shifted = fft.fftshift(x_freq_transform, dim=(-2, -1))
        x_resized_shifted = self._resize_spectrum(x_shifted)
        x_final_freq = fft.ifftshift(x_resized_shifted, dim=(-2, -1))
        x_spatial = fft.ifft2(x_final_freq).real
        return F.leaky_relu(x_spatial)


class ModReLU(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.b = nn.Parameter(torch.full((num_features,), -0.01))

    def forward(self, x):
        """
        Args:
            z: Complex tensor (e.g., from torch.fft.rfft)
               Shape can be (batch, bins, channels)
        """
        # 1. Calculate the magnitude (amplitude) of the complex number
        mag = torch.abs(x)

        # 2. Apply the ReLU-like thresholding: relu(|z| + b)
        # We add a small epsilon to avoid division by zero when calculating the phase
        norm = torch.clamp(mag + self.b, min=0.0)

        # 3. Re-scale the original signal by the ratio of (new_mag / old_mag)
        # This preserves the phase (z / |z|) while updating the magnitude
        # Use a safe division to handle zero magnitude cases
        scale = norm / (mag + 1e-9)

        return x * scale
