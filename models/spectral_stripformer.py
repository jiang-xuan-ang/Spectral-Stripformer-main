from contextlib import nullcontext

import torch
import torch.fft as fft
import torch.nn as nn


def _disable_amp_context(x: torch.Tensor):
    if x.is_cuda and hasattr(torch, "amp"):
        return torch.amp.autocast("cuda", enabled=False)
    if x.is_cuda and hasattr(torch, "cuda") and hasattr(torch.cuda, "amp"):
        return torch.cuda.amp.autocast(enabled=False)
    return nullcontext()


class Embeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.activation = nn.LeakyReLU(0.2, True)
        self.en_layer1_1 = nn.Sequential(nn.Conv2d(3, 64, kernel_size=3, padding=1), self.activation)
        self.en_layer1_2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            self.activation,
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
        )
        self.en_layer1_3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            self.activation,
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
        )
        self.en_layer1_4 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            self.activation,
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
        )
        self.en_layer2_1 = nn.Sequential(nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), self.activation)
        self.en_layer2_2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            self.activation,
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
        )
        self.en_layer2_3 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            self.activation,
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
        )
        self.en_layer2_4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            self.activation,
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
        )
        self.en_layer3_1 = nn.Sequential(nn.Conv2d(128, 320, kernel_size=3, stride=2, padding=1), self.activation)

    def forward(self, x):
        hx = self.en_layer1_1(x)
        hx = self.activation(self.en_layer1_2(hx) + hx)
        hx = self.activation(self.en_layer1_3(hx) + hx)
        hx = self.activation(self.en_layer1_4(hx) + hx)
        residual_1 = hx

        hx = self.en_layer2_1(hx)
        hx = self.activation(self.en_layer2_2(hx) + hx)
        hx = self.activation(self.en_layer2_3(hx) + hx)
        hx = self.activation(self.en_layer2_4(hx) + hx)
        residual_2 = hx

        hx = self.en_layer3_1(hx)
        return hx, residual_1, residual_2


class Mlp(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, 4 * hidden_size)
        self.fc2 = nn.Linear(4 * hidden_size, hidden_size)
        self.act_fn = torch.nn.functional.gelu
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        return self.fc2(self.act_fn(self.fc1(x)))


class PEG(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.PEG = nn.Conv2d(hidden_size, hidden_size, kernel_size=3, padding=1, groups=hidden_size)

    def forward(self, x):
        return self.PEG(x) + x


class StripFrequencyAttention(nn.Module):
    """Amplitude-guided 1-D rFFT/irFFT modulation along a strip length."""

    def __init__(self, dim, enable_fft: bool = True, proj_ks: int = 1):
        super().__init__()
        self.enable_fft = enable_fft
        self.proj_ks = proj_ks
        self.proj = nn.Conv1d(dim, dim, proj_ks, padding=proj_ks // 2)

    def forward(self, x):
        if not self.enable_fft:
            return x

        in_dtype = x.dtype
        with _disable_amp_context(x):
            x_f = x.float()
            freq = fft.rfft(x_f, dim=-1)
            mag = torch.abs(freq)
            mag = self.proj(mag)
            freq = freq * torch.sigmoid(mag)
            out = fft.irfft(freq, n=x_f.size(-1), dim=-1)
        return out.to(in_dtype)


class FrequencyGating(nn.Module):
    """Strip response recalibration gate after inverse FFT reconstruction."""

    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(dim, dim, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.gate(x)


class SpectralStripInteraction(nn.Module):
    def __init__(
        self,
        dim,
        enable_fft: bool = True,
        use_gate: bool = True,
        stripe_mode: str = "both",
        proj_ks: int = 1,
    ):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("dim must be even to split horizontal and vertical strip channels.")
        if stripe_mode not in {"both", "h", "v"}:
            raise ValueError("stripe_mode must be one of: both, h, v.")

        self.dim = dim
        self.use_gate = use_gate
        self.stripe_mode = stripe_mode
        half = dim // 2

        self.conv_input = nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        self.fuse_out = nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        self.h_attn = StripFrequencyAttention(half, enable_fft=enable_fft, proj_ks=proj_ks)
        self.v_attn = StripFrequencyAttention(half, enable_fft=enable_fft, proj_ks=proj_ks)
        self.h_gate = FrequencyGating(half)
        self.v_gate = FrequencyGating(half)

    def forward(self, x):
        b, c, h, w = x.shape
        x1, x2 = torch.chunk(self.conv_input(x), 2, dim=1)

        horizontal = x1.permute(0, 2, 1, 3).reshape(b * h, c // 2, w)
        horizontal = self.h_attn(horizontal)
        if self.use_gate:
            horizontal = self.h_gate(horizontal)
        horizontal = horizontal.view(b, h, c // 2, w).permute(0, 2, 1, 3).contiguous()

        vertical = x2.permute(0, 3, 1, 2).reshape(b * w, c // 2, h)
        vertical = self.v_attn(vertical)
        if self.use_gate:
            vertical = self.v_gate(vertical)
        vertical = vertical.view(b, w, c // 2, h).permute(0, 2, 3, 1).contiguous()

        if self.stripe_mode == "h":
            vertical = torch.zeros_like(vertical)
        elif self.stripe_mode == "v":
            horizontal = torch.zeros_like(horizontal)

        return self.fuse_out(torch.cat([horizontal, vertical], dim=1))


class SFAB(nn.Module):
    def __init__(
        self,
        dim,
        head_num=None,
        enable_fft: bool = True,
        use_gate: bool = True,
        stripe_mode: str = "both",
        proj_ks: int = 1,
    ):
        super().__init__()
        self.hidden_size = dim
        self.attention_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = Mlp(dim)
        self.PEG = PEG(dim)
        self.attn2d = SpectralStripInteraction(
            dim,
            enable_fft=enable_fft,
            use_gate=use_gate,
            stripe_mode=stripe_mode,
            proj_ks=proj_ks,
        )

    def forward(self, x):
        residual = x
        b, c, h, w = x.size()

        x_tok = x.view(b, c, h * w).permute(0, 2, 1).contiguous()
        x_tok = self.attention_norm(x_tok)
        x = x_tok.permute(0, 2, 1).contiguous().view(b, c, h, w)
        x = self.attn2d(x) + residual

        x_tok = x.view(b, c, h * w).permute(0, 2, 1).contiguous()
        residual_tok = x_tok
        x_tok = self.ffn_norm(x_tok)
        x_tok = self.ffn(x_tok) + residual_tok
        x = x_tok.permute(0, 2, 1).contiguous().view(b, c, h, w)
        return self.PEG(x)


class EmbeddingsOutput(nn.Module):
    def __init__(self):
        super().__init__()
        self.activation = nn.LeakyReLU(0.2, True)
        self.de_layer3_1 = nn.Sequential(nn.ConvTranspose2d(320, 192, kernel_size=4, stride=2, padding=1), self.activation)
        dim = 192
        head_num = 3
        self.de_layer2_2 = nn.Sequential(nn.Conv2d(192 + 128, 192, kernel_size=1, padding=0), self.activation)
        self.de_block_1 = SFAB(dim, head_num)
        self.de_block_2 = SFAB(dim, head_num)
        self.de_block_3 = SFAB(dim, head_num)
        self.de_block_4 = SFAB(dim, head_num)
        self.de_block_5 = SFAB(dim, head_num)
        self.de_block_6 = SFAB(dim, head_num)
        self.de_layer2_1 = nn.Sequential(nn.ConvTranspose2d(192, 64, kernel_size=4, stride=2, padding=1), self.activation)
        self.de_layer1_3 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, padding=0),
            self.activation,
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
        )
        self.de_layer1_2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            self.activation,
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
        )
        self.de_layer1_1 = nn.Sequential(nn.Conv2d(64, 3, kernel_size=3, padding=1), self.activation)

    def forward(self, x, residual_1, residual_2):
        hx = self.de_layer3_1(x)
        hx = self.de_layer2_2(torch.cat((hx, residual_2), dim=1))
        hx = self.de_block_1(hx)
        hx = self.de_block_2(hx)
        hx = self.de_block_3(hx)
        hx = self.de_block_4(hx)
        hx = self.de_block_5(hx)
        hx = self.de_block_6(hx)
        hx = self.de_layer2_1(hx)
        hx = self.activation(self.de_layer1_3(torch.cat((hx, residual_1), dim=1)) + hx)
        hx = self.activation(self.de_layer1_2(hx) + hx)
        return self.de_layer1_1(hx)


class SpectralStripformer(nn.Module):
    def __init__(
        self,
        enable_fft: bool = True,
        use_gate: bool = True,
        stripe_mode: str = "both",
        proj_ks: int = 1,
    ):
        super().__init__()
        self.encoder = Embeddings()
        dim = 320
        head_num = 5
        self.Trans_block_1 = SFAB(dim, head_num, enable_fft, use_gate, stripe_mode, proj_ks)
        self.Trans_block_2 = SFAB(dim, head_num, enable_fft, use_gate, stripe_mode, proj_ks)
        self.Trans_block_3 = SFAB(dim, head_num, enable_fft, use_gate, stripe_mode, proj_ks)
        self.Trans_block_4 = SFAB(dim, head_num, enable_fft, use_gate, stripe_mode, proj_ks)
        self.Trans_block_5 = SFAB(dim, head_num, enable_fft, use_gate, stripe_mode, proj_ks)
        self.Trans_block_6 = SFAB(dim, head_num, enable_fft, use_gate, stripe_mode, proj_ks)
        self.Trans_block_7 = SFAB(dim, head_num, enable_fft, use_gate, stripe_mode, proj_ks)
        self.Trans_block_8 = SFAB(dim, head_num, enable_fft, use_gate, stripe_mode, proj_ks)
        self.Trans_block_9 = SFAB(dim, head_num, enable_fft, use_gate, stripe_mode, proj_ks)
        self.Trans_block_10 = SFAB(dim, head_num, enable_fft, use_gate, stripe_mode, proj_ks)
        self.Trans_block_11 = SFAB(dim, head_num, enable_fft, use_gate, stripe_mode, proj_ks)
        self.Trans_block_12 = SFAB(dim, head_num, enable_fft, use_gate, stripe_mode, proj_ks)
        self.decoder = EmbeddingsOutput()

    def forward(self, x):
        hx, residual_1, residual_2 = self.encoder(x)
        hx = self.Trans_block_1(hx)
        hx = self.Trans_block_2(hx)
        hx = self.Trans_block_3(hx)
        hx = self.Trans_block_4(hx)
        hx = self.Trans_block_5(hx)
        hx = self.Trans_block_6(hx)
        hx = self.Trans_block_7(hx)
        hx = self.Trans_block_8(hx)
        hx = self.Trans_block_9(hx)
        hx = self.Trans_block_10(hx)
        hx = self.Trans_block_11(hx)
        hx = self.Trans_block_12(hx)
        return self.decoder(hx, residual_1, residual_2) + x


Stripformer2 = SpectralStripformer
SFAB_Block = SFAB
SFI = SpectralStripInteraction

