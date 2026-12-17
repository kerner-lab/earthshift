"""
Wrapper for galileo encoder finetuning

The full pretrained Galileo encoder is run (patch embedding -> 12 transformer blocks -> layer norm),
following galileo/src/galileo.py GalileoWrapper:
  - dataset channels are written into their Galileo band slots (S2 B2..B12, S1 VV/VH) by wavelength
  - every channel group without input is masked, so the encoder only attends to the groups it was given
  - a single timestep with a fixed month is used, patch size 8 (the largest size Galileo was pretrained with)
"""

from utils import *
import torch.nn.functional as F
from galileo.single_file_galileo import (
    SPACE_TIME_BANDS, SPACE_TIME_BANDS_GROUPS_IDX,
    SPACE_BANDS, SPACE_BAND_GROUPS_IDX,
    TIME_BANDS, TIME_BAND_GROUPS_IDX,
    STATIC_BANDS, STATIC_BAND_GROUPS_IDX,
)

# Dataset channel order (same order as ModelManager.get_bands / get_waves) -> Galileo band name.
# None = band with no Galileo equivalent, dropped (Galileo has no B1, B9 or B10).
GALILEO_BANDS = {
    'rgb': ['B4', 'B3', 'B2'],
    'rgbn': ['B4', 'B3', 'B2', 'B8'],
    # Landsat 8 B5 NIR (0.85-0.88um) is closest to S2 B8A (0.865um)
    'rgbn_landsat': ['B4', 'B3', 'B2', 'B8A'],
    'ns1s2': ['B8A', 'B11', 'B12'],
    'rge1': ['B4', 'B3', 'B5'],
    're1e2': ['B5', 'B6', 'B7'],
    's2': ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'],
    's2_13': [None, 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', None, None, 'B11', 'B12'],
    's2_12': [None, 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', None, 'B11', 'B12'],
    's1': ['VV', 'VH'],
    'sar': ['VV'],
}

GALILEO_PATCH_SIZE = 8
GALILEO_MONTH = 6  # month index used when the data has no date, same default as GalileoWrapper


class GalileoEncoder(nn.Module):
    """
    Maps [B, C, H, W] dataset images onto the Galileo encoder inputs and runs the full encoder.
    Returns the space-time tokens [B, H/p, W/p, G, D] of the unmasked channel groups (G of them).
    """

    def __init__(self, backbone: nn.Module, img_channels: int, wavelength: str = None,
                 patch_size: int = GALILEO_PATCH_SIZE, month: int = GALILEO_MONTH):
        super().__init__()
        self.backbone = backbone
        # Recompute encoder block activations in backward (memory only, results unchanged)
        self.backbone.grad_checkpointing = True
        self.embed_dim = backbone.embedding_size
        self.patch_size = patch_size
        self.month = month

        bands = GALILEO_BANDS.get(wavelength)
        if bands is not None and len(bands) == img_channels:
            # Known band layout: no adapter, each band goes to its own Galileo slot
            self.input_adapter = nn.Identity()
        else:
            # Unknown layout: learn a 1x1 conv into the S2 RGB slots (B2, B3, B4)
            print(f'Galileo: no band mapping for wavelength {wavelength!r} with {img_channels} channels, '
                  f'using a channel adapter into S2 RGB')
            self.input_adapter = channel_adapter(3, img_channels)
            bands = ['B2', 'B3', 'B4']

        # Keep only bands Galileo has; src = input channel index, dst = Galileo SPACE_TIME_BANDS index
        keep = [(i, SPACE_TIME_BANDS.index(b)) for i, b in enumerate(bands) if b is not None]
        self.register_buffer('src_idx', torch.tensor([s for s, _ in keep]), persistent=False)
        self.register_buffer('dst_idx', torch.tensor([d for _, d in keep]), persistent=False)

        # A channel group is used if any of its bands is given; bands missing from a used group stay 0
        given = {d for _, d in keep}
        self.groups = [g for g, (_, idxs) in enumerate(SPACE_TIME_BANDS_GROUPS_IDX.items())
                       if given & set(idxs)]
        self.group_names = [list(SPACE_TIME_BANDS_GROUPS_IDX)[g] for g in self.groups]

    def forward(self, x):
        x = self.input_adapter(x)
        b, _, h, w = x.shape
        if h % self.patch_size or w % self.patch_size:
            raise ValueError(f'Galileo input {h}x{w} is not divisible by patch size {self.patch_size}')
        kw = dict(dtype=x.dtype, device=x.device)

        # Space-time input [B, H, W, T=1, C_all], with the dataset bands written into their slots
        s_t_x = torch.zeros(b, h, w, 1, len(SPACE_TIME_BANDS), **kw)
        s_t_x[..., 0, self.dst_idx] = x[:, self.src_idx].permute(0, 2, 3, 1)
        # Masks: 1 = masked. Only the groups with input are unmasked
        s_t_m = torch.ones(b, h, w, 1, len(SPACE_TIME_BANDS_GROUPS_IDX), **kw)
        s_t_m[..., self.groups] = 0

        # No space-only, time-only or static inputs: zeros, fully masked
        sp_x = torch.zeros(b, h, w, len(SPACE_BANDS), **kw)
        t_x = torch.zeros(b, 1, len(TIME_BANDS), **kw)
        st_x = torch.zeros(b, len(STATIC_BANDS), **kw)
        sp_m = torch.ones(b, h, w, len(SPACE_BAND_GROUPS_IDX), **kw)
        t_m = torch.ones(b, 1, len(TIME_BAND_GROUPS_IDX), **kw)
        st_m = torch.ones(b, len(STATIC_BAND_GROUPS_IDX), **kw)
        months = torch.full((b, 1), self.month, dtype=torch.long, device=x.device)

        s_t_x, *_ = self.backbone(s_t_x, sp_x, t_x, st_x, s_t_m, sp_m, t_m, st_m, months,
                                  patch_size=self.patch_size, add_layernorm_on_exit=True)
        # [B, H/p, W/p, T, C_G, D] -> unmasked groups, single timestep: [B, H/p, W/p, G, D]
        return s_t_x[:, :, :, 0][:, :, :, self.groups]


class GalileoClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, img_channels: int, num_classes: int, wavelength: str = None):
        super().__init__()
        self.img_channels = img_channels
        self.num_classes = num_classes
        # Head-only training in training.py freezes everything except the head and encoder.input_adapter
        self.encoder = GalileoEncoder(backbone, img_channels, wavelength)
        self.embed_dim = self.encoder.embed_dim

        # Classification head
        self.classifier = nn.Linear(self.embed_dim, num_classes)

    def forward(self, x):
        """
        Forward pass
        Args:
            x: Input tensor [B, C, H, W]
        Returns:
            Class logits [B, num_classes]
        """
        tokens = self.encoder(x)  # [B, h, w, G, D]
        # Mean over all patch and channel-group tokens, as Galileo's average_tokens pooling
        embeddings = tokens.mean(dim=(1, 2, 3))  # [B, D]
        return self.classifier(embeddings)


class GalileoSegmentation(nn.Module):
    def __init__(self, backbone: nn.Module, img_channels: int, num_classes: int, wavelength: str = None):
        super().__init__()
        self.img_channels = img_channels
        self.num_classes = num_classes
        # Head-only training in training.py freezes everything except the head and encoder.input_adapter
        self.encoder = GalileoEncoder(backbone, img_channels, wavelength)
        self.embed_dim = self.encoder.embed_dim

        # Segmentation head
        self.decoder = SimpleDecoder(self.embed_dim, nc=num_classes)

    def forward(self, x):
        """
        Forward pass
        :param x: Input tensor [B, C, H, W]
        :return: logits [B, num_classes, H, W]
        """
        H, W = x.shape[-2:]

        # Average the channel-group tokens of each patch, as GalileoWrapper does for dense tasks
        tokens = self.encoder(x).mean(dim=3)  # [B, h, w, D]
        features = tokens.permute(0, 3, 1, 2)  # [B, D, h, w]

        logits = self.decoder(features)

        # Upsample to original resolution
        return F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)
