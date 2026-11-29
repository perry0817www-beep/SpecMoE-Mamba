import torch
import torch.nn as nn
import torch.nn.functional as F

from .specmoe_mamba_layers import SpecMoEMambaBlock, validate_moe_topk




class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=2, stride=2, bias=bias)

    def forward(self, x):
        return self.proj(x)




class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelUnshuffle(2)
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2)
        )

    def forward(self, x):
        return self.body(x)




class SpecMoEMambaRestorationNet(nn.Module):
    def __init__(
        self,
        inp_channels=3,
        out_channels=3,
        dim=32,
        num_blocks=(1, 2, 4),
        num_refinement_blocks=4,
        use_multiscale_residual=True,

        use_mamba=True,
        use_moe=True,
        use_dffn_freq=True,
        spatial_mode=None,
        use_spectral_stream=None,
        moe_topk=2,
    ):
        super().__init__()
        self.use_multiscale_residual = use_multiscale_residual

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        if spatial_mode is not None:
            use_mamba = spatial_mode == "mamba"
        if use_spectral_stream is not None:
            use_dffn_freq = use_spectral_stream

        blk_args = dict(use_mamba=use_mamba, use_moe=use_moe, use_dffn_freq=use_dffn_freq,
                        moe_topk=validate_moe_topk(moe_topk))


        self.encoder_level1 = nn.Sequential(*[SpecMoEMambaBlock(hidden_dim=dim, **blk_args) for _ in range(num_blocks[0])])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = nn.Sequential(*[SpecMoEMambaBlock(hidden_dim=int(dim * 2), **blk_args) for _ in range(num_blocks[1])])
        self.down2_3 = Downsample(int(dim * 2))
        self.encoder_level3 = nn.Sequential(*[SpecMoEMambaBlock(hidden_dim=int(dim * 4), **blk_args) for _ in range(num_blocks[2])])


        self.up3_2 = Upsample(int(dim * 4))
        self.reduce_chan_level2 = nn.Conv2d(int(dim * 4), int(dim * 2), kernel_size=1, bias=False)
        self.decoder_level2 = nn.Sequential(
            *[SpecMoEMambaBlock(hidden_dim=int(dim * 2), decoder=True, **blk_args) for _ in range(num_blocks[1])]
        )

        self.up2_1 = Upsample(int(dim * 2))
        self.decoder_level1 = nn.Sequential(
            *[SpecMoEMambaBlock(hidden_dim=int(dim * 2), decoder=True, **blk_args) for _ in range(num_blocks[0])]
        )

        self.refinement = nn.Sequential(
            *[SpecMoEMambaBlock(hidden_dim=int(dim * 2), decoder=True, **blk_args) for _ in range(num_refinement_blocks)]
        )

        self.recover = nn.Sequential(
            nn.Conv2d(int(dim * 2), int(dim * 8), kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2)
        )


        self.head_out3 = nn.Conv2d(int(dim * 2), out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.head_out2 = nn.Conv2d(int(dim * 2), out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.head_out1 = nn.Conv2d(int(dim * 2), out_channels, kernel_size=3, stride=1, padding=1, bias=False)

    @staticmethod
    def _to_channel_last(x_bchw):
        return x_bchw.permute(0, 2, 3, 1).contiguous()

    @staticmethod
    def _to_channel_first(x_bhwc):
        return x_bhwc.permute(0, 3, 1, 2).contiguous()

    def forward(self, inp_img):
        B, C, H, W = inp_img.shape


        inp_enc_level1 = self._to_channel_last(self.patch_embed(inp_img))
        out_enc_level1 = self._to_channel_first(self.encoder_level1(inp_enc_level1))

        inp_enc_level2 = self._to_channel_last(self.down1_2(out_enc_level1))
        out_enc_level2 = self._to_channel_first(self.encoder_level2(inp_enc_level2))

        inp_enc_level3 = self._to_channel_last(self.down2_3(out_enc_level2))
        out_enc_level3 = self._to_channel_first(self.encoder_level3(inp_enc_level3))


        inp_dec_level2 = self.up3_2(out_enc_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], dim=1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self._to_channel_first(
            self.decoder_level2(self._to_channel_last(inp_dec_level2))
        )

        out3 = self.head_out3(out_dec_level2)
        if self.use_multiscale_residual:
            inp_q = F.interpolate(inp_img, scale_factor=0.25, mode="bilinear", align_corners=False)
            out3 = out3 + inp_q

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], dim=1)
        out_dec_level1 = self.decoder_level1(self._to_channel_last(inp_dec_level1))
        out_dec_level1 = self.refinement(out_dec_level1)
        feat_half = self._to_channel_first(out_dec_level1)

        out2 = self.head_out2(feat_half)
        if self.use_multiscale_residual:
            inp_h = F.interpolate(inp_img, scale_factor=0.5, mode="bilinear", align_corners=False)
            out2 = out2 + inp_h

        feat_full = self.recover(feat_half)
        out1 = self.head_out1(feat_full)
        out1 = out1 + inp_img

        return out1, out2, out3
