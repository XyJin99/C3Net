import torch
import torch.nn as nn
from model.modules.transformer_blocks import SoftSplit, ReliabilityAwareSpatiotemporalLayer, SoftComp
from model.modules.BLEB import BidirectionalPropagation
from torch.nn import functional as F

class STMambaBlock(nn.Module):
    """ CR branch: Availability-Guided Restoration + BLEB
            CD branch: Feedback Residual Detection Block """
    def __init__(self, dim,  depths=8):
        super().__init__()
        self.dim = dim
        self.hidden_dim = dim * 2
        kernel_size = (7, 7)
        padding = (3, 3)
        stride = (3, 3)
        t2t_params = {
            'kernel_size': kernel_size,
            'stride': stride,
            'padding': padding
        }
        self.ss = SoftSplit(dim, self.hidden_dim, kernel_size, stride, padding, t2t_param=t2t_params)
        self.sc = SoftComp(dim, self.hidden_dim, kernel_size, stride, padding)

        self.depths = depths
        self.blocks = nn.ModuleList([
            ReliabilityAwareSpatiotemporalLayer(dim=self.hidden_dim, num_heads=4, mlp_ratio=4., qkv_bias=True, norm_layer=nn.LayerNorm) for _
            in range(depths)
        ])
        self.feat_prop_module = BidirectionalPropagation(dim)
        self.cd_add = FeedbackResidualDetection(dim, scales=(3, 5))

    def prototype_driven_visibility_stratification(
            self,
            cr_feats,
            cd_masks,
            local_t=3,
            proto_mode="global",
            dilation_kernel=7,
            bins=64,
            eps=1e-6):

        B, T, C, H, W = cr_feats.shape
        device = cr_feats.device

        feats = cr_feats.view(B, T, C, H * W)
        masks = cd_masks.view(B, T, H * W).float()

        # ---------------------build background mask---------------------
        if proto_mode == "global":
            bg_mask = 1 - masks
        elif proto_mode == "ring":
            masks_bt = cd_masks.view(B * T, 1, H, W)
            dilated = F.max_pool2d(
                masks_bt,
                kernel_size=dilation_kernel,
                stride=1,
                padding=dilation_kernel // 2)
            ring = (dilated - masks_bt).clamp_min(0)
            ring = ring.view(B, T, H * W)
            ring_count = ring.sum(dim=2, keepdim=True)
            global_bg = 1 - masks
            use_global = (ring_count == 0).float()
            bg_mask = ring * (1 - use_global) + global_bg * use_global
        else:
            raise ValueError("proto_mode must be global or ring")

        # ---------------------LOCAL shared background prototype---------------------
        local_feats = feats[:, :local_t]

        local_bg_mask = bg_mask[:, :local_t]
        bg_sum_local = (local_feats * local_bg_mask.unsqueeze(2)).sum(dim=(1, 3))
        bg_count_local = local_bg_mask.sum(dim=(1, 2))
        mu_bg_local = bg_sum_local / (bg_count_local[:, None] + eps)
        mu_bg_local = mu_bg_local.unsqueeze(1).repeat(1, local_t, 1)

        # ---------------------REF independent background/cloud prototype---------------------
        ref_feats = feats[:, local_t:]
        ref_bg_mask = bg_mask[:, local_t:]

        bg_sum_ref = (ref_feats * ref_bg_mask.unsqueeze(2)).sum(dim=3)
        bg_count_ref = ref_bg_mask.sum(dim=2)
        mu_bg_ref = bg_sum_ref / (bg_count_ref.unsqueeze(2) + eps)

        # ---------------------merge proto---------------------
        mu_bg = torch.cat([mu_bg_local, mu_bg_ref], dim=1)
        mu_bg = mu_bg.view(B * T, C, 1)

        feats_flat = feats.view(B * T, C, H * W)
        feats_norm = F.normalize(feats_flat, dim=1)
        proto_bg_norm = F.normalize(mu_bg, dim=1)
        sim_bg = (feats_norm * proto_bg_norm).sum(dim=1)
        sim_bg_bt = sim_bg.view(B, T, H * W)

        # ---------------------LOCAL weighted cloud prototype---------------------
        local_cloud_mask = masks[:, :local_t]
        sim_bg_local = sim_bg_bt[:, :local_t]
        weight_local = (1 - sim_bg_local) * local_cloud_mask

        cloud_sum_local = (local_feats * weight_local.unsqueeze(2)).sum(dim=(1, 3))
        cloud_weight_local = weight_local.sum(dim=(1, 2))
        mu_cloud_local = cloud_sum_local / (cloud_weight_local[:, None] + eps)
        mu_cloud_local = mu_cloud_local.unsqueeze(1).repeat(1, local_t, 1)

        # ---------------------REF weighted cloud prototype---------------------
        ref_cloud_mask = masks[:, local_t:]
        sim_bg_ref = sim_bg_bt[:, local_t:]
        weight_ref = (1 - sim_bg_ref) * ref_cloud_mask
        cloud_sum_ref = (ref_feats * weight_ref.unsqueeze(2)).sum(dim=(3))
        cloud_weight_ref = weight_ref.sum(dim=2)
        mu_cloud_ref = cloud_sum_ref / (cloud_weight_ref.unsqueeze(2) + eps)
        mu_cloud = torch.cat([mu_cloud_local, mu_cloud_ref], dim=1)
        mu_cloud = mu_cloud.view(B * T, C, 1)

        # ---------------------similarity---------------------
        proto_cloud_norm = F.normalize(mu_cloud, dim=1)
        sim_cloud = (feats_norm * proto_cloud_norm).sum(dim=1)
        sim = (sim_bg - sim_cloud + 2) / 4
        masks_flat = masks.view(B * T, H * W)

        # ---------------------histogram---------------------
        bin_idx = torch.clamp((sim * (bins - 1)).long(), 0, bins - 1)

        hist = torch.zeros(B * T, bins, device=device)
        hist.scatter_add_(1, bin_idx, masks_flat)
        hist = hist.view(B, T, bins)

        # ---------------------LOCAL joint histogram---------------------
        hist_local = hist[:, :local_t]
        hist_local = hist_local.sum(dim=1, keepdim=True)
        hist_local = hist_local.expand(-1, local_t, -1)

        # ---------------------REF independent histogram---------------------
        hist_ref = hist[:, local_t:]
        hist_all = torch.cat([hist_local, hist_ref], dim=1)
        hist_all = hist_all.view(B * T, bins)

        # ---------------------Otsu threshold---------------------
        hist_sum = hist_all.sum(dim=1, keepdim=True)
        prob = hist_all / (hist_sum + eps)
        empty = hist_sum <= eps
        if empty.any():
            prob[empty.squeeze()] = 1.0 / bins

        omega = torch.cumsum(prob, dim=1)
        bins_center = torch.linspace(0, 1, bins, device=device).unsqueeze(0)

        mu = torch.cumsum(prob * bins_center, dim=1)
        mu_t = mu[:, -1:].clone()

        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega) + eps)
        idx = torch.argmax(sigma_b, dim=1)
        tau = bins_center[0, idx].unsqueeze(1)

        # ---------------------split mask---------------------
        thin = ((sim > tau) & (masks_flat == 1)).float()
        thick = masks_flat - thin
        thick = torch.clamp(thick, 0, 1)
        thin = thin.view(B, T, 1, H, W)
        thick = thick.view(B, T, 1, H, W)

        return thick, thin

    def temporal_availability(self, cd_masks, kernel_size=(7, 7), stride=(3, 3)):
        device = cd_masks.device
        B, T, _, H, W = cd_masks.shape
        ks_area = kernel_size[0] * kernel_size[1]

        pad_h = (kernel_size[0] - 1) // 2
        pad_w = (kernel_size[1] - 1) // 2
        cd_masks_padded = F.pad(cd_masks, pad=(pad_w, pad_w, pad_h, pad_h), value=1)

        unfold = nn.Unfold(kernel_size=kernel_size, stride=stride, padding=0)

        unfold_mask = unfold(cd_masks_padded.view(B * T, 1, H + 2 * pad_h, W + 2 * pad_w).float())
        K, C = unfold_mask.shape[1], unfold_mask.shape[2]
        unfold_mask = unfold_mask.view(B, T, K, C)
        temporal_filtered = unfold_mask.min(dim=1).values

        clear_ratio = (temporal_filtered == 0).sum(dim=1) / ks_area
        token_class = torch.full((B, C), -1, dtype=torch.long, device=device)
        token_class[clear_ratio == 1.0] = 0
        token_class[(clear_ratio > 0) & (clear_ratio < 1.0)] = 1
        token_class[clear_ratio == 0] = 2

        token_class = token_class.unsqueeze(1).expand(-1, T, -1).reshape(B * T, C)
        return token_class

    def spatial_recoverability(self, cd_masks, kernel_size=(7, 7), stride=(3, 3)):
        B, T, _, H, W = cd_masks.shape
        ks_area = kernel_size[0] * kernel_size[1]

        pad_h = (kernel_size[0] - 1) // 2
        pad_w = (kernel_size[1] - 1) // 2
        cd_masks_padded = F.pad(cd_masks, pad=(pad_w, pad_w, pad_h, pad_h), value=1)

        unfold = nn.Unfold(kernel_size=kernel_size, stride=stride, padding=0)
        unfold_mask = unfold(cd_masks_padded.view(B * T, 1, H + 2 * pad_h, W + 2 * pad_w).float()).permute(0, 2, 1)
        kernel_sumed = (unfold_mask == 0).sum(dim=2, keepdim=True)
        clear_ratio = kernel_sumed / ks_area
        return clear_ratio

    def forward(self, cr_feats, cd_masks=None, p_cloud=None):
        b, t, c, h, w = cr_feats.shape
        fold_output_size = (h, w)
        thick_mask, thin_mask = self.prototype_driven_visibility_stratification(cr_feats.detach(), cd_masks.detach(), proto_mode='global')
        gate_feat = cr_feats * (1 - thick_mask)

        trans_feat = self.ss(gate_feat.view(b * t, -1, h, w), b, fold_output_size)
        _, _, ph, pw, pc = trans_feat.shape

        certainty = torch.abs(p_cloud - 0.5) * 2
        unfold = nn.Unfold(kernel_size=7, padding=3, stride=3).to(p_cloud.device)
        utoken = unfold(certainty.view(b * t, -1, h, w)).mean(dim=1).view(b * t, ph * pw, -1)
        token_classes = self.temporal_availability(thick_mask)
        cr_utoken = self.spatial_recoverability(thick_mask)

        for i in range(self.depths):
            trans_feat = self.blocks[i](trans_feat, utoken, token_classes, cr_utoken)
        trans_feat = self.sc(trans_feat, t, fold_output_size)
        trans_feat = trans_feat.view(b, t, -1, h, w)
        out_feats = trans_feat + gate_feat

        l_t = 3
        local_feat = out_feats[:, :l_t, ...]
        ref_feat = out_feats[:, l_t:, ...]
        local_feat = self.feat_prop_module(local_feat)
        out_feats = torch.cat((local_feat, ref_feat), dim=1)

        cd_out = self.cd_add(cr_feats.view(-1, c, h, w), out_feats.view(-1, c, h, w))

        return out_feats, cd_out, thick_mask.view(b * t, -1, h, w)



class FeedbackResidualDetection(nn.Module):
    """ Feedback Residual Detection Block in CloudHandler """
    def __init__(self, channels, scales=(3, 5)):
        super(FeedbackResidualDetection, self).__init__()
        self.scales = scales
        self.branchs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=ks, padding=ks//2, groups=channels),
                nn.LeakyReLU(0.2),
            ) for ks in scales
        ])
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels//8, kernel_size=1, bias=False),
            nn.LeakyReLU(0.2),
            nn.Conv2d(channels//8, len(scales), kernel_size=1, bias=False),
        )
        self.softmax = nn.Softmax(dim=1)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)

    def forward(self, feat_in, feat_out):
        feat_in = self.norm1(feat_in.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        feat_out = self.norm2(feat_out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        diff_feats = feat_out - feat_in
        feats = [branch(diff_feats) for branch in self.branchs]
        fused_feats = sum(feats)
        weights = self.softmax(self.fc(self.global_pool(fused_feats))).view(-1, len(self.scales), 1, 1, 1)
        feats = torch.stack(feats, dim=1)
        fused_feats = (feats * weights).sum(dim=1)
        return fused_feats


