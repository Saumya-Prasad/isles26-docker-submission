import os
import sys
import glob
import json
import numpy as np
import scipy.ndimage as ndimage

import torch
import torch.nn as nn
import torch.nn.functional as F

import nibabel as nib
try:
    import SimpleITK as sitk
except ImportError:
    sitk = None

# ==============================================================================
# 1. LIGHTWEIGHT 3D PEFT ATTENTION U-NET ARCHITECTURE (ISLES 2026 SOTA)
# ==============================================================================

class AdapterBlock3D(nn.Module):
    def __init__(self, channels, ratio=4):
        super().__init__()
        red = max(4, channels // ratio)
        self.down = nn.Conv3d(channels, red, 1)
        self.act = nn.GELU()
        self.up = nn.Conv3d(red, channels, 1)
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + self.scale * self.up(self.act(self.down(x)))

class AttentionGate3D(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv3d(F_g, F_int, 1), nn.BatchNorm3d(F_int))
        self.W_l = nn.Sequential(nn.Conv3d(F_l, F_int, 1), nn.BatchNorm3d(F_int))
        self.psi = nn.Sequential(nn.Conv3d(F_int, 1, 1), nn.BatchNorm3d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_l(x)
        net = self.relu(g1 + x1)
        return x * self.psi(net)

class ASPP3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(in_channels, out_channels, 1), nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv3d(in_channels, out_channels, 3, padding=1, dilation=1), nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(nn.Conv3d(in_channels, out_channels, 3, padding=2, dilation=2), nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True))
        self.conv4 = nn.Sequential(nn.Conv3d(in_channels, out_channels, 3, padding=4, dilation=4), nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True))
        self.pool = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Conv3d(in_channels, out_channels, 1), nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True))
        self.out_conv = nn.Sequential(nn.Conv3d(out_channels * 5, out_channels, 1), nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x):
        d, h, w = x.shape[2:]
        feat1 = self.conv1(x)
        feat2 = self.conv2(x)
        feat3 = self.conv3(x)
        feat4 = self.conv4(x)
        feat5 = F.interpolate(self.pool(x), size=(d, h, w), mode='trilinear', align_corners=False)
        return self.out_conv(torch.cat([feat1, feat2, feat3, feat4, feat5], dim=1))

class ASPP3DPEFTAttentionUNet(nn.Module):
    """SOTA 3D PEFT Attention U-Net supporting 3 or 4 Input Channels."""
    def __init__(self, in_ch=4, out_ch=1, base=16):
        super().__init__()
        self.in_ch = in_ch
        self.enc1 = nn.Sequential(nn.Conv3d(in_ch, base, 3, padding=1), nn.BatchNorm3d(base), nn.ReLU(inplace=True))
        self.adapt1 = AdapterBlock3D(base)
        self.down1 = nn.Conv3d(base, base*2, 3, stride=2, padding=1)

        self.enc2 = nn.Sequential(nn.BatchNorm3d(base*2), nn.ReLU(inplace=True), nn.Conv3d(base*2, base*2, 3, padding=1))
        self.adapt2 = AdapterBlock3D(base*2)
        self.down2 = nn.Conv3d(base*2, base*4, 3, stride=2, padding=1)

        self.aspp = ASPP3D(base*4, base*4)
        self.bottleneck = nn.Sequential(nn.BatchNorm3d(base*4), nn.ReLU(inplace=True), nn.Conv3d(base*4, base*4, 3, padding=1))
        self.adapt_bn = AdapterBlock3D(base*4)

        self.up2 = nn.ConvTranspose3d(base*4, base*2, 2, stride=2)
        self.att2 = AttentionGate3D(F_g=base*2, F_l=base*2, F_int=base)
        self.dec2 = nn.Sequential(nn.Conv3d(base*4, base*2, 3, padding=1), nn.BatchNorm3d(base*2), nn.ReLU(inplace=True))

        self.up1 = nn.ConvTranspose3d(base*2, base, 2, stride=2)
        self.att1 = AttentionGate3D(F_g=base, F_l=base, F_int=base//2)
        self.dec1 = nn.Sequential(nn.Conv3d(base*2, base, 3, padding=1), nn.BatchNorm3d(base), nn.ReLU(inplace=True))

        self.head = nn.Conv3d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.adapt1(self.enc1(x))
        e2 = self.adapt2(self.enc2(self.down1(e1)))
        bn = self.adapt_bn(self.bottleneck(self.aspp(self.down2(e2))))

        up2 = self.up2(bn)
        att2 = self.att2(up2, e2)
        d2 = self.dec2(torch.cat([up2, att2], dim=1))

        up1 = self.up1(d2)
        att1 = self.att1(up1, e1)
        d1 = self.dec1(torch.cat([up1, att1], dim=1))

        return torch.sigmoid(self.head(d1))

# ==============================================================================
# 2. FEATURE EXTRACTION & CONFIDENCE-GUIDED POST-PROCESSING UTILITIES
# ==============================================================================

def normalize_intensity_zscore(img):
    brain_mask = img > 0
    if np.sum(brain_mask) > 0:
        mean_val = np.mean(img[brain_mask])
        std_val = np.std(img[brain_mask])
        norm = np.zeros_like(img)
        norm[brain_mask] = (img[brain_mask] - mean_val) / (std_val + 1e-8)
        return norm
    return img

def generate_spatial_prior_channel(target_shape=(96, 112, 96)):
    z, y, x = target_shape
    grid_z, grid_y, grid_x = np.meshgrid(
        np.linspace(-1, 1, z),
        np.linspace(-1, 1, y),
        np.linspace(-1, 1, x),
        indexing='ij'
    )
    dist_from_center = np.sqrt(grid_z**2 + grid_y**2 + grid_x**2)
    return np.exp(-2.0 * (dist_from_center**2)).astype(np.float32)

def generate_texture_variance_channel(img, kernel_size=3):
    mean_val = ndimage.uniform_filter(img, size=kernel_size)
    mean_sq = ndimage.uniform_filter(img**2, size=kernel_size)
    var = np.maximum(0.0, mean_sq - mean_val**2)
    return np.sqrt(var).astype(np.float32)

def postprocess_clean_mask(pred_mask, brain_mask, norm_img, thresh=0.42):
    """
    Confidence-Guided Connected Component Filtering Post-Processor:
    Evaluates peak probability (P_max) per connected component.
    Retains high-confidence micro-lesions (P_max >= 0.75) down to 5 voxels
    while purging background noise (P_max < 0.60 for volume < 500 voxels).
    """
    struct = ndimage.generate_binary_structure(3, 1)

    # 1. Central Ventricle Exclusion Corridor
    x_dim, y_dim, z_dim = norm_img.shape
    x_indices, y_indices, z_indices = np.ogrid[:x_dim, :y_dim, :z_dim]
    norm_x = x_indices / float(x_dim)
    norm_y = y_indices / float(y_dim)
    norm_z = z_indices / float(z_dim)

    ventricle_corridor = (0.28 <= norm_x) & (norm_x <= 0.58) & \
                         (0.35 <= norm_y) & (norm_y <= 0.65) & \
                         (0.25 <= norm_z) & (norm_z <= 0.72)
                         
    csf_ventricle_mask = ventricle_corridor & (norm_img < -0.40)
    dilated_ventricle = ndimage.binary_dilation(csf_ventricle_mask, structure=struct, iterations=2)

    # 2. Base candidate mask at threshold
    cand_bin = (pred_mask > thresh).astype(np.float32) * (brain_mask > 0)
    cand_bin[dilated_ventricle] = 0.0

    # 3. Confidence-Guided Component Filtering
    labeled, num_comp = ndimage.label(cand_bin)
    cleaned = np.zeros_like(cand_bin)

    for c in range(1, num_comp + 1):
        comp_mask = (labeled == c)
        comp_probs = pred_mask[comp_mask]
        p_max = np.max(comp_probs) if len(comp_probs) > 0 else 0.0
        p_size = np.sum(comp_mask)

        # Retention Rule: ALWAYS retain massive lesions (>= 500 voxels) regardless of confidence drop
        # Otherwise retain if high confidence (p_max >= 0.75) AND size >= 5
        # OR if moderate confidence (p_max >= 0.60) AND size >= 100
        if p_size >= 500:
            cleaned[comp_mask] = 1.0
        elif p_max >= 0.75 and p_size >= 5:
            cleaned[comp_mask] = 1.0
        elif p_max >= 0.60 and p_size >= 100:
            cleaned[comp_mask] = 1.0

    # 4. 2D Slice Closing & Hole Filling
    clean_pred = np.zeros_like(cleaned)
    struct_close = np.ones((5, 5))
    for z in range(cleaned.shape[2]):
        if np.any(cleaned[:, :, z] > 0):
            closed_slice = ndimage.binary_closing(cleaned[:, :, z], structure=struct_close)
            clean_pred[:, :, z] = ndimage.binary_fill_holes(closed_slice).astype(np.float32)

    return clean_pred

# ==============================================================================
# 3. GRAND CHALLENGE CONTAINER PROCESSOR CLASS
# ==============================================================================

class ISLES2026Algorithm:
    def __init__(self):
        if os.path.exists("/input"):
            self.input_dir = "/input"
            self.output_dir = "/output"
        else:
            self.input_dir = os.path.join(os.path.dirname(__file__), "test_data", "input")
            self.output_dir = os.path.join(os.path.dirname(__file__), "test_data", "output")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[ISLES'26 Algorithm] Compute Device: {self.device}", flush=True)

        self.model = None
        self.in_ch = 4
        self.load_model_weights()

    def load_model_weights(self):
        ckpt_paths = [
            os.path.join(os.path.dirname(__file__), "checkpoints", "sota_patch_best.pth"),
            os.path.join(os.path.dirname(__file__), "checkpoints", "fold_0.pth"),
            os.path.join(os.path.dirname(__file__), "checkpoints", "hybrid_model_best.pth"),
            os.path.join(os.path.dirname(__file__), "checkpoints", "epoch_50.pth")
        ]

        for path in ckpt_paths:
            if os.path.exists(path):
                try:
                    state = torch.load(path, map_location=self.device)
                    if isinstance(state, dict) and 'model_state_dict' in state:
                        state = state['model_state_dict']

                    # Infer input channels from checkpoint weight shape
                    if 'enc1.0.weight' in state:
                        self.in_ch = state['enc1.0.weight'].shape[1]

                    self.model = ASPP3DPEFTAttentionUNet(in_ch=self.in_ch, out_ch=1, base=16).to(self.device)
                    self.model.load_state_dict(state, strict=False)
                    self.model.eval()
                    print(f"[ISLES'26 Algorithm] Loaded model checkpoint from: {path} (in_ch={self.in_ch})", flush=True)
                    return
                except Exception as e:
                    print(f"[ISLES'26 Algorithm] Warning loading checkpoint {path}: {e}", flush=True)

        print("[ISLES'26 Algorithm] Warning: No trained checkpoint found. Initializing default 4-channel model.", flush=True)
        self.model = ASPP3DPEFTAttentionUNet(in_ch=4, out_ch=1, base=16).to(self.device)
        self.model.eval()

    def load_volume(self, file_path):
        is_mha = file_path.endswith('.mha') or file_path.endswith('.mhd')
        if is_mha and sitk is not None:
            sitk_img = sitk.ReadImage(file_path)
            arr = sitk.GetArrayFromImage(sitk_img).astype(np.float32)
            arr = np.transpose(arr, (2, 1, 0))
            return arr, None, None, sitk_img, True
        else:
            nib_img = nib.load(file_path)
            arr = nib_img.get_fdata().astype(np.float32)
            return arr, nib_img.affine, nib_img.header, None, False

    def save_volume(self, seg_mask, prob_map, file_path_base, ext, affine, header, sitk_ref, is_mha):
        seg_output_dir = os.path.join(self.output_dir, "images", "stroke-lesion-segmentation")
        prob_output_dir = os.path.join(self.output_dir, "images", "lesion-probability-map")

        os.makedirs(seg_output_dir, exist_ok=True)
        os.makedirs(prob_output_dir, exist_ok=True)

        seg_path = os.path.join(seg_output_dir, f"{file_path_base}_stroke-lesion-segmentation{ext}")
        prob_path = os.path.join(prob_output_dir, f"{file_path_base}_lesion-probability-map{ext}")

        if is_mha and sitk is not None:
            seg_sitk = sitk.GetImageFromArray(np.transpose(seg_mask, (2, 1, 0)))
            prob_sitk = sitk.GetImageFromArray(np.transpose(prob_map.astype(np.float32), (2, 1, 0)))

            if sitk_ref is not None:
                seg_sitk.CopyInformation(sitk_ref)
                prob_sitk.CopyInformation(sitk_ref)

            sitk.WriteImage(seg_sitk, seg_path)
            sitk.WriteImage(prob_sitk, prob_path)
        else:
            if affine is None:
                affine = np.eye(4)
            nib.save(nib.Nifti1Image(seg_mask, affine, header), seg_path)
            nib.save(nib.Nifti1Image(prob_map.astype(np.float32), affine, header), prob_path)

        print(f"[ISLES'26 Algorithm] Saved segmentation: {seg_path}", flush=True)
        print(f"[ISLES'26 Algorithm] Saved probability map: {prob_path}", flush=True)

    def process(self):
        search_dirs = [
            os.path.join(self.input_dir, "images", "t1-brain-mri"),
            os.path.join(self.input_dir, "images"),
            self.input_dir
        ]

        t1_files = []
        for s_dir in search_dirs:
            if os.path.exists(s_dir):
                t1_files = sorted(glob.glob(os.path.join(s_dir, "*.nii*"))) + \
                           sorted(glob.glob(os.path.join(s_dir, "*.mha"))) + \
                           sorted(glob.glob(os.path.join(s_dir, "*.mhd")))
                if len(t1_files) > 0:
                    break

        if len(t1_files) == 0:
            print(f"[ISLES'26 Algorithm] Error: No T1 Brain MRI scans found in {self.input_dir}", flush=True)
            sys.exit(1)

        t1_path = t1_files[0]
        print(f"[ISLES'26 Algorithm] Processing input scan: {t1_path}", flush=True)

        meta_path = os.path.join(self.input_dir, "stroke-metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
                print(f"[ISLES'26 Algorithm] Ingested Metadata: {meta}", flush=True)

        raw_img, affine, header, sitk_ref, is_mha = self.load_volume(t1_path)

        brain_mask = (raw_img > 0).astype(np.float32)
        norm_img = normalize_intensity_zscore(raw_img)

        target_shape = (96, 112, 96)
        orig_shape = raw_img.shape

        img_t = torch.from_numpy(norm_img).unsqueeze(0).unsqueeze(0)
        brain_t = torch.from_numpy(brain_mask).unsqueeze(0).unsqueeze(0)

        img_res = F.interpolate(img_t, size=target_shape, mode='trilinear', align_corners=False).squeeze(0).squeeze(0).numpy()
        brain_res = F.interpolate(brain_t, size=target_shape, mode='nearest').squeeze(0).squeeze(0).numpy()

        contrast_res = np.abs(img_res - np.mean(img_res)).astype(np.float32)
        prior_res = generate_spatial_prior_channel(target_shape)
        texture_res = generate_texture_variance_channel(img_res, kernel_size=3)

        if self.in_ch == 4:
            in_channels = [img_res, contrast_res, prior_res, texture_res]
        else:
            in_channels = [img_res, contrast_res, prior_res]

        in_tensor = torch.from_numpy(np.stack(in_channels, axis=0)).unsqueeze(0).float().to(self.device)
        flipped_in_tensor = torch.flip(in_tensor, dims=[-1])

        with torch.no_grad():
            prob_orig = self.model(in_tensor)[0, 0].cpu().numpy()
            prob_flip = self.model(flipped_in_tensor)[0, 0].cpu().numpy()
            prob_unflip = np.flip(prob_flip, axis=-1)
            pred_prob_res = 0.5 * (prob_orig + prob_unflip)

        prob_peak = np.max(pred_prob_res)
        adaptive_thresh = 0.38 if prob_peak < 0.65 else 0.42

        clean_mask_res = postprocess_clean_mask(pred_prob_res, brain_res, norm_img=img_res, thresh=adaptive_thresh)

        prob_t = torch.from_numpy(pred_prob_res).unsqueeze(0).unsqueeze(0)
        mask_t = torch.from_numpy(clean_mask_res).unsqueeze(0).unsqueeze(0)

        orig_prob = F.interpolate(prob_t, size=orig_shape, mode='trilinear', align_corners=False).squeeze(0).squeeze(0).numpy()
        orig_mask = F.interpolate(mask_t, size=orig_shape, mode='nearest').squeeze(0).squeeze(0).numpy()

        orig_prob = np.clip(orig_prob * brain_mask, 0.0, 1.0)
        orig_mask = (orig_mask > 0.5).astype(np.uint8) * brain_mask.astype(np.uint8)

        ext = ".nii.gz" if t1_path.endswith(".nii.gz") or t1_path.endswith(".nii") else ".mha"
        base_name = os.path.basename(t1_path).replace(".nii.gz", "").replace(".nii", "").replace(".mha", "").replace(".mhd", "")

        self.save_volume(orig_mask, orig_prob, base_name, ext, affine, header, sitk_ref, is_mha)
        print("[ISLES'26 Algorithm] Inference completed successfully!", flush=True)

if __name__ == "__main__":
    algo = ISLES2026Algorithm()
    algo.process()
