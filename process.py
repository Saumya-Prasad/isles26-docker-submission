import os
import sys
import glob
import json
import numpy as np
import nibabel as nib
import scipy.ndimage as ndimage

import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------------------
# 1. MODEL ARCHITECTURE DEFINITION (Matching 5-Fold Trained Checkpoints)
# ------------------------------------------------------------------------------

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

class PEFT3DAttentionUNet(nn.Module):
    def __init__(self, in_ch=2, out_ch=1, base=16):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv3d(in_ch, base, 3, padding=1), nn.BatchNorm3d(base), nn.ReLU(inplace=True))
        self.adapt1 = AdapterBlock3D(base)
        self.down1 = nn.Conv3d(base, base*2, 3, stride=2, padding=1)
        
        self.enc2 = nn.Sequential(nn.BatchNorm3d(base*2), nn.ReLU(inplace=True), nn.Conv3d(base*2, base*2, 3, padding=1))
        self.adapt2 = AdapterBlock3D(base*2)
        self.down2 = nn.Conv3d(base*2, base*4, 3, stride=2, padding=1)
        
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
        bn = self.adapt_bn(self.bottleneck(self.down2(e2)))
        
        d2 = self.dec2(torch.cat([self.up2(bn), self.att2(self.up2(bn), e2)], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), self.att1(self.up1(d2), e1)], dim=1))
        
        logits = self.head(d1)
        return torch.sigmoid(logits)

# ------------------------------------------------------------------------------
# 2. PREPROCESSING & ANOMALY PRIOR UTILITIES
# ------------------------------------------------------------------------------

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
    prior = np.exp(-2.0 * (dist_from_center**2)).astype(np.float32)
    return prior

def postprocess_clean_mask(pred_mask, brain_mask, min_lesion_size=35):
    cleaned = (pred_mask > 0.45).astype(np.float32) * (brain_mask > 0)
    labeled, num_components = ndimage.label(cleaned)
    if num_components > 0:
        component_sizes = ndimage.sum(cleaned, labeled, range(1, num_components + 1))
        small_mask = component_sizes < min_lesion_size
        remove_pixels = small_mask[labeled - 1]
        remove_pixels[labeled == 0] = False
        cleaned[remove_pixels] = 0
    cleaned = ndimage.binary_fill_holes(cleaned).astype(np.float32)
    return cleaned

# ------------------------------------------------------------------------------
# 3. GRAND CHALLENGE PROCESSOR CLASS
# ------------------------------------------------------------------------------

class ISLES2026Algorithm:
    def __init__(self):
        # Default container paths vs local fallback test paths
        if os.path.exists("/input"):
            self.input_dir = "/input"
            self.output_dir = "/output"
        else:
            self.input_dir = os.path.join(os.path.dirname(__file__), "test_data", "input")
            self.output_dir = os.path.join(os.path.dirname(__file__), "test_data", "output")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[ISLES'26 Algorithm] Compute Device: {self.device}", flush=True)

        self.model = PEFT3DAttentionUNet(in_ch=2, out_ch=1, base=16).to(self.device)
        self.load_model_weights()

    def load_model_weights(self):
        ckpt_paths = [
            os.path.join(os.path.dirname(__file__), "checkpoints", "hybrid_model_best.pth"),
            "checkpoints/hybrid_model_best.pth",
            "/opt/algorithm/checkpoints/hybrid_model_best.pth"
        ]
        loaded = False
        for path in ckpt_paths:
            if os.path.exists(path):
                try:
                    state = torch.load(path, map_location=self.device)
                    self.model.load_state_dict(state, strict=True)
                    self.model.eval()
                    print(f"[ISLES'26 Algorithm] Successfully loaded model checkpoint from: {path}", flush=True)
                    loaded = True
                    break
                except Exception as e:
                    print(f"Warning loading checkpoint {path}: {e}", flush=True)
        if not loaded:
            print("[ISLES'26 Algorithm] Warning: No trained checkpoint found. Using initialized weights.", flush=True)
            self.model.eval()

    def process(self):
        # 1. Discover T1 Brain MRI Input Files
        search_dirs = [
            os.path.join(self.input_dir, "images", "t1-brain-mri"),
            os.path.join(self.input_dir, "images"),
            self.input_dir
        ]

        t1_files = []
        for s_dir in search_dirs:
            if os.path.exists(s_dir):
                t1_files = sorted(glob.glob(os.path.join(s_dir, "*.nii*"))) + \
                           sorted(glob.glob(os.path.join(s_dir, "*.mha")))
                if len(t1_files) > 0:
                    break

        if len(t1_files) == 0:
            print(f"[ISLES'26 Algorithm] Error: No T1 Brain MRI scans found in {self.input_dir}", flush=True)
            sys.exit(1)

        t1_path = t1_files[0]
        print(f"[ISLES'26 Algorithm] Processing input scan: {t1_path}", flush=True)

        # 2. Read Stroke Metadata if available
        meta_path = os.path.join(self.input_dir, "stroke-metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
                print(f"[ISLES'26 Algorithm] Metadata ingested: {meta}", flush=True)

        # 3. Load NIfTI / MHA Volume
        input_nib = nib.load(t1_path)
        raw_img = input_nib.get_fdata().astype(np.float32)
        affine = input_nib.affine
        header = input_nib.header

        brain_mask = (raw_img > 0).astype(np.float32)
        norm_img = normalize_intensity_zscore(raw_img)

        # 4. Interpolate volume to model shape (96, 112, 96)
        target_shape = (96, 112, 96)
        orig_shape = raw_img.shape

        img_t = torch.from_numpy(norm_img).unsqueeze(0).unsqueeze(0)
        brain_t = torch.from_numpy(brain_mask).unsqueeze(0).unsqueeze(0)

        img_res = F.interpolate(img_t, size=target_shape, mode='trilinear', align_corners=False).squeeze(0).squeeze(0).numpy()
        brain_res = F.interpolate(brain_t, size=target_shape, mode='nearest').squeeze(0).squeeze(0).numpy()

        # 5. Generate Spatial Prior Channel
        prior_res = generate_spatial_prior_channel(target_shape)

        # 6. Tensor Preparation & Single-Pass Inference
        in_tensor = torch.from_numpy(np.stack([img_res, prior_res], axis=0)).unsqueeze(0).float().to(self.device)

        with torch.no_grad():
            pred_prob_res = self.model(in_tensor)[0, 0].cpu().numpy()

        # Clean 3D connected component filtering & brain tissue masking
        clean_mask_res = postprocess_clean_mask(pred_prob_res, brain_res, min_lesion_size=35)

        # 7. Resample prediction back to original input spatial volume
        prob_t = torch.from_numpy(pred_prob_res).unsqueeze(0).unsqueeze(0)
        mask_t = torch.from_numpy(clean_mask_res).unsqueeze(0).unsqueeze(0)

        orig_prob = F.interpolate(prob_t, size=orig_shape, mode='trilinear', align_corners=False).squeeze(0).squeeze(0).numpy()
        orig_mask = F.interpolate(mask_t, size=orig_shape, mode='nearest').squeeze(0).squeeze(0).numpy()

        orig_prob = np.clip(orig_prob * brain_mask, 0.0, 1.0)
        orig_mask = (orig_mask > 0.5).astype(np.uint8) * brain_mask.astype(np.uint8)

        # 8. Create Output Directories
        seg_output_dir = os.path.join(self.output_dir, "images", "stroke-lesion-segmentation")
        prob_output_dir = os.path.join(self.output_dir, "images", "lesion-probability-map")

        os.makedirs(seg_output_dir, exist_ok=True)
        os.makedirs(prob_output_dir, exist_ok=True)

        # Determine file extension (.nii.gz or .mha)
        ext = ".nii.gz" if t1_path.endswith(".nii.gz") or t1_path.endswith(".nii") else ".mha"
        base_name = os.path.basename(t1_path).replace(".nii.gz", "").replace(".nii", "").replace(".mha", "")

        seg_path = os.path.join(seg_output_dir, f"{base_name}_stroke-lesion-segmentation{ext}")
        prob_path = os.path.join(prob_output_dir, f"{base_name}_lesion-probability-map{ext}")

        # Save output NIfTI files with original header/affine
        nib.save(nib.Nifti1Image(orig_mask, affine, header), seg_path)
        nib.save(nib.Nifti1Image(orig_prob.astype(np.float32), affine, header), prob_path)

        print(f"[ISLES'26 Algorithm] Saved Segmentation Mask to: {seg_path}", flush=True)
        print(f"[ISLES'26 Algorithm] Saved Probability Map to: {prob_path}", flush=True)
        print("[ISLES'26 Algorithm] Inference completed successfully!", flush=True)

if __name__ == "__main__":
    algo = ISLES2026Algorithm()
    algo.process()
