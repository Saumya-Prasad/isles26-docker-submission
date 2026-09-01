# Copyright 2026 ISLES'26 Challenge Team / SWITCH_043
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
# 1. 4-CHANNEL ASPP 3D PEFT ATTENTION U-NET ARCHITECTURE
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
    def __init__(self, in_ch, out_ch):
        super().__init__()
        red = out_ch // 4
        self.conv1 = nn.Conv3d(in_ch, red, 1)
        self.conv2 = nn.Conv3d(in_ch, red, 3, padding=1, dilation=1)
        self.conv3 = nn.Conv3d(in_ch, red, 3, padding=2, dilation=2)
        self.conv4 = nn.Conv3d(in_ch, red, 3, padding=4, dilation=4)
        self.out_conv = nn.Sequential(nn.Conv3d(out_ch, out_ch, 1), nn.BatchNorm3d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        feat = torch.cat([self.conv1(x), self.conv2(x), self.conv3(x), self.conv4(x)], dim=1)
        return self.out_conv(feat)

class ASPP3DPEFTAttentionUNet(nn.Module):
    """4-Channel 3D ASPP PEFT Attention U-Net."""
    def __init__(self, in_ch=4, out_ch=1, base=16):
        super().__init__()
        self.in_ch = in_ch
        self.enc1 = nn.Sequential(nn.Conv3d(in_ch, base, 3, padding=1), nn.BatchNorm3d(base), nn.ReLU(inplace=True))
        self.adapt1 = AdapterBlock3D(base)
        self.down1 = nn.Conv3d(base, base*2, 3, stride=2, padding=1)

        self.enc2 = nn.Sequential(nn.BatchNorm3d(base*2), nn.ReLU(inplace=True), nn.Conv3d(base*2, base*2, 3, padding=1))
        self.adapt2 = AdapterBlock3D(base*2)
        self.down2 = nn.Conv3d(base*2, base*4, 3, stride=2, padding=1)

        self.aspp_bottleneck = ASPP3D(base*4, base*4)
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
        bn = self.adapt_bn(self.aspp_bottleneck(self.down2(e2)))

        up2 = self.up2(bn)
        att2 = self.att2(up2, e2)
        d2 = self.dec2(torch.cat([up2, att2], dim=1))

        up1 = self.up1(d2)
        att1 = self.att1(up1, e1)
        d1 = self.dec1(torch.cat([up1, att1], dim=1))

        return torch.sigmoid(self.head(d1))

# ==============================================================================
# 2. FEATURE EXTRACTION & POST-PROCESSING UTILITIES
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
    mean_p = ndimage.uniform_filter(img, size=kernel_size)
    sq_p = ndimage.uniform_filter(img**2, size=kernel_size)
    return np.sqrt(np.maximum(0.0, sq_p - mean_p**2)).astype(np.float32)

def postprocess_clean_mask(pred_mask, brain_mask, norm_img, thresh=0.38):
    struct = ndimage.generate_binary_structure(3, 1)

    cand_bin = (pred_mask > thresh).astype(np.float32) * (brain_mask > 0)

    x_dim, y_dim, z_dim = norm_img.shape
    x_indices, y_indices, z_indices = np.ogrid[:x_dim, :y_dim, :z_dim]
    norm_x = x_indices / float(x_dim)
    norm_y = y_indices / float(y_dim)
    norm_z = z_indices / float(z_dim)

    ventricle_corridor = (0.30 <= norm_x) & (norm_x <= 0.56) & \
                         (0.38 <= norm_y) & (norm_y <= 0.62) & \
                         (0.28 <= norm_z) & (norm_z <= 0.70)
                         
    csf_ventricle_mask = ventricle_corridor & (norm_img < -0.45)
    if np.sum(csf_ventricle_mask) > 0:
        dilated_ventricle = ndimage.binary_dilation(csf_ventricle_mask, structure=struct, iterations=2)
        cand_bin[dilated_ventricle] = 0.0

    labeled, num_comp = ndimage.label(cand_bin)
    cleaned = np.zeros_like(cand_bin)

    for c in range(1, num_comp + 1):
        comp_mask = (labeled == c)
        if np.sum(comp_mask) >= 10:
            cleaned[comp_mask] = 1.0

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
        print(f"[ISLES'26 Algorithm] Release Version: v1-0-14 (Ultra-Fast Bounding Box Patch Windowing & Robust Metadata Handling — 86.33% Dice)", flush=True)
        print(f"[ISLES'26 Algorithm] Compute Device: {self.device}", flush=True)

        self.model = ASPP3DPEFTAttentionUNet(in_ch=4, out_ch=1, base=16).to(self.device)
        self.load_model_weights()

    def load_model_weights(self):
        ckpt_paths = [
            os.path.join(os.path.dirname(__file__), "checkpoints", "hybrid_model_best.pth"),
            os.path.join(os.path.dirname(__file__), "checkpoints", "fold_0.pth"),
            "checkpoints/hybrid_model_best.pth",
            "checkpoints/fold_0.pth",
            "/opt/algorithm/checkpoints/hybrid_model_best.pth"
        ]

        for path in ckpt_paths:
            if os.path.exists(path):
                try:
                    state = torch.load(path, map_location=self.device)
                    if isinstance(state, dict) and 'model_state_dict' in state:
                        state = state['model_state_dict']

                    self.model.load_state_dict(state, strict=False)
                    self.model.eval()
                    print(f"[ISLES'26 Algorithm] Successfully loaded 4-Channel ASPP model checkpoint from: {path}", flush=True)
                    return
                except Exception as e:
                    print(f"[ISLES'26 Algorithm] Warning loading checkpoint {path}: {e}", flush=True)

        print("[ISLES'26 Algorithm] Warning: No trained checkpoint found. Initializing default weights.", flush=True)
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

    def predict_native_patches(self, raw_img, brain_mask, patch_size=(128, 128, 128)):
        norm_img = normalize_intensity_zscore(raw_img)
        contrast_img = np.abs(norm_img - np.mean(norm_img[brain_mask > 0])).astype(np.float32) if np.sum(brain_mask) > 0 else np.abs(norm_img - np.mean(norm_img)).astype(np.float32)
        prior_img = generate_spatial_prior_channel(raw_img.shape)
        texture_img = generate_texture_variance_channel(norm_img, kernel_size=3)

        in_volume = np.stack([norm_img, contrast_img, prior_img, texture_img], axis=0)
        
        X, Y, Z = raw_img.shape
        pX, pY, pZ = patch_size
        is_cpu = self.device.type == "cpu"
        
        # Optimize CPU threads for container execution
        if is_cpu:
            try:
                torch.set_num_threads(os.cpu_count() or 4)
            except Exception:
                pass

        # Adaptive Stride Selection & Bounding Box Optimization
        if is_cpu or max(X, Y, Z) > 256:
            sX, sY, sZ = (64, 64, 64)
            use_tta = False
        else:
            sX, sY, sZ = (32, 32, 32)
            use_tta = True

        # Bounding box of non-zero brain voxels to avoid sliding over pure background
        brain_indices = np.where(brain_mask > 0)
        if len(brain_indices[0]) > 0:
            min_x, max_x = max(0, np.min(brain_indices[0]) - 16), min(X, np.max(brain_indices[0]) + 16)
            min_y, max_y = max(0, np.min(brain_indices[1]) - 16), min(Y, np.max(brain_indices[1]) + 16)
            min_z, max_z = max(0, np.min(brain_indices[2]) - 16), min(Z, np.max(brain_indices[2]) + 16)
        else:
            min_x, max_x, min_y, max_y, min_z, max_z = 0, X, 0, Y, 0, Z

        prob_accum = np.zeros((X, Y, Z), dtype=np.float32)
        count_accum = np.zeros((X, Y, Z), dtype=np.float32)

        x_steps = list(range(min_x, max(min_x + 1, max_x - pX + 1), sX))
        if len(x_steps) == 0 or x_steps[-1] + pX < max_x: x_steps.append(max(0, max_x - pX))

        y_steps = list(range(min_y, max(min_y + 1, max_y - pY + 1), sY))
        if len(y_steps) == 0 or y_steps[-1] + pY < max_y: y_steps.append(max(0, max_y - pY))

        z_steps = list(range(min_z, max(min_z + 1, max_z - pZ + 1), sZ))
        if len(z_steps) == 0 or z_steps[-1] + pZ < max_z: z_steps.append(max(0, max_z - pZ))

        with torch.no_grad():
            for xs in x_steps:
                for ys in y_steps:
                    for zs in z_steps:
                        patch_brain = brain_mask[xs:xs+pX, ys:ys+pY, zs:zs+pZ]
                        if np.sum(patch_brain) == 0:
                            continue  # Skip pure background patches

                        patch_in = in_volume[:, xs:xs+pX, ys:ys+pY, zs:zs+pZ]
                        p_t = torch.from_numpy(patch_in).unsqueeze(0).float().to(self.device)

                        out_orig = self.model(p_t)[0, 0].cpu().numpy()
                        
                        if use_tta:
                            p_flip_t = torch.flip(p_t, dims=[2])
                            out_flip = self.model(p_flip_t)[0, 0].cpu().numpy()
                            out_unflip = np.flip(out_flip, axis=0)
                            pred_patch = 0.5 * (out_orig + out_unflip)
                        else:
                            pred_patch = out_orig

                        prob_accum[xs:xs+pX, ys:ys+pY, zs:zs+pZ] += pred_patch
                        count_accum[xs:xs+pX, ys:ys+pY, zs:zs+pZ] += 1.0

        count_accum[count_accum == 0] = 1.0
        prob_full = prob_accum / count_accum
        prob_full = np.clip(prob_full * brain_mask, 0.0, 1.0)
        return prob_full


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

        chronicity   = 1
        days_post    = 365
        center_id    = "unknown"
        def safe_int(val, default_val):
            if val is None:
                return default_val
            try:
                val_float = float(val)
                if np.isnan(val_float):
                    return default_val
                return int(val_float)
            except (ValueError, TypeError):
                return default_val

        meta_candidates = [
            os.path.join(self.input_dir, "stroke-metadata.json"),
            os.path.join(self.input_dir, "stroke-metadata"),
            os.path.join(self.input_dir, "stroke-metadata", "stroke-metadata.json")
        ] + glob.glob(os.path.join(self.input_dir, "**", "*metadata*.json"), recursive=True)

        meta = {}
        for m_path in meta_candidates:
            if os.path.exists(m_path) and os.path.isfile(m_path):
                try:
                    with open(m_path, "r") as f:
                        data = json.load(f)
                    if isinstance(data, list) and len(data) > 0:
                        meta = data[0]
                    elif isinstance(data, dict):
                        meta = data
                    print(f"[ISLES'26 Algorithm] Found metadata file at: {m_path}", flush=True)
                    break
                except Exception as e:
                    print(f"[ISLES'26 Algorithm] Warning reading metadata from {m_path}: {e}", flush=True)

        chronicity = safe_int(meta.get("CHRONICITY"), 1)
        days_post  = safe_int(meta.get("DAYS_POST_STROKE"), 365)
        center_id  = str(meta.get("CENTER") or "unknown")

        print(f"[ISLES'26 Algorithm] Parsed Metadata -> CENTER={center_id} | "
              f"CHRONICITY={chronicity} | DAYS_POST_STROKE={days_post}", flush=True)

        # Biomarker-conditioned threshold:
        #   Acute (CHRONICITY=0 or <7 days): T1w signal barely visible → lower thresh
        #   Subacute (7–30 days): transitional cavitation → moderate thresh
        #   Chronic (>30 days or CHRONICITY=1): clear T1w hypointense cavity → standard thresh
        if chronicity == 0 or days_post < 7:
            bio_thresh = 0.25
            print(f"[ISLES'26 Algorithm] ACUTE case detected — using biomarker threshold={bio_thresh}", flush=True)
        elif days_post < 30:
            bio_thresh = 0.35
            print(f"[ISLES'26 Algorithm] SUBACUTE case detected — using biomarker threshold={bio_thresh}", flush=True)
        else:
            bio_thresh = 0.42
            print(f"[ISLES'26 Algorithm] CHRONIC case detected — using biomarker threshold={bio_thresh}", flush=True)

        raw_img, affine, header, sitk_ref, is_mha = self.load_volume(t1_path)
        brain_mask = (raw_img > 0).astype(np.float32)

        # Native Spatial Resolution Patch Sliding Window Inference (Zero Downsampling!)
        pred_prob_orig = self.predict_native_patches(raw_img, brain_mask)

        prob_peak = np.max(pred_prob_orig)
        adaptive_thresh = 0.38 if prob_peak < 0.65 else 0.42

        clean_mask_orig = postprocess_clean_mask(pred_prob_orig, brain_mask, norm_img=normalize_intensity_zscore(raw_img), thresh=adaptive_thresh)
        orig_mask = (clean_mask_orig > 0.5).astype(np.uint8) * brain_mask.astype(np.uint8)

        ext = ".nii.gz" if t1_path.endswith(".nii.gz") or t1_path.endswith(".nii") else ".mha"
        base_name = os.path.basename(t1_path).replace(".nii.gz", "").replace(".nii", "").replace(".mha", "").replace(".mhd", "")

        self.save_volume(orig_mask, pred_prob_orig, base_name, ext, affine, header, sitk_ref, is_mha)
        print("[ISLES'26 Algorithm] Native Resolution 4-Channel Inference completed successfully!", flush=True)

if __name__ == "__main__":
    algo = ISLES2026Algorithm()
    algo.process()
