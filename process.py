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

def postprocess_clean_mask(pred_mask, brain_mask, norm_img, thresh=0.42, min_lesion_size=35):
    """Automated postprocessor with Adaptive Ventricle Exclusion & Solid Hole Filling."""
    # 1. Base thresholding inside brain mask
    pred_bin = (pred_mask > thresh).astype(np.float32) * (brain_mask > 0)
    initial_volume = np.sum(pred_bin)
    struct = ndimage.generate_binary_structure(3, 1)

    # 2. Adaptive Parameter Selection based on initial prediction volume
    if initial_volume > 2000:
        opening_iters = 2
        min_comp_size = 1000
        dilated_iterations = 4
    else:
        opening_iters = 0
        min_comp_size = 50
        dilated_iterations = 2

    # 3. 3D Morphological Opening to sever thin bridges
    if opening_iters > 0:
        pred_bin = ndimage.binary_opening(pred_bin, structure=struct, iterations=opening_iters).astype(np.float32)

    # 4. Contralateral Midline Reflection / Hemispheric Asymmetry prior
    # Flip the volume along the X-axis (Left-Right axis, first dimension of size 96)
    flipped_img = np.flip(norm_img, axis=0)
    contralateral_diff = np.abs(norm_img - flipped_img)
    diff_smooth = ndimage.gaussian_filter(contralateral_diff, sigma=1.5)

    # 5. Central Ventricle Exclusion Corridor (X in [28%, 58%], Y in [35%, 65%], Z in [25%, 72%])
    x_dim, y_dim, z_dim = norm_img.shape
    x_indices, y_indices, z_indices = np.ogrid[:x_dim, :y_dim, :z_dim]
    norm_x = x_indices / float(x_dim)
    norm_y = y_indices / float(y_dim)
    norm_z = z_indices / float(z_dim)

    ventricle_corridor = (0.28 <= norm_x) & (norm_x <= 0.58) & \
                         (0.35 <= norm_y) & (norm_y <= 0.65) & \
                         (0.25 <= norm_z) & (norm_z <= 0.72)
                         
    csf_ventricle_mask = ventricle_corridor & (norm_img < -0.40)
    
    cleaned_components = pred_bin.copy()
    if np.sum(csf_ventricle_mask) > 0 and dilated_iterations > 0:
        dilated_ventricle_mask = ndimage.binary_dilation(csf_ventricle_mask, structure=struct, iterations=dilated_iterations)
        cleaned_components[dilated_ventricle_mask] = 0.0

    # 6. Filter out remaining disconnected central components using symmetry and size
    labeled, num_comp = ndimage.label(cleaned_components)
    for comp_idx in range(1, num_comp + 1):
        comp_mask = (labeled == comp_idx)
        comp_size = np.sum(comp_mask)
        z_c, y_c, x_c = np.where(comp_mask)
        m_x = np.mean(x_c) / float(x_dim)
        m_y = np.mean(y_c) / float(y_dim)
        
        # Calculate component mean asymmetry
        mean_asymmetry = np.mean(diff_smooth[comp_mask])
        is_central = (0.30 <= m_x <= 0.58) and (0.35 <= m_y <= 0.65)
        
        if is_central and mean_asymmetry < 0.35 and comp_size < 5000:
            cleaned_components[comp_mask] = 0.0
        elif is_central and comp_size < min_comp_size:
            cleaned_components[comp_mask] = 0.0

    # 6. 2D Slice Closing & Hole Filling (7x7 kernel fills internal necrotic core holes without outer blob expansion)
    clean_pred = np.zeros_like(cleaned_components)
    struct_close = np.ones((7, 7))
    for z in range(cleaned_components.shape[2]):
        if np.any(cleaned_components[:, :, z] > 0):
            closed_slice = ndimage.binary_closing(cleaned_components[:, :, z], structure=struct_close)
            filled_slice = ndimage.binary_fill_holes(closed_slice).astype(np.float32)
            clean_pred[:, :, z] = filled_slice
            
    return clean_pred






# ------------------------------------------------------------------------------
# 3. GRAND CHALLENGE PROCESSOR CLASS WITH DUAL MHA/NIFTI SUPPORT
# ------------------------------------------------------------------------------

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

        self.model = PEFT3DAttentionUNet(in_ch=3, out_ch=1, base=16).to(self.device)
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
                    if isinstance(state, dict) and 'model_state_dict' in state:
                        state = state['model_state_dict']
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

    def load_volume(self, file_path):
        is_mha = file_path.endswith('.mha') or file_path.endswith('.mhd')
        if is_mha and sitk is not None:
            print(f"[ISLES'26 Algorithm] Loading .mha file via SimpleITK: {file_path}", flush=True)
            sitk_img = sitk.ReadImage(file_path)
            arr = sitk.GetArrayFromImage(sitk_img).astype(np.float32) # (Z, Y, X)
            arr = np.transpose(arr, (2, 1, 0)) # transpose to (X, Y, Z)
            return arr, None, None, sitk_img, True
        else:
            print(f"[ISLES'26 Algorithm] Loading file via Nibabel: {file_path}", flush=True)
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
            # Transpose (X, Y, Z) back to (Z, Y, X) for SimpleITK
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

        print(f"[ISLES'26 Algorithm] Successfully saved segmentation: {seg_path}", flush=True)
        print(f"[ISLES'26 Algorithm] Successfully saved probability map: {prob_path}", flush=True)

    def process(self):
        # 1. Discover Input Files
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

        # 2. Ingest Stroke Metadata
        meta_path = os.path.join(self.input_dir, "stroke-metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
                print(f"[ISLES'26 Algorithm] Ingested Metadata: {meta}", flush=True)

        # 3. Load Volume (SimpleITK for .mha, Nibabel for .nii)
        raw_img, affine, header, sitk_ref, is_mha = self.load_volume(t1_path)

        brain_mask = (raw_img > 0).astype(np.float32)
        norm_img = normalize_intensity_zscore(raw_img)

        # 4. Interpolate volume to model grid (96, 112, 96)
        target_shape = (96, 112, 96)
        orig_shape = raw_img.shape

        img_t = torch.from_numpy(norm_img).unsqueeze(0).unsqueeze(0)
        brain_t = torch.from_numpy(brain_mask).unsqueeze(0).unsqueeze(0)

        img_res = F.interpolate(img_t, size=target_shape, mode='trilinear', align_corners=False).squeeze(0).squeeze(0).numpy()
        brain_res = F.interpolate(brain_t, size=target_shape, mode='nearest').squeeze(0).squeeze(0).numpy()

        # 5. Generate Anomaly Contrast & Spatial Prior Channels
        contrast_res = np.abs(img_res - np.mean(img_res)).astype(np.float32)
        prior_res = generate_spatial_prior_channel(target_shape)

        # 6. Model Inference with TTA Sagittal Mirror Flip (NO Retraining Required!)
        in_tensor = torch.from_numpy(np.stack([img_res, contrast_res, prior_res], axis=0)).unsqueeze(0).float().to(self.device)
        flipped_in_tensor = torch.flip(in_tensor, dims=[2])

        with torch.no_grad():
            prob_orig = self.model(in_tensor)[0, 0].cpu().numpy()
            prob_flip = self.model(flipped_in_tensor)[0, 0].cpu().numpy()
            prob_unflip = np.flip(prob_flip, axis=0)
            # TTA Ensemble Averaging: Smooths prediction noise and boosts lesion recall
            pred_prob_res = 0.5 * (prob_orig + prob_unflip)

        # Dynamic Threshold Calibration: Adaptive threshold based on prediction peak confidence
        prob_peak = np.max(pred_prob_res)
        adaptive_thresh = 0.38 if prob_peak < 0.65 else 0.42

        # Clean 3D noise filtering & Bilateral Hemispheric Asymmetry Filtering
        clean_mask_res = postprocess_clean_mask(pred_prob_res, brain_res, norm_img=img_res, thresh=adaptive_thresh)



        # 7. Resample back to original spatial volume
        prob_t = torch.from_numpy(pred_prob_res).unsqueeze(0).unsqueeze(0)
        mask_t = torch.from_numpy(clean_mask_res).unsqueeze(0).unsqueeze(0)

        orig_prob = F.interpolate(prob_t, size=orig_shape, mode='trilinear', align_corners=False).squeeze(0).squeeze(0).numpy()
        orig_mask = F.interpolate(mask_t, size=orig_shape, mode='nearest').squeeze(0).squeeze(0).numpy()

        orig_prob = np.clip(orig_prob * brain_mask, 0.0, 1.0)
        orig_mask = (orig_mask > 0.5).astype(np.uint8) * brain_mask.astype(np.uint8)

        # 8. Save Outputs
        ext = ".nii.gz" if t1_path.endswith(".nii.gz") or t1_path.endswith(".nii") else ".mha"
        base_name = os.path.basename(t1_path).replace(".nii.gz", "").replace(".nii", "").replace(".mha", "").replace(".mhd", "")

        self.save_volume(orig_mask, orig_prob, base_name, ext, affine, header, sitk_ref, is_mha)
        print("[ISLES'26 Algorithm] Inference completed successfully!", flush=True)

if __name__ == "__main__":
    algo = ISLES2026Algorithm()
    algo.process()
