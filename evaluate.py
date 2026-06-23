import os
import argparse
import torch
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim, mean_absolute_error as mae

from models.gen.SPANet import Generator
from data.sen12mscr_dataset import SEN12MSCRDataset
from torch.utils.data import DataLoader

def calculate_sam(pred, target):
    dot = np.sum(pred * target, axis=0)
    norm_p = np.linalg.norm(pred, axis=0)
    norm_t = np.linalg.norm(target, axis=0)
    denom = norm_p * norm_t + 1e-8
    cos_theta = np.clip(dot / denom, -1.0, 1.0)
    sam = np.arccos(cos_theta)
    return np.mean(sam)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--dataroot', type=str, required=True)
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    state_dict = torch.load(args.checkpoint, map_location=device)
    first_layer_weight = state_dict.get('gen.gen.down1.conv.weight', None)
    in_ch = first_layer_weight.shape[1] if first_layer_weight is not None else 4
    
    gen = Generator(gpu_ids=[], in_ch=in_ch).to(device)
    gen.load_state_dict(state_dict)
    gen.eval()
    
    dataset = SEN12MSCRDataset(args.dataroot, split='val')
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    os.makedirs('results/images', exist_ok=True)
    
    results = []
    
    print(f"Evaluating {len(dataset)} samples...")
    for i, batch in enumerate(loader):
        c_img = batch['input'].to(device)
        t_img = batch['target'].to(device)
        sar = batch['sar'].to(device)
        
        if in_ch == 6:
            input_tensor = torch.cat([c_img, sar], dim=1)
        else:
            input_tensor = c_img
            
        with torch.no_grad():
            _, pred = gen(input_tensor)
            
        p_np = pred.squeeze(0).cpu().numpy()
        t_np = t_img.squeeze(0).cpu().numpy()
        c_np = c_img.squeeze(0).cpu().numpy()
        
        p_np = np.clip((p_np + 1) / 2.0, 0, 1)
        t_np = np.clip((t_np + 1) / 2.0, 0, 1)
        c_np = np.clip((c_np + 1) / 2.0, 0, 1)
        
        p_val = psnr(t_np, p_np, data_range=1.0)
        s_val = ssim(t_np, p_np, data_range=1.0, channel_axis=0)
        m_val = mae(t_np, p_np)
        sam_val = calculate_sam(p_np, t_np)
        
        results.append({
            'sample_id': i,
            'psnr': p_val,
            'ssim': s_val,
            'mae': m_val,
            'sam': sam_val
        })
        
        c_rgb = (c_np[:3].transpose(1, 2, 0) * 255).astype(np.uint8)
        p_rgb = (p_np[:3].transpose(1, 2, 0) * 255).astype(np.uint8)
        t_rgb = (t_np[:3].transpose(1, 2, 0) * 255).astype(np.uint8)
        
        combined = Image.new('RGB', (c_rgb.shape[1] * 3, c_rgb.shape[0]))
        combined.paste(Image.fromarray(c_rgb), (0, 0))
        combined.paste(Image.fromarray(p_rgb), (c_rgb.shape[1], 0))
        combined.paste(Image.fromarray(t_rgb), (c_rgb.shape[1] * 2, 0))
        
        draw = ImageDraw.Draw(combined)
        text = f"PSNR: {p_val:.2f} SSIM: {s_val:.3f}"
        draw.text((c_rgb.shape[1] + 10, 10), text, fill=(255, 0, 0))
        
        combined.save(f"results/images/sample_{i:04d}.png")
        
    df = pd.DataFrame(results)
    df.to_csv("results/metrics.csv", index=False)
    print("Evaluation complete. Results saved to results/metrics.csv")

if __name__ == '__main__':
    main()
