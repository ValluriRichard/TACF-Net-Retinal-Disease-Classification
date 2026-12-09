import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models

# ==============================================================================
# USER CONFIGURATION (SET YOUR FILE PATHS HERE)
# ==============================================================================
IMAGE_PATH = r"test\CNV\cnv_test_1006.jpg"   # <-- Put your image path here
MODEL_PATH = "best_tacf_net.pth"             # <-- Path to your downloaded .pth file
SHOW_PLOT  = True                            # <-- Set to False if you only want console output


# ==============================================================================
# 1. TACF-NET ARCHITECTURE DEFINITION
# ==============================================================================
class CrossBranchAttentionBlock(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.attn_a_to_b = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_b_to_a = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_a = nn.LayerNorm(embed_dim)
        self.norm_b = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, feat_a, feat_b):
        fa = feat_a.unsqueeze(1)
        fb = feat_b.unsqueeze(1)
        attn_out_a, _ = self.attn_a_to_b(query=fa, key=fb, value=fb)
        attn_out_b, _ = self.attn_b_to_a(query=fb, key=fa, value=fa)
        out_a = self.norm_a(fa + attn_out_a).squeeze(1)
        out_b = self.norm_b(fb + attn_out_b).squeeze(1)
        return self.ffn(torch.cat([out_a, out_b], dim=1))


class TACFNet(nn.Module):
    def __init__(self, num_classes=8, embed_dim=512, num_heads=8):
        super().__init__()
        # Branch 1: EfficientNet-B3
        self.branch_eff = models.efficientnet_b3(weights=None)
        in_eff = self.branch_eff.classifier[1].in_features
        self.branch_eff.classifier = nn.Identity()

        # Branch 2: Swin-T
        self.branch_swin = models.swin_t(weights=None)
        in_swin = self.branch_swin.head.in_features
        self.branch_swin.head = nn.Identity()

        # Branch 3: ViT-B/16
        self.branch_vit = models.vit_b_16(weights=None)
        in_vit = self.branch_vit.heads.head.in_features
        self.branch_vit.heads.head = nn.Identity()

        # Feature Alignment Projections
        self.proj_eff = nn.Sequential(nn.Linear(in_eff, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.proj_swin = nn.Sequential(nn.Linear(in_swin, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.proj_vit = nn.Sequential(nn.Linear(in_vit, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())

        # Cross-Branch Attention Blocks
        self.cross_eff_swin = CrossBranchAttentionBlock(embed_dim, num_heads)
        self.cross_eff_vit = CrossBranchAttentionBlock(embed_dim, num_heads)
        self.cross_swin_vit = CrossBranchAttentionBlock(embed_dim, num_heads)

        # Dynamic Gating Network
        self.gating_network = nn.Sequential(
            nn.Linear(embed_dim * 3, 128),
            nn.GELU(),
            nn.Linear(128, 3),
            nn.Softmax(dim=1)
        )

        # Refinement & Head
        self.refinement = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(p=0.3)
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        fe = self.proj_eff(self.branch_eff(x))
        fs = self.proj_swin(self.branch_swin(x))
        fv = self.proj_vit(self.branch_vit(x))

        f_es = self.cross_eff_swin(fe, fs)
        f_ev = self.cross_eff_vit(fe, fv)
        f_sv = self.cross_swin_vit(fs, fv)

        weights = self.gating_network(torch.cat([f_es, f_ev, f_sv], dim=1))
        alpha, beta, gamma = weights[:, 0:1], weights[:, 1:2], weights[:, 2:3]

        f_fused = (alpha * f_es) + (beta * f_ev) + (gamma * f_sv)
        logits = self.classifier(self.refinement(f_fused))
        probs = torch.softmax(logits, dim=1)

        return probs, weights


# ------------------------------------------------------------------------------
# 2. PREDICTION AND VISUALIZATION PIPELINE
# ------------------------------------------------------------------------------
CLASSES = sorted(['AMD', 'CNV', 'CSR', 'DME', 'DR', 'DRUSEN', 'MH', 'NORMAL'])

def main():
    if not os.path.exists(IMAGE_PATH):
        print(f"[-] Error: Image path '{IMAGE_PATH}' does not exist.")
        return

    if not os.path.exists(MODEL_PATH):
        print(f"[-] Error: Model file '{MODEL_PATH}' was not found.")
        return

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"[+] Running inference on: {device}")

    # Load Model
    model = TACFNet(num_classes=8)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Preprocessing
    preprocess = T.Compose([
        T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    raw_image = Image.open(IMAGE_PATH).convert('RGB')
    input_tensor = preprocess(raw_image).unsqueeze(0).to(device)

    # Forward Pass
    with torch.no_grad():
        probs, weights = model(input_tensor)
        probs = probs.squeeze().cpu().numpy()
        weights = weights.squeeze().cpu().numpy()

    pred_idx = np.argmax(probs)
    pred_class = CLASSES[pred_idx]
    confidence = probs[pred_idx] * 100

    alpha, beta, gamma = weights[0], weights[1], weights[2]

    # Console Output
    print("\n" + "=" * 60)
    print("🔬 TACF-NET RETINAL OCT DIAGNOSTIC ANALYSIS")
    print("=" * 60)
    print(f"Image File:          {os.path.basename(IMAGE_PATH)}")
    print(f"Predicted Diagnosis: {pred_class}")
    print(f"Confidence Level:    {confidence:.2f}%")
    print("-" * 60)
    print("Learned Cross-Branch Attention Gating Contribution:")
    print(f"  • α (EfficientNet-B3 ↔ Swin-T) : {alpha * 100:.2f}%")
    print(f"  • β (EfficientNet-B3 ↔ ViT-B16): {beta * 100:.2f}%")
    print(f"  • γ (Swin-T ↔ ViT-B16)         : {gamma * 100:.2f}%")
    print("-" * 60)
    print("Full 8-Class Probability Breakdown:")
    for cls_name, p in zip(CLASSES, probs):
        bar = "█" * int(p * 25)
        marker = " ◄ [DIAGNOSIS]" if cls_name == pred_class else ""
        print(f"  {cls_name:8s} | {p * 100:6.2f}% | {bar}{marker}")
    print("=" * 60 + "\n")

    # Visual Display
    if SHOW_PLOT:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        # 1. Image
        axes[0].imshow(raw_image)
        axes[0].set_title(f"Input OCT Scan\nPredicted: {pred_class} ({confidence:.1f}%)", fontsize=11, fontweight='bold')
        axes[0].axis('off')

        # 2. Probabilities
        y_pos = np.arange(len(CLASSES))
        colors = ['#2b5c8f' if cls != pred_class else '#d9534f' for cls in CLASSES]
        axes[1].barh(y_pos, probs * 100, color=colors)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(CLASSES, fontsize=10)
        axes[1].set_xlim([0, 105])
        axes[1].set_xlabel("Probability (%)")
        axes[1].set_title("8-Class Probability Spectrum", fontsize=11, fontweight='bold')
        axes[1].invert_yaxis()
        for i, v in enumerate(probs * 100):
            axes[1].text(v + 1.5, i, f"{v:.1f}%", va='center', fontsize=9, fontweight='bold' if CLASSES[i] == pred_class else 'normal')

        # 3. Gating Weights
        gate_names = ['EffNet ↔ Swin\n(α)', 'EffNet ↔ ViT\n(β)', 'Swin ↔ ViT\n(γ)']
        gate_vals = [alpha * 100, beta * 100, gamma * 100]
        axes[2].bar(gate_names, gate_vals, color=['#4caf50', '#2196f3', '#ff9800'], width=0.5, edgecolor='black')
        axes[2].set_ylim([0, 100])
        axes[2].set_ylabel("Weight (%)")
        axes[2].set_title("Dynamic Branch Gating Weights", fontsize=11, fontweight='bold')
        for i, v in enumerate(gate_vals):
            axes[2].text(i, v + 2, f"{v:.1f}%", ha='center', fontweight='bold', fontsize=10)

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()