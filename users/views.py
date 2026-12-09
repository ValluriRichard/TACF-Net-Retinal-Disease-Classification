import os
import io
import base64
from PIL import Image
import numpy as np
import cv2

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models
from django.shortcuts import render
from django.conf import settings

# Create your views here.
def userhome(request):
    user = request.user
    return render(request, 'user/userhome.html', {'user':user})

def userlivetracker(request):
    return render(request, 'user/userlivetracker.html')

# ------------------------------------------------------------------------------
# 1. TACF-NET ARCHITECTURE & GRAD-CAM BACKBONE HOOKS
# ------------------------------------------------------------------------------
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
        self.branch_eff = models.efficientnet_b3(weights=None)
        in_eff = self.branch_eff.classifier[1].in_features
        self.branch_eff.classifier = nn.Identity()

        self.branch_swin = models.swin_t(weights=None)
        in_swin = self.branch_swin.head.in_features
        self.branch_swin.head = nn.Identity()

        self.branch_vit = models.vit_b_16(weights=None)
        in_vit = self.branch_vit.heads.head.in_features
        self.branch_vit.heads.head = nn.Identity()

        self.proj_eff = nn.Sequential(nn.Linear(in_eff, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.proj_swin = nn.Sequential(nn.Linear(in_swin, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.proj_vit = nn.Sequential(nn.Linear(in_vit, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())

        self.cross_eff_swin = CrossBranchAttentionBlock(embed_dim, num_heads)
        self.cross_eff_vit = CrossBranchAttentionBlock(embed_dim, num_heads)
        self.cross_swin_vit = CrossBranchAttentionBlock(embed_dim, num_heads)

        self.gating_network = nn.Sequential(
            nn.Linear(embed_dim * 3, 128),
            nn.GELU(),
            nn.Linear(128, 3),
            nn.Softmax(dim=1)
        )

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
        alpha = weights[:, 0].unsqueeze(1)
        beta  = weights[:, 1].unsqueeze(1)
        gamma = weights[:, 2].unsqueeze(1)

        f_fused = (alpha * f_es) + (beta * f_ev) + (gamma * f_sv)
        logits = self.classifier(self.refinement(f_fused))
        probs = torch.softmax(logits, dim=1)
        return probs, weights, logits


# ------------------------------------------------------------------------------
# 2. SINGLETON MODEL HOLDER & GRAD-CAM ENGINE
# ------------------------------------------------------------------------------
CLASSES = sorted(['AMD', 'CNV', 'CSR', 'DME', 'DR', 'DRUSEN', 'MH', 'NORMAL'])

# Load model globally once
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
MODEL = None

MODEL_FILE_PATH = os.path.join(settings.BASE_DIR, 'model/best_tacf_net.pth')

def get_model():
    global MODEL
    if MODEL is None:
        MODEL = TACFNet(num_classes=8)
        if os.path.exists(MODEL_FILE_PATH):
            state_dict = torch.load(MODEL_FILE_PATH, map_location=DEVICE)
            MODEL.load_state_dict(state_dict)
        MODEL.to(DEVICE)
        MODEL.eval()
    return MODEL


def generate_gradcam_overlay(model, input_tensor, raw_image, target_class_idx):
    activations = []
    gradients = []

    def hook_act(module, input, output):
        activations.append(output)

    def hook_grad(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = model.branch_eff.features[-1]
    h1 = target_layer.register_forward_hook(hook_act)
    h2 = target_layer.register_full_backward_hook(hook_grad)

    model.zero_grad()
    _, _, logits = model(input_tensor)
    score = logits[0, target_class_idx]
    score.backward(retain_graph=False)

    h1.remove()
    h2.remove()

    if len(gradients) > 0 and len(activations) > 0:
        grad = gradients[0].cpu().data.numpy()[0]
        act = activations[0].cpu().data.numpy()[0]
        weights = np.mean(grad, axis=(1, 2))

        cam = np.zeros(act.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * act[i, :, :]

        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (raw_image.width, raw_image.height))
        cam = cam - np.min(cam)
        if np.max(cam) != 0:
            cam = cam / np.max(cam)

        raw_np = np.array(raw_image.convert('RGB'))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = np.uint8(0.6 * raw_np + 0.4 * heatmap)

        # Convert to Base64
        overlay_pil = Image.fromarray(overlay)
        buffered = io.BytesIO()
        overlay_pil.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    return None


# ------------------------------------------------------------------------------
# 3. DJANGO VIEW
# ------------------------------------------------------------------------------
def manuallivetrackers(request):
    context = {}

    if request.method == 'POST' and request.FILES.get('oct_image'):
        uploaded_file = request.FILES['oct_image']
        model = get_model()

        preprocess = T.Compose([
            T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        raw_image = Image.open(uploaded_file).convert('RGB')
        input_tensor = preprocess(raw_image).unsqueeze(0).to(DEVICE)
        input_tensor.requires_grad = True

        # Inference
        probs, weights, _ = model(input_tensor)
        probs_np = probs.detach().squeeze().cpu().numpy()
        weights_np = weights.detach().squeeze().cpu().numpy()

        pred_idx = int(np.argmax(probs_np))
        pred_class = CLASSES[pred_idx]
        confidence = float(probs_np[pred_idx] * 100)

        # Generate Explainable AI Grad-CAM Overlay
        gradcam_b64 = generate_gradcam_overlay(model, input_tensor, raw_image, pred_idx)

        # Encode Original Image
        uploaded_file.seek(0)
        orig_b64 = base64.b64encode(uploaded_file.read()).decode('utf-8')

        context = {
            'has_result': True,
            'diagnosis': pred_class,
            'confidence': round(confidence, 2),
            'orig_image': f"data:{uploaded_file.content_type};base64,{orig_b64}",
            'gradcam_image': f"data:image/jpeg;base64,{gradcam_b64}" if gradcam_b64 else None,
            'alpha_weight': round(float(weights_np[0] * 100), 2),
            'beta_weight': round(float(weights_np[1] * 100), 2),
            'gamma_weight': round(float(weights_np[2] * 100), 2),
            'probabilities': [
                {'name': cls_name, 'prob': round(float(probs_np[i] * 100), 2), 'is_match': cls_name == pred_class}
                for i, cls_name in enumerate(CLASSES)
            ]
        }

    return render(request, 'user/manuallivetrackers.html', context)