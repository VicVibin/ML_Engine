import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import math
import os
import glob
import argparse

class timing:
    def __init__(self, name="operation"):
        self.name = name
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event   = torch.cuda.Event(enable_timing=True)

    def start(self):
        torch.cuda.synchronize()
        self.start_event.record()

    def end(self):
        self.end_event.record()
        torch.cuda.synchronize()
        elapsed_ms  = self.start_event.elapsed_time(self.end_event)
        elapsed_sec = elapsed_ms / 1000.0
        print(f"{self.name}: {elapsed_sec:.6f} seconds")
        return elapsed_sec



class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, t_embed_dim):
        super().__init__()
        if t_embed_dim < 4 or t_embed_dim % 2:
            raise ValueError(f"t_embed_dim must be an even number >= 4, got {t_embed_dim}")
        self.t_embed_dim = t_embed_dim

    def forward(self, t):
        device   = t.device
        half_dim = self.t_embed_dim // 2
        emb      = math.log(10000) / (half_dim - 1)
        emb      = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb      = t[:, None] * emb[None, :]
        emb      = torch.cat((emb.cos(), emb.sin()), dim=-1)
        return emb


class TimeMLPBlock(nn.Module):
    def __init__(self, t_embed_dim, t_hidden):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(t_embed_dim, t_hidden),
            nn.SiLU(),
            nn.Linear(t_hidden, t_hidden)
        )

    def forward(self, t_emb):
        return self.time_mlp(t_emb)


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, t_hidden, stride=1):
        super().__init__()
        self.conv1     = nn.Conv2d(in_channels,  out_channels, 3, stride=stride, padding=1)
        self.bn1       = nn.GroupNorm(8, out_channels)
        self.conv2     = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2       = nn.GroupNorm(8, out_channels)
        self.time_mlp  = nn.Linear(t_hidden, out_channels)
        self.skip      = nn.Conv2d(in_channels, out_channels, 1, stride=stride) \
                         if in_channels != out_channels or stride != 1 else nn.Identity()

    def forward(self, x, t_emb):
        h    = F.silu(self.bn1(self.conv1(x)))
        time = self.time_mlp(t_emb)
        h    = h + time[:, :, None, None]
        h    = self.bn2(self.conv2(h))
        return F.silu(h + self.skip(x))

class VelocityUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, init_depth=64, t_node=128):
        super().__init__()

        self.t_embed_dim = t_node
        self.t_hidden    = t_node // 2

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.t_embed_dim),
            TimeMLPBlock(self.t_embed_dim, self.t_hidden)
        )

        # Encoder
        self.enc1 = ResidualConvBlock(in_channels,      init_depth,     self.t_hidden)
        self.enc2 = ResidualConvBlock(init_depth,       init_depth * 2, self.t_hidden, stride=2)
        self.enc3 = ResidualConvBlock(init_depth * 2,   init_depth * 4, self.t_hidden, stride=2)
        self.enc4 = ResidualConvBlock(init_depth * 4,   init_depth * 8, self.t_hidden, stride=2)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            ResidualConvBlock(init_depth * 8, init_depth * 8, self.t_hidden),
            ResidualConvBlock(init_depth * 8, init_depth * 8, self.t_hidden)
        )

        # Decoder
        self.up1  = nn.ConvTranspose2d(init_depth * 8, init_depth * 8, 2, stride=2)
        self.dec1 = ResidualConvBlock(init_depth * 8 + init_depth * 4, init_depth * 4, self.t_hidden)

        self.up2  = nn.ConvTranspose2d(init_depth * 4, init_depth * 4, 2, stride=2)
        self.dec2 = ResidualConvBlock(init_depth * 4 + init_depth * 2, init_depth * 2, self.t_hidden)

        self.up3  = nn.ConvTranspose2d(init_depth * 2, init_depth * 2, 2, stride=2)
        self.dec3 = ResidualConvBlock(init_depth * 2 + init_depth,     init_depth,     self.t_hidden)

        self.out  = nn.Conv2d(init_depth, out_channels, 1)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        e1 = self.enc1(x, t_emb)
        e2 = self.enc2(e1, t_emb)
        e3 = self.enc3(e2, t_emb)
        e4 = self.enc4(e3, t_emb)

        b = e4
        for layer in self.bottleneck:
            b = layer(b, t_emb)

        d1 = self.up1(b)
        d1 = torch.cat([d1, e3], dim=1)
        d1 = self.dec1(d1, t_emb)

        d2 = self.up2(d1)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2, t_emb)

        d3 = self.up3(d2)
        d3 = torch.cat([d3, e1], dim=1)
        d3 = self.dec3(d3, t_emb)

        return self.out(d3)

class FlowMatchingModel:
    """
    Implements Optimal-Transport Conditional Flow Matching (OT-CFM).

    Core idea
    ─────────
    We want to learn a vector field  v_θ(x_t, t)  that transports
    samples from a simple prior  x_0 ~ N(0,I)  to the data distribution
    x_1 ~ p_data.

    Linear interpolant (OT path):
        x_t = (1 − t) · x_0  +  t · x_1        t ∈ [0, 1]

    Target velocity (constant along each path):
        u_t = x_1 − x_0

    Training objective  (MSE on the velocity):
        L = E_{t, x_0, x_1} [ ‖ v_θ(x_t, t) − u_t ‖² ]

    Sampling  (Euler integration of the ODE):
        x_{t + Δt} = x_t + Δt · v_θ(x_t, t)
        Starting from x_0 ~ N(0,I), integrate from t=0 to t=1.

    Compared with DDPM:
        • No Markov chain — the path is a straight line (OT).
        • Fewer NFE needed at inference (can use as few as 10–50 steps).
        • No hand-crafted noise schedule; t is just uniform [0,1].
        • t is passed as a *continuous* float in [0,1], scaled to the
          integer range [0, t_scale] so the sinusoidal embedding still works.
    """

    def __init__(self, model, t_scale=1000, sigma_min=1e-4, device='cuda'):
        """
        Args:
            model     : VelocityUNet instance
            t_scale   : multiplier so t ∈ [0,1] maps to [0, t_scale] for the
                        sinusoidal time embedding (matches diffusion convention)
            sigma_min : small noise added around the interpolant for stability
            device    : 'cuda' or 'cpu'
        """
        self.model     = model
        self.t_scale   = t_scale
        self.sigma_min = sigma_min
        self.device    = device

    # ── training ──────────────────────────────────────────────────────
    def compute_loss(self, x1):
        """
        x1 : (B, C, H, W) real images in [-1, 1]
        Returns scalar MSE loss.
        """
        B = x1.shape[0]

        # 1. Sample noise  x0 ~ N(0, I)
        x0 = torch.randn_like(x1)

        # 2. Sample t ~ Uniform(0, 1)
        t  = torch.rand(B, device=self.device)           # (B,)

        # 3. Build interpolant  x_t = (1-t)*x0 + t*x1  (+ tiny Gaussian)
        t4 = t[:, None, None, None]                       # broadcast to (B,1,1,1)
        mu_t = (1.0 - t4) * x0 + t4 * x1
        xt   = mu_t + self.sigma_min * torch.randn_like(x0)

        # 4. Target velocity  u_t = x1 - x0
        ut = x1 - x0                                      # (B, C, H, W)

        # 5. Predict velocity; scale t to embedding range
        t_int  = (t * self.t_scale).long().clamp(0, self.t_scale - 1)
        vt_hat = self.model(xt, t_int)                    # (B, C, H, W)

        # 6. MSE loss
        return F.mse_loss(vt_hat, ut)

    # ── sampling (Euler ODE solver) ────────────────────────────────────
    @torch.no_grad()
    def sample(self, img_shape, num_steps=100, device='cuda', on_step=None):
        """
        Integrate the ODE  dx/dt = v_θ(x, t)  from t=0 to t=1.

        Args:
            img_shape  : (C, H, W)
            num_steps  : number of Euler steps (50–200 is usually enough)
            on_step    : optional callback (i, x) after each Euler step
        Returns:
            x : (1, C, H, W) tensor in [-1, 1]
        """
        self.model.eval()
        x  = torch.randn(1, *img_shape, device=device)
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t_val = i / num_steps                                    # scalar in [0, 1)
            t_int = torch.tensor(
                [int(t_val * self.t_scale)], device=device, dtype=torch.long
            ).clamp(0, self.t_scale - 1)
            v = self.model(x, t_int)
            x = x + dt * v
            if on_step is not None:
                on_step(i, x)

        return x


# ─────────────────────────────────────────────
#  Image loading  (unchanged from diffusion)
# ─────────────────────────────────────────────
def Bi2Tensor(folder_name, num_images, img_row_rescale, img_col_rescale):
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
    image_files = sorted(path for path in glob.glob(os.path.join(folder_name, '*'))
                         if path.lower().endswith(image_extensions))

    if len(image_files) == 0:
        raise ValueError(f"No images found in folder: {folder_name}")
    if num_images is not None:
        image_files = image_files[:num_images]

    print(f"Loading {len(image_files)} images from {folder_name}")
    print(f"Resizing to: {img_row_rescale}x{img_col_rescale}")

    transform = transforms.Compose([
        transforms.Resize((img_row_rescale, img_col_rescale)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    tensors = []
    for img_path in image_files:
        try:
            img    = Image.open(img_path).convert('RGB')
            tensor = transform(img)
            tensors.append(tensor)
        except Exception as e:
            print(f"Error loading {img_path}: {e}")

    if len(tensors) == 0:
        raise ValueError("No images could be loaded successfully")

    image_tensor = torch.stack(tensors)
    print(f"Created tensor of shape: {image_tensor.shape}")
    return image_tensor


def i2Tensor(filepath, img_row_rescale, img_col_rescale):
    img = Image.open(filepath).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((img_row_rescale, img_col_rescale)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    return transform(img).unsqueeze(0)


class ImageFolderDataset(Dataset):
    def __init__(self, image_tensor):
        self.images = image_tensor

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx]


# ─────────────────────────────────────────────
#  Training loop
# ─────────────────────────────────────────────
def train_flow_matching(model, flow, dataloader, epochs, lr, device='cuda', save_path='fm_model.pth'):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()

    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_idx, images in enumerate(dataloader):
            images = images.to(device)

            loss = flow.compute_loss(images)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}/{epochs} | Loss: {epoch_loss / len(dataloader):.6f}")
        if epoch % 100 == 0:
            torch.save(model.state_dict(), save_path)

    return None


# ─────────────────────────────────────────────
#  Sampling & visualisation
# ─────────────────────────────────────────────
@torch.no_grad()
def sample_flow(model, flow, img_shape, num_steps=100, device='cuda',
                save_path='flow_sampling_process.png'):
    """
    Run the ODE from t=0 (noise) to t=1 (image) and save intermediate states.
    """
    # Evenly-spaced steps to visualise
    vis_steps   = [0, num_steps // 4, num_steps // 2, 3 * num_steps // 4, num_steps - 1]
    saved_images = []

    print("\nGenerating sample via flow matching ODE...")

    def keep(i, x):
        if i in vis_steps:
            saved_images.append((i + 1, x.clone()))
            print(f"  ODE step {i + 1}/{num_steps}  (t={(i + 1) / num_steps:.2f})")

    x = flow.sample(img_shape, num_steps=num_steps, device=device, on_step=keep)

    def denormalize(img):
        return torch.clamp((img + 1) / 2, 0, 1)

    # Grid visualisation
    fig, axes = plt.subplots(1, len(saved_images), figsize=(15, 3))
    if len(saved_images) == 1:
        axes = [axes]

    for idx, (step, img) in enumerate(saved_images):
        img_np = denormalize(img[0]).cpu().permute(1, 2, 0).numpy()
        axes[idx].imshow(img_np)
        axes[idx].set_title(f't={step/num_steps:.2f}')
        axes[idx].axis('off')

    plt.suptitle('Flow Matching: Noise → Image (t = 0 → 1)', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nTrajectory saved to: {save_path}")
    plt.close()

    # Final image
    final_img = denormalize(x[0]).cpu().permute(1, 2, 0).numpy()
    plt.figure(figsize=(4, 4))
    plt.imshow(final_img)
    plt.title('Final Generated Image (Flow Matching)')
    plt.axis('off')
    plt.savefig('fm_final_sample.png', dpi=150, bbox_inches='tight')
    print("Final sample saved to: fm_final_sample.png")
    plt.close()

    return final_img


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description='Flow matching on a folder of images')
    parser.add_argument('--images', default='../KPOP', help='folder of training images')
    parser.add_argument('--model', default='fm_model.pth', help='checkpoint path')
    parser.add_argument('--num-images', type=int, default=25)
    parser.add_argument('--batch', type=int, default=25)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--steps', type=int, default=100, help='Euler steps at inference')
    parser.add_argument('--resume', action='store_true', help='continue from --model')
    parser.add_argument('--sample-only', action='store_true', help='load --model and sample')
    return parser.parse_args()


def main():
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # ── Hyperparameters  (match your diffusion setup) ──
    init_depth     = 128
    t_node         = 512
    img_row_rescale = 32
    img_col_rescale = 32
    num_images     = args.num_images
    ode_steps      = args.steps        # Euler steps at inference (10–200; more = sharper)

    print(f"\nFlow Matching Configuration:")
    print(f"  init_depth  : {init_depth}")
    print(f"  t_node      : {t_node}")
    print(f"  t_embed_dim : {t_node}")
    print(f"  t_hidden    : {t_node // 2}")
    print(f"  ODE steps   : {ode_steps}")
    print(f"  Interpolant : Linear OT  (x_t = (1-t)·x0 + t·x1)")

    if not args.sample_only:
        nodeTensor = Bi2Tensor(
            args.images,
            num_images, img_row_rescale, img_col_rescale
        )

        model  = VelocityUNet(in_channels=3, out_channels=3,
                              init_depth=init_depth, t_node=t_node).to(device)
        if args.resume:
            model.load_state_dict(torch.load(args.model, map_location=device))

        flow   = FlowMatchingModel(model, t_scale=1000, sigma_min=1e-4, device=device)

        total_params = sum(p.numel() for p in model.parameters())
        print(f"\nTotal parameters: {total_params:,}")

        dataset    = ImageFolderDataset(nodeTensor)
        dataloader = DataLoader(dataset, batch_size=args.batch, shuffle=True)

        train_flow_matching(model, flow, dataloader, epochs=args.epochs, lr=1e-3, device=device, save_path=args.model)

        torch.save(model.state_dict(), args.model)
        sample_flow(model, flow,
                    img_shape=(3, img_row_rescale, img_col_rescale),
                    num_steps=ode_steps, device=device,
                    save_path='fm_trajectory.png')

    else:
        model = VelocityUNet(in_channels=3, out_channels=3,
                             init_depth=init_depth, t_node=t_node).to(device)
        model.load_state_dict(torch.load(args.model, map_location=device))
        flow  = FlowMatchingModel(model, t_scale=1000, sigma_min=1e-4, device=device)
        print("\nPre-trained flow model loaded.")
        print("\n" + "=" * 60)
        print("Generating Sample via ODE Integration")
        print("=" * 60)
        sample_flow(model, flow,
                    img_shape=(3, img_row_rescale, img_col_rescale),
                    num_steps=ode_steps, device=device,
                    save_path='fm_trajectory.png')


if __name__ == '__main__':
    main()
