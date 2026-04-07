import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import sys

# ─────────────────────────────
# CONFIG
# ─────────────────────────────
CHECKPOINT_PATH = r"C:\Users\Hp\Downloads\checkpoint_epoch_20.pth"
INPUT_IMAGE = r"A:\S6\CV\Style_Transfer\deep_learning\Human1.jpg"        # your photo
OUTPUT_IMAGE = "output_monet.png"
DEVICE = torch.device("cpu")     # CPU inference

# ─────────────────────────────
# Residual Block
# ─────────────────────────────
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels)
        )

    def forward(self, x):
        return x + self.block(x)

# ─────────────────────────────
# Generator (same as training)
# ─────────────────────────────
class Generator(nn.Module):
    def __init__(self, in_channels=3, num_residual=9):
        super().__init__()

        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, 64, 7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.ReLU(inplace=True),
        ]

        for _ in range(num_residual):
            model.append(ResidualBlock(256))

        model += [
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ReflectionPad2d(3),
            nn.Conv2d(64, 3, 7),
            nn.Tanh()
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)

# ─────────────────────────────
# Load Generator
# ─────────────────────────────
print("Loading model...")
netG = Generator().to(DEVICE)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
netG.load_state_dict(checkpoint["G_AB"])  # Photo -> Monet
netG.eval()

print("Model loaded successfully!")

# ─────────────────────────────
# Image Transform
# ─────────────────────────────
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

# ─────────────────────────────
# Load Input Image
# ─────────────────────────────
print("Processing image...")
image = Image.open(INPUT_IMAGE).convert("RGB")
image_tensor = transform(image).unsqueeze(0).to(DEVICE)

# ─────────────────────────────
# Generate Output
# ─────────────────────────────
with torch.no_grad():
    fake = netG(image_tensor)

fake = fake.squeeze(0).cpu()
fake = fake * 0.5 + 0.5  # denormalize

output_img = transforms.ToPILImage()(fake)
output_img.save(OUTPUT_IMAGE)

print(f"Done! Output saved as {OUTPUT_IMAGE}")