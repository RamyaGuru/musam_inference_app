# Quick Start Guide

Get the MicroSAM Holoscan application running in 5 minutes!

## Prerequisites

- Docker with NVIDIA runtime
- NVIDIA GPU with CUDA support
- Dev container already running (you're reading this!)

## Step 1: Run Setup (One-Time)

```bash
cd /workspaces/musam_inference_app
bash setup_conda_environment.sh
```

This takes ~5-10 minutes and installs:
- Python 3.12 environment
- PyTorch with CUDA
- Micro SAM
- All dependencies

## Step 2: Download SAM Model

```bash
# VIT-Tiny (fastest, ~40MB)
wget https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt \
    -O data/vit_t.pt
```

## Step 3: Run the Application

```bash
./bin/micromamba run -n holosam python musam_segmentation.py
```

That's it! The application will:
- Load your image (`data/images/im6.tif`)
- Generate 100 frames with moving segmentation
- Save to `output/` directory

## View Results

### Option 1: Copy to Local Machine

```bash
# From your local machine
scp -r user@remote:/workspaces/musam_inference_app/output ./musam_output
```

### Option 2: View One Frame

```bash
./bin/micromamba run -n holosam python << 'EOF'
from PIL import Image
import matplotlib.pyplot as plt

img = Image.open('output/frame_0050.png')
plt.figure(figsize=(12, 8))
plt.imshow(img)
plt.axis('off')
plt.title('MicroSAM Segmentation - Frame 50')
plt.tight_layout()
plt.savefig('sample_frame.png', dpi=150, bbox_inches='tight')
print("✓ Saved sample_frame.png")
EOF
```

## Customize Your Run

```bash
# Fewer frames (faster)
./bin/micromamba run -n holosam python musam_segmentation.py --count 20

# Different image
./bin/micromamba run -n holosam python musam_segmentation.py \
    --image path/to/your/image.tif

# Help
./bin/micromamba run -n holosam python musam_segmentation.py --help
```

## Troubleshooting

### "Command not found: micromamba"
```bash
# Run setup script first
bash setup_conda_environment.sh
```

### "CUDA not available"
```bash
# Check GPU
nvidia-smi

# Verify PyTorch can see GPU
./bin/micromamba run -n holosam python -c "import torch; print(torch.cuda.is_available())"
```

### "No module named 'holoscan'"
```bash
# Verify sitecustomize.py exists
ls -la /root/.local/share/mamba/envs/holosam/lib/python3.12/site-packages/sitecustomize.py

# Re-run setup if missing
bash setup_conda_environment.sh
```

### Library errors (libmkl, libjpeg)
```bash
# Rebuild environment
./bin/micromamba env remove -n holosam -y
bash setup_conda_environment.sh
```

## Next Steps

- Read [README.md](README.md) for full documentation
- Try different SAM models (vit_b, vit_l)
- Modify prompt generation in `RandomPromptGeneratorOp`
- Add your own operators to the pipeline

## Performance Tips

- **VIT-Tiny**: Fastest, good quality (~10-15 FPS)
- **VIT-Base**: Better quality, slower (~5-8 FPS)
- **Reduce frames**: Use `--count 20` for quick tests
- **Monitor GPU**: Run `nvidia-smi` in another terminal

## Common Use Cases

### 1. Quick Test (20 frames)
```bash
./bin/micromamba run -n holosam python musam_segmentation.py --count 20
```

### 2. High Quality (VIT-Base)
```bash
# Download vit_b checkpoint first
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth \
    -O data/vit_b.pt

./bin/micromamba run -n holosam python musam_segmentation.py \
    --model-type vit_b \
    --checkpoint data/vit_b.pt
```

### 3. Custom Image
```bash
# Copy your image to data/images/
cp ~/my_image.tif data/images/

./bin/micromamba run -n holosam python musam_segmentation.py \
    --image data/images/my_image.tif
```

## Questions?

- Check [README.md](README.md) for detailed documentation
- Check [CHANGELOG.md](CHANGELOG.md) for version history
- Report issues to your project maintainer

---

**Tip**: Bookmark this file for quick reference when setting up new environments!

