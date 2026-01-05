# MicroSAM Holoscan Application

A real-time segmentation application using Micro SAM (Segment Anything Model) with NVIDIA Holoscan SDK.

## Features

- **Real-time Segmentation**: Interactive segmentation with moving query points
- **Holoscan Integration**: Built on NVIDIA Holoscan SDK for efficient data streaming
- **Efficient Data Passing**: Uses Holoscan native Tensors for zero-copy operations
- **Visualization**: Saves segmentation overlays as PNG frames
- **Remote-Friendly**: File-based output for headless/remote servers

## Architecture

The application consists of four Holoscan operators:

1. **ImageSourceOp**: Loads and emits a single image repeatedly
2. **RandomPromptGeneratorOp**: Generates and moves a query point randomly (50px steps)
3. **MicroSAMOperator**: Performs SAM inference using PyTorch
4. **VisualizationOp**: Overlays masks on images and saves frames

```
ImageSourceOp ──┬──> MicroSAMOperator ──> VisualizationOp
                │                             ↑
RandomPromptOp ─┴─────────────────────────────┘
```

## Requirements

- NVIDIA GPU with CUDA support
- Docker with NVIDIA Container Runtime
- VS Code with Dev Containers extension (optional)

## Setup

### Option 1: Using the Setup Script (Recommended)

```bash
cd /workspaces/musam_inference_app
bash setup_conda_environment.sh
```

This will:
- Install micromamba (if not present)
- Create a `holosam` conda environment with Python 3.12
- Install PyTorch, micro-sam, OpenCV, Pillow, and cupy from conda-forge
- Configure Holoscan integration
- Set up automatic LD_LIBRARY_PATH configuration

### Option 2: Manual Setup

```bash
# Install dependencies
./bin/micromamba create -n holosam \
    python=3.12 \
    pytorch torchvision \
    micro_sam opencv pillow cupy \
    -c conda-forge -y

# Install mobile_sam for vit_t model
./bin/micromamba run -n holosam pip install \
    git+https://github.com/ChaoningZhang/MobileSAM.git

# Configure Holoscan path
SITE_PACKAGES=$(./bin/micromamba run -n holosam python -c "import site; print(site.getsitepackages()[0])")
cat > "$SITE_PACKAGES/sitecustomize.py" << 'EOF'
import sys
import os
holoscan_path = "/opt/nvidia/holoscan/python/lib"
if os.path.exists(holoscan_path) and holoscan_path not in sys.path:
    sys.path.insert(0, holoscan_path)
EOF

# Configure LD_LIBRARY_PATH activation
mkdir -p /root/.local/share/mamba/envs/holosam/etc/conda/activate.d
cat > /root/.local/share/mamba/envs/holosam/etc/conda/activate.d/env_vars.sh << 'EOF'
#!/bin/bash
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"
EOF
chmod +x /root/.local/share/mamba/envs/holosam/etc/conda/activate.d/env_vars.sh
```

## Usage

### Basic Usage

```bash
cd /workspaces/musam_inference_app
./bin/micromamba run -n holosam python musam_segmentation.py
```

This will:
- Load `data/images/im6.tif`
- Generate 100 frames with random moving query points
- Save frames to `output/` directory

### Command-Line Options

```bash
# Specify custom image
./bin/micromamba run -n holosam python musam_segmentation.py \
    --image path/to/image.tif

# Use different SAM model
./bin/micromamba run -n holosam python musam_segmentation.py \
    --model-type vit_b \
    --checkpoint data/vit_b.pt

# Generate fewer frames
./bin/micromamba run -n holosam python musam_segmentation.py \
    --count 50

# Custom output directory
./bin/micromamba run -n holosam python musam_segmentation.py \
    --output-dir my_output

# Disable frame saving
./bin/micromamba run -n holosam python musam_segmentation.py \
    --no-save

# Enable HolovizOp (requires X11/display)
./bin/micromamba run -n holosam python musam_segmentation.py \
    --use-holoviz
```

### Creating Videos

After generating frames, create a video using ffmpeg:

```bash
cd output
ffmpeg -framerate 10 -i frame_%04d.png \
    -c:v libx264 -pix_fmt yuv420p output.mp4
```

## Data Requirements

### Input Image

Place your input image in `data/images/`. Supported formats:
- TIFF (`.tif`, `.tiff`)
- PNG (`.png`)
- JPEG (`.jpg`, `.jpeg`)

### SAM Model Checkpoints

Download Micro SAM checkpoints:

```bash
# VIT-Tiny (fastest, requires mobile_sam)
wget https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt \
    -O data/vit_t.pt

# VIT-Base
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth \
    -O data/vit_b.pt
```

## Viewing Results Remotely

Since the application runs in a Docker container, here are options for viewing output:

### Option 1: Copy Frames Locally (Recommended)

```bash
# From your local machine
scp -r user@remote:/workspaces/musam_inference_app/output ./local_output
```

### Option 2: View in Jupyter Notebook

```python
import matplotlib.pyplot as plt
from PIL import Image

img = Image.open('output/frame_0050.png')
plt.imshow(img)
plt.axis('off')
plt.show()
```

### Option 3: Create Video on Server

```bash
cd /workspaces/musam_inference_app/output
ffmpeg -framerate 10 -i frame_%04d.png -c:v libx264 output.mp4
# Then download output.mp4
```

## Architecture Details

### Holoscan Tensor Passing

The application uses Holoscan's native Tensor objects for efficient data passing:

1. **Emit**: Operators emit numpy arrays
2. **Holoscan**: Automatically wraps as `holoscan.core._core.Tensor`
3. **Receive**: Operators receive Tensor objects
4. **Convert**: Use `.numpy()` to extract numpy arrays

This enables zero-copy data passing between operators when possible.

### Prompt Format

Prompts are passed as a dictionary:
```python
{
    "coords": np.array([[[x, y]]], dtype=np.float32),  # Shape: (1, 1, 2)
    "labels": np.array([[1]], dtype=np.int32)          # 1 = foreground
}
```

### Segmentation Output

- **3 masks per frame**: SAM generates multiple mask proposals
- **Best mask**: Visualization uses the first (highest confidence) mask
- **Resolution**: Masks are 1040 x 1408 (full image resolution)

## Troubleshooting

### Library Conflicts

If you see `libmkl` or `libjpeg` errors:
```bash
# Rebuild environment from scratch
./bin/micromamba env remove -n holosam -y
bash setup_conda_environment.sh
```

### CUDA Errors

Ensure GPU is accessible:
```bash
nvidia-smi
./bin/micromamba run -n holosam python -c "import torch; print(torch.cuda.is_available())"
```

### Import Errors

Verify all dependencies:
```bash
./bin/micromamba run -n holosam python << 'EOF'
import holoscan
import torch
from micro_sam.util import get_sam_model
import cv2
from PIL import Image
import cupy
print("✓ All imports successful!")
EOF
```

## Performance

On NVIDIA GPU (e.g., RTX 3090):
- **VIT-Tiny**: ~10-15 FPS
- **VIT-Base**: ~5-8 FPS
- **Frame size**: ~2MB per PNG frame

## Key Dependencies

- **Holoscan SDK v3.9.0**: Streaming data processing framework
- **PyTorch 2.9.1**: Deep learning backend
- **Micro SAM**: Lightweight Segment Anything Model
- **Mobile SAM**: VIT-Tiny model support
- **OpenCV**: Image processing and visualization
- **CuPy**: GPU array operations

## Known Limitations

1. **Single image**: Currently processes one image repeatedly
2. **No TensorRT**: Uses PyTorch backend (TensorRT export coming soon)
3. **Fixed step size**: Query point moves 50px per frame
4. **No interactive prompts**: Query points are randomly generated

## Future Improvements

- [ ] TensorRT backend for faster inference
- [ ] Video stream input support
- [ ] Interactive prompt selection (mouse/keyboard)
- [ ] Multi-object tracking
- [ ] Real-time visualization with HolovizOp
- [ ] ONNX export for deployment

## License

This project uses components from:
- Holoscan SDK (Apache 2.0)
- Segment Anything Model (Apache 2.0)
- Micro SAM (MIT)

## References

- [NVIDIA Holoscan](https://developer.nvidia.com/holoscan-sdk)
- [Segment Anything (SAM)](https://segment-anything.com/)
- [Micro SAM](https://github.com/computational-cell-analytics/micro-sam)
- [Mobile SAM](https://github.com/ChaoningZhang/MobileSAM)

