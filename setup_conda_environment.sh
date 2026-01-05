#!/bin/bash
# Setup script for Holoscan + MicroSAM with Micromamba
# Uses conda-forge only to avoid library conflicts

set -e

echo "=========================================="
echo "Setting up MicroSAM + Holoscan Environment"
echo "=========================================="

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Check if micromamba exists
if [ ! -f "$SCRIPT_DIR/bin/micromamba" ]; then
    echo "Installing Micromamba..."
    mkdir -p "$SCRIPT_DIR/bin"
    cd "$SCRIPT_DIR/bin"
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba
    cd "$SCRIPT_DIR"
    echo "✓ Micromamba installed to $SCRIPT_DIR/bin/micromamba"
fi

MICROMAMBA="$SCRIPT_DIR/bin/micromamba"

# Remove existing environment if present
echo ""
echo "Setting up 'holosam' environment..."
if $MICROMAMBA env list | grep -q "holosam"; then
    echo "Removing existing holosam environment..."
    $MICROMAMBA env remove -n holosam -y
fi

# Create environment with Python 3.12 (to match Holoscan's Python version)
# Install ALL packages from conda-forge to avoid library conflicts
echo ""
echo "Creating environment with conda-forge packages..."
echo "This may take a few minutes..."
$MICROMAMBA create -n holosam \
    python=3.12 \
    pytorch \
    torchvision \
    micro_sam \
    opencv \
    pillow \
    cupy \
    -c conda-forge -y

echo ""
echo "Installing mobile_sam for vit-tiny model support..."
$MICROMAMBA run -n holosam pip install git+https://github.com/ChaoningZhang/MobileSAM.git

echo ""
echo "Configuring Python path for Holoscan..."
SITE_PACKAGES=$($MICROMAMBA run -n holosam python -c "import site; print(site.getsitepackages()[0])")
mkdir -p "$SITE_PACKAGES"
cat > "$SITE_PACKAGES/sitecustomize.py" << 'EOF'
import sys
import os

# Add Holoscan to Python path
holoscan_path = "/opt/nvidia/holoscan/python/lib"
if os.path.exists(holoscan_path) and holoscan_path not in sys.path:
    sys.path.insert(0, holoscan_path)
EOF

echo ""
echo "Configuring LD_LIBRARY_PATH activation script..."
ENV_DIR="$HOME/.local/share/mamba/envs/holosam"
mkdir -p "$ENV_DIR/etc/conda/activate.d"
cat > "$ENV_DIR/etc/conda/activate.d/env_vars.sh" << 'EOF'
#!/bin/bash
# Prepend conda lib directory to LD_LIBRARY_PATH
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"
EOF
chmod +x "$ENV_DIR/etc/conda/activate.d/env_vars.sh"
echo "✓ LD_LIBRARY_PATH will be set automatically on activation"

echo ""
echo "=========================================="
echo "Verifying installation..."
echo "=========================================="

# Test imports
$MICROMAMBA run -n holosam python << 'PYEOF'
import sys
print(f"Python: {sys.version.split()[0]}")
print()

try:
    import holoscan
    print(f"✓ Holoscan: v{holoscan.__version__}")
except Exception as e:
    print(f"✗ Holoscan: {e}")
    sys.exit(1)

try:
    import torch
    cuda_available = torch.cuda.is_available()
    print(f"✓ PyTorch: v{torch.__version__} (CUDA: {cuda_available})")
    if not cuda_available:
        print("  ⚠️  Warning: CUDA not available, inference will be slow")
except Exception as e:
    print(f"✗ PyTorch: {e}")
    sys.exit(1)

try:
    from micro_sam.util import get_sam_model
    print(f"✓ micro-sam: installed")
except Exception as e:
    print(f"✗ micro-sam: {e}")
    sys.exit(1)

try:
    import mobile_sam
    print(f"✓ mobile-sam: installed (for vit-tiny)")
except Exception as e:
    print(f"✗ mobile-sam: {e}")
    sys.exit(1)

try:
    import cv2
    print(f"✓ OpenCV: v{cv2.__version__}")
except Exception as e:
    print(f"✗ OpenCV: {e}")
    sys.exit(1)

try:
    from PIL import Image
    print(f"✓ PIL: installed")
except Exception as e:
    print(f"✗ PIL: {e}")
    sys.exit(1)

try:
    import cupy
    print(f"✓ CuPy: v{cupy.__version__}")
except Exception as e:
    print(f"✗ CuPy: {e}")
    sys.exit(1)
PYEOF

if [ $? -ne 0 ]; then
    echo ""
    echo "✗ Installation verification failed!"
    echo "Please check the errors above and re-run the script."
    exit 1
fi

echo ""
echo "=========================================="
echo "✅ Setup Complete!"
echo "=========================================="
echo ""
echo "Environment: holosam (Python 3.12)"
echo "Location: $HOME/.local/share/mamba/envs/holosam"
echo ""
echo "Run the MicroSAM application:"
echo "  cd $SCRIPT_DIR"
echo "  ./bin/micromamba run -n holosam python musam_segmentation.py"
echo ""
echo "Command-line options:"
echo "  --image PATH         Input image (default: data/images/im6.tif)"
echo "  --checkpoint PATH    SAM checkpoint (default: data/vit_t.pt)"
echo "  --model-type TYPE    Model type: vit_t, vit_b, vit_l, vit_h"
echo "  --count N            Number of frames (default: 100)"
echo "  --output-dir DIR     Output directory (default: output)"
echo "  --no-save            Don't save frames to disk"
echo "  --use-holoviz        Use HolovizOp for real-time display"
echo ""
echo "Example:"
echo "  ./bin/micromamba run -n holosam python musam_segmentation.py --count 50"
echo ""
echo "View README.md for complete documentation."
echo ""


