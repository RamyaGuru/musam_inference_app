# Changelog

## [1.0.0] - 2025-01-05

### Added
- Initial release of MicroSAM Holoscan Application
- Four custom Holoscan operators:
  - `ImageSourceOp`: Single image source with repeat capability
  - `RandomPromptGeneratorOp`: Dynamic query point generation
  - `MicroSAMOperator`: PyTorch-based SAM inference
  - `VisualizationOp`: Mask overlay and frame saving
- Holoscan native Tensor support for efficient data passing
- File-based visualization for remote/headless servers
- Command-line interface with multiple configuration options
- Automated setup script with conda environment configuration
- Comprehensive README documentation

### Technical Highlights
- **Holoscan Integration**: Built on NVIDIA Holoscan SDK v3.9.0
- **Efficient Data Passing**: Uses Holoscan Tensors with automatic numpy conversion
- **Zero-Copy Operations**: Minimized data copying between operators
- **GPU Acceleration**: CUDA-enabled inference with PyTorch 2.9.1
- **Conda-Forge Environment**: All dependencies from single channel to avoid conflicts

### Environment Setup
- Python 3.12 (matches Holoscan's system Python)
- Conda-forge packages only (prevents library conflicts)
- Automatic LD_LIBRARY_PATH configuration
- Mobile SAM integration for vit-tiny model support

### Performance
- Generates 100 frames (1040x1408) in ~10-15 seconds on NVIDIA GPU
- Each frame: ~2MB PNG with segmentation overlay
- Logging reduced to every 20 frames for cleaner output

### Known Issues
- `--count` parameter not yet connected to CountCondition (always generates 100 frames)
- HolovizOp visualization requires X11/display (file-based works on all systems)
- TensorRT backend not yet implemented (PyTorch only)

### Dependencies
```
holoscan==3.9.0 (system)
pytorch==2.9.1
micro_sam (latest from conda-forge)
mobile_sam (from GitHub)
opencv==4.12.0
pillow (latest)
cupy==13.6.0
```

### File Structure
```
musam_inference_app/
├── musam_segmentation.py       # Main application
├── setup_conda_environment.sh  # Automated setup script
├── create_video.sh             # Video generation helper
├── export_to_onnx.py          # ONNX export utility (encoder only)
├── README.md                   # Comprehensive documentation
├── CHANGELOG.md                # This file
├── .devcontainer/
│   └── devcontainer.json      # VS Code dev container config
├── data/
│   ├── images/                # Input images
│   │   └── im6.tif
│   └── vit_t.pt              # SAM checkpoint
└── output/                    # Generated frames (gitignored)
```

### Usage Example
```bash
# Run with default settings
./bin/micromamba run -n holosam python musam_segmentation.py

# Generate 50 frames with custom image
./bin/micromamba run -n holosam python musam_segmentation.py \
    --image data/images/custom.tif \
    --count 50

# Use different SAM model
./bin/micromamba run -n holosam python musam_segmentation.py \
    --model-type vit_b \
    --checkpoint data/vit_b.pt
```

### Future Roadmap
- [ ] Connect `--count` parameter to CountCondition
- [ ] TensorRT backend for 2-3x faster inference
- [ ] Video stream input support (RTSP, file, camera)
- [ ] Interactive prompt selection (mouse/keyboard)
- [ ] Multi-object tracking across frames
- [ ] ONNX export for full pipeline
- [ ] Web-based visualization interface
- [ ] Docker image for easier deployment

### Credits
- NVIDIA Holoscan SDK team
- Meta AI Research (Segment Anything)
- Constantin Pape (Micro SAM)
- Chaoning Zhang (Mobile SAM)

