#!/bin/bash
# Create video from generated frames

OUTPUT_DIR="${1:-output}"
OUTPUT_FILE="${2:-microsam_demo.mp4}"
FRAMERATE="${3:-10}"

if [ ! -d "$OUTPUT_DIR" ]; then
    echo "Error: Directory $OUTPUT_DIR not found"
    exit 1
fi

if ! command -v ffmpeg &> /dev/null; then
    echo "Error: ffmpeg not found. Please install:"
    echo "  apt update && apt install -y ffmpeg"
    exit 1
fi

echo "Creating video from frames in $OUTPUT_DIR..."
echo "Output: $OUTPUT_DIR/$OUTPUT_FILE"
echo "Framerate: $FRAMERATE fps"

cd "$OUTPUT_DIR"
ffmpeg -framerate "$FRAMERATE" -i frame_%04d.png \
    -c:v libx264 -pix_fmt yuv420p -y "$OUTPUT_FILE"

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Video created successfully: $OUTPUT_DIR/$OUTPUT_FILE"
    ls -lh "$OUTPUT_FILE"
else
    echo "✗ Failed to create video"
    exit 1
fi

