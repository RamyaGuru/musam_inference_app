"""
Export PyTorch models to ONNX format for TensorRT optimization
"""

import torch
from micro_sam.util import get_sam_model

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def export_encoder(checkpoint_path, output_path, model_type="vit_t"):
    """Export SAM image encoder to ONNX"""
    logger.info(f"Starting ONNX export for {model_type}")
    logger.info(f"Checkpoint: {checkpoint_path}")
    logger.info(f"Output: {output_path}")
    
    logger.info("Loading SAM model...")
    predictor = get_sam_model(model_type=model_type, checkpoint_path=checkpoint_path)
    model = predictor.model.image_encoder
    model.eval()
    model.cpu()
    logger.info("Model loaded and moved to CPU")
    
    logger.info("Creating dummy input (1, 3, 1024, 1024)")
    dummy_input = torch.randn(1, 3, 1024, 1024)
    
    logger.info("Exporting to ONNX format...")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["image"],
        output_names=["image_embeddings"],
        opset_version=17
    )
    logger.info(f"Export complete! Saved to {output_path}")


if __name__ == "__main__":
    export_encoder(
        checkpoint_path="data/vit_t.pt",
        output_path="data/vit_t_encoder.onnx"
    )
    
    logger.info("Encoder export complete!")
    logger.info("For full pipeline: use encoder ONNX/TensorRT + Python post-processing")
