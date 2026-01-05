'''
Holoscan Application for Micro SAM Inference
'''

# Imports
import os
from argparse import ArgumentParser

import cupy as cp
import holoscan as hs
import numpy as np
import torch
from holoscan.core import Application, Operator, OperatorSpec, Tensor
from holoscan.gxf import Entity
from holoscan.operators import (
    FormatConverterOp,
    HolovizOp,
    InferenceOp,
    V4L2VideoCaptureOp,
    VideoStreamReplayerOp,
)
from holoscan.conditions import CountCondition
from holoscan.resources import UnboundedAllocator
from holoscan.schedulers import GreedyScheduler
from micro_sam.util import get_sam_model
from PIL import Image
import random
import cv2


class ImageSourceOp(Operator):
    """Load and emit a single image repeatedly"""
    
    def __init__(self, *args, image_path, **kwargs):
        super().__init__(*args, **kwargs)
        self.image_path = image_path
        self.image = None
        
    def setup(self, spec: OperatorSpec):
        spec.output("image")
        spec.param("count")
        
    def start(self):
        """Load image once at startup"""
        img = Image.open(self.image_path).convert("RGB")
        self.image = np.array(img, dtype=np.float32) / 255.0  # Normalize to [0, 1]
        # Add batch dimension and convert to CHW format
        self.image = np.transpose(self.image, (2, 0, 1))  # HWC -> CHW
        self.image = np.expand_dims(self.image, axis=0)  # Add batch: (1, C, H, W)
        print(f"Loaded image: {self.image_path}, shape: {self.image.shape}")
        
    def compute(self, op_input, op_output, context):
        """Emit the same image each tick"""
        # Emit numpy array - Holoscan automatically wraps as Tensor
        op_output.emit(self.image, "image")


class RandomPromptGeneratorOp(Operator):
    """Generate a random point that moves around the image"""
    
    def __init__(self, *args, image_height, image_width, step_size=50, **kwargs):
        super().__init__(*args, **kwargs)
        self.height = image_height
        self.width = image_width
        self.step_size = step_size
        self.point_x = None
        self.point_y = None
        
    def setup(self, spec: OperatorSpec):
        spec.output("prompts")
        spec.param("count")
        
    def start(self):
        """Initialize random point"""
        self.point_x = random.randint(0, self.width - 1)
        self.point_y = random.randint(0, self.height - 1)
        print(f"Initial point: ({self.point_x}, {self.point_y})")
        
    def compute(self, op_input, op_output, context):
        """Move point randomly and emit"""
        # Random direction
        dx = random.choice([-1, 0, 1]) * self.step_size
        dy = random.choice([-1, 0, 1]) * self.step_size
        
        # Update position with boundary checks
        self.point_x = max(0, min(self.width - 1, self.point_x + dx))
        self.point_y = max(0, min(self.height - 1, self.point_y + dy))
        
        # Create prompts as numpy arrays - Holoscan will wrap as Tensors
        coords_np = np.array([[[self.point_x, self.point_y]]], dtype=np.float32)
        labels_np = np.array([[1]], dtype=np.int32)
        
        # Optionally log every 10 frames
        # if hasattr(self, 'tick_count'):
        #     self.tick_count += 1
        # else:
        #     self.tick_count = 0
        # if self.tick_count % 10 == 0:
        #     print(f"[PromptGen] Point: ({self.point_x}, {self.point_y})")
        
        # Emit dict of numpy arrays - Holoscan wraps them as Tensors
        prompts = {
            "coords": coords_np,
            "labels": labels_np
        }
        op_output.emit(prompts, "prompts")


class MicroSAMOperator(Operator):
    """Micro SAM operator for image segmentation with PyTorch backend"""
    
    def __init__(self, *args, checkpoint_path, model_type="vit_t", **kwargs):
        super().__init__(*args, **kwargs)
        self.checkpoint_path = checkpoint_path
        self.model_type = model_type
        self.predictor = None
        
    def setup(self, spec: OperatorSpec):
        """Setup operator inputs and outputs"""
        spec.input("image")
        spec.input("prompts")  # Point coordinates and labels
        spec.output("masks")
        
    def start(self):
        """Load model once at startup"""
        self.predictor = get_sam_model(
            model_type=self.model_type,
            checkpoint_path=self.checkpoint_path,
            device="cuda"
        )
        print(f"MicroSAM model loaded: {self.model_type}")
        
    def compute(self, op_input, op_output, context):
        """Process image and prompts to generate masks"""
        # Get inputs (Holoscan Tensors)
        image_tensor = op_input.receive("image")
        prompts = op_input.receive("prompts")
        
        # Debug logging (commented out for cleaner output)
        # print(f"[MicroSAM] Received image type: {type(image_tensor)}, prompts type: {type(prompts)}")
        
        # Convert Holoscan Tensor to numpy
        if isinstance(image_tensor, Tensor):
            image_np = image_tensor.numpy()
        elif isinstance(image_tensor, np.ndarray):
            image_np = image_tensor
        else:
            image_np = cp.asnumpy(image_tensor) if hasattr(image_tensor, '__cuda_array_interface__') else np.array(image_tensor)
        
        # Image should be (1, C, H, W), convert to (H, W, C) for predictor
        if image_np.ndim == 4:
            image_np = np.transpose(image_np[0], (1, 2, 0))  # (C, H, W) -> (H, W, C)
        
        # Get point coordinates from prompts dict (dict contains Holoscan Tensors)
        coords_tensor = prompts.get("coords", None)
        if coords_tensor is not None:
            # Debug: print(f"[MicroSAM] Coords type: {type(coords_tensor)}")
            
            # Convert Holoscan Tensor to numpy
            if isinstance(coords_tensor, Tensor):
                coords_np = coords_tensor.numpy()
            elif isinstance(coords_tensor, torch.Tensor):
                coords_np = coords_tensor.cpu().numpy()
            elif isinstance(coords_tensor, np.ndarray):
                coords_np = coords_tensor
            else:
                coords_np = np.array(coords_tensor)
            
            # Debug: print(f"[MicroSAM] Coords shape: {coords_np.shape}, ndim: {coords_np.ndim}")
            
            # coords_np should be shape (1, 1, 2) -> extract to (1, 2)
            if coords_np.ndim == 3:
                point_coords = coords_np[0]  # (1, 2)
            elif coords_np.ndim == 2:
                point_coords = coords_np
            elif coords_np.ndim == 1 and len(coords_np) == 2:
                point_coords = coords_np.reshape(1, 2)
            elif coords_np.ndim == 0:
                # Scalar - prompts dict may have been flattened
                print(f"[MicroSAM] Warning: coords is scalar, skipping frame")
                return
            else:
                print(f"[MicroSAM] Unexpected shape, skipping frame")
                return
            
            # Use predictor's predict method (handles all preprocessing)
            self.predictor.set_image(image_np)
            masks, scores, _ = self.predictor.predict(
                point_coords=point_coords,
                point_labels=np.array([1]),
                multimask_output=True
            )
            
            # Log every 20 frames
            if not hasattr(self, 'frame_count'):
                self.frame_count = 0
            if self.frame_count % 20 == 0:
                print(f"[MicroSAM] Frame {self.frame_count}: Generated {masks.shape[0]} masks")
            self.frame_count += 1
            
            # Emit numpy array - Holoscan automatically wraps as Tensor
            op_output.emit(masks, "masks")


class VisualizationOp(Operator):
    """Visualize segmentation masks overlaid on image"""
    
    def __init__(self, *args, output_dir="output", save_frames=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.output_dir = output_dir
        self.save_frames = save_frames
        self.frame_count = 0
        
    def setup(self, spec: OperatorSpec):
        spec.input("image")
        spec.input("masks")
        spec.input("prompts")
        
    def start(self):
        """Create output directory"""
        if self.save_frames:
            os.makedirs(self.output_dir, exist_ok=True)
            print(f"Saving frames to: {self.output_dir}/")
        
    def compute(self, op_input, op_output, context):
        """Overlay masks on image and save/display"""
        # Get inputs (Holoscan Tensors)
        image_tensor = op_input.receive("image")
        masks_tensor = op_input.receive("masks")
        prompts = op_input.receive("prompts")
        
        # Debug: print(f"[Visualizer] Frame {self.frame_count}: image type: {type(image_tensor)}, masks type: {type(masks_tensor)}")
        
        # Convert Holoscan Tensor to numpy
        if isinstance(image_tensor, Tensor):
            image_np = image_tensor.numpy()
        elif isinstance(image_tensor, torch.Tensor):
            image_np = image_tensor.cpu().numpy()
        else:
            image_np = np.array(image_tensor)
        
        # Convert from (1, C, H, W) to (H, W, C) for visualization
        if image_np.ndim == 4:
            image_np = image_np[0]  # Remove batch
        if image_np.shape[0] == 3:  # CHW -> HWC
            image_np = np.transpose(image_np, (1, 2, 0))
        
        # Denormalize to 0-255
        image_np = (image_np * 255).astype(np.uint8)
        
        # Convert masks Holoscan Tensor to numpy
        if isinstance(masks_tensor, Tensor):
            masks_np = masks_tensor.numpy()
        elif isinstance(masks_tensor, torch.Tensor):
            masks_np = masks_tensor.cpu().numpy()
        else:
            masks_np = np.array(masks_tensor)
        
        # Take best mask (first one typically)
        if masks_np.ndim == 4:  # (1, N, H, W)
            mask = masks_np[0, 0]  # Take first mask
        elif masks_np.ndim == 3:
            mask = masks_np[0]
        else:
            mask = masks_np
        
        # Resize mask if needed
        if mask.shape != image_np.shape[:2]:
            mask = cv2.resize(mask, (image_np.shape[1], image_np.shape[0]))
        
        # Create colored overlay
        overlay = image_np.copy()
        color = np.array([0, 255, 0], dtype=np.uint8)  # Green
        mask_binary = (mask > 0).astype(np.uint8)
        overlay[mask_binary > 0] = overlay[mask_binary > 0] * 0.5 + color * 0.5
        
        # Draw prompt point
        coords = prompts.get("coords")
        if coords is not None:
            # Convert Holoscan Tensor to numpy
            if isinstance(coords, Tensor):
                coords_np = coords.numpy()
            elif isinstance(coords, torch.Tensor):
                coords_np = coords.cpu().numpy()
            elif isinstance(coords, np.ndarray):
                coords_np = coords
            else:
                coords_np = np.array(coords)
            
            # Extract point coordinates
            if coords_np.ndim == 3:
                point_x = int(coords_np[0, 0, 0])
                point_y = int(coords_np[0, 0, 1])
            elif coords_np.ndim == 2:
                point_x = int(coords_np[0, 0])
                point_y = int(coords_np[0, 1])
            else:
                point_x = int(coords_np[0])
                point_y = int(coords_np[1])
            
            cv2.circle(overlay, (point_x, point_y), 10, (255, 0, 0), -1)  # Red point
            cv2.circle(overlay, (point_x, point_y), 12, (255, 255, 255), 2)  # White border
        
        # Save frame
        if self.save_frames:
            filename = os.path.join(self.output_dir, f"frame_{self.frame_count:04d}.png")
            cv2.imwrite(filename, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            # Log every 20 frames to reduce verbosity
            if self.frame_count % 20 == 0:
                print(f"[Visualizer] Saved frame {self.frame_count}")
        
        self.frame_count += 1


class MicroSAMApp(Application):
    """Simple Micro SAM application with moving random prompt"""
    
    def __init__(self, image_path, checkpoint_path, model_type="vit_t", output_dir="output", save_frames=True, use_holoviz=False):
        super().__init__()
        self.image_path = image_path
        self.checkpoint_path = checkpoint_path
        self.model_type = model_type
        self.output_dir = output_dir
        self.save_frames = save_frames
        self.use_holoviz = use_holoviz
        
        # Get image dimensions
        img = Image.open(image_path)
        self.image_width, self.image_height = img.size
        print(f"Image dimensions: {self.image_width} x {self.image_height}")
    
    def compose(self):
        """Compose the application pipeline"""
        # Image source
        image_source = ImageSourceOp(
            self,
            name="image_source",
            image_path=self.image_path,
            count=CountCondition(self, count=100)
        )
        
        # Random prompt generator
        prompt_gen = RandomPromptGeneratorOp(
            self,
            name="prompt_generator",
            image_height=self.image_height,
            image_width=self.image_width,
            step_size=50,
            count=CountCondition(self, count=100)
        )
        
        # MicroSAM operator
        micro_sam = MicroSAMOperator(
            self,
            name="micro_sam",
            checkpoint_path=self.checkpoint_path,
            model_type=self.model_type
        )
        
        # Visualization
        if self.save_frames:
            visualizer = VisualizationOp(
                self,
                name="visualizer",
                output_dir=self.output_dir,
                save_frames=self.save_frames
            )
            # Connect to file-saving visualizer
            self.add_flow(image_source, visualizer, {("image", "image")})
            self.add_flow(micro_sam, visualizer, {("masks", "masks")})
            self.add_flow(prompt_gen, visualizer, {("prompts", "prompts")})
        
        if self.use_holoviz:
            # HolovizOp for real-time display
            holoviz = HolovizOp(
                self,
                name="holoviz",
                width=self.image_width,
                height=self.image_height,
                enable_render_buffer_input=False,
                enable_render_buffer_output=False
            )
            # Connect to HolovizOp (requires display)
            self.add_flow(micro_sam, holoviz, {("masks", "receivers")})
        
        # Connect core pipeline
        self.add_flow(image_source, micro_sam, {("image", "image")})
        self.add_flow(prompt_gen, micro_sam, {("prompts", "prompts")})
        

if __name__ == "__main__":
    parser = ArgumentParser(description="Micro SAM Holoscan Application")
    parser.add_argument(
        "--image",
        default="data/images/im6.tif",
        help="Path to input image"
    )
    parser.add_argument(
        "--checkpoint",
        default="data/vit_t.pt",
        help="Path to SAM checkpoint"
    )
    parser.add_argument(
        "--model-type",
        default="vit_t",
        choices=["vit_t", "vit_b", "vit_l", "vit_h"],
        help="SAM model type"
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory to save output frames"
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save frames to disk"
    )
    parser.add_argument(
        "--use-holoviz",
        action="store_true",
        help="Use HolovizOp for real-time display (requires X11/display)"
    )
    parser.add_argument(
        "--count",
        type=int,
        default=100,
        help="Number of frames to process"
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("MicroSAM Holoscan Application")
    print("=" * 70)
    print(f"Image:       {args.image}")
    print(f"Model:       {args.model_type}")
    print(f"Checkpoint:  {args.checkpoint}")
    print(f"Output dir:  {args.output_dir}")
    print(f"Save frames: {not args.no_save}")
    print(f"Use HolovizOp: {args.use_holoviz}")
    print(f"Frame count: {args.count}")
    print("=" * 70)
    
    if not args.no_save:
        print("\n📁 File-based Visualization (Remote-friendly):")
        print("  • Frames saved to disk")
        print("  • View: scp -r user@remote:output/ ./local/")
        print("  • Video: ffmpeg -i output/frame_%04d.png output.mp4")
    
    if args.use_holoviz:
        print("\n🖥️  HolovizOp (Real-time display):")
        print("  • Requires X11 forwarding: ssh -X user@remote")
        print("  • Or use VNC/virtual display")
        print("  ⚠️  May not work on headless servers")
    
    print("=" * 70)
    
    app = MicroSAMApp(
        image_path=args.image,
        checkpoint_path=args.checkpoint,
        model_type=args.model_type,
        output_dir=args.output_dir,
        save_frames=not args.no_save,
        use_holoviz=args.use_holoviz
    )
    
    # Run for specified number of frames
    app.run()
    
    if not args.no_save:
        print(f"\n✓ Frames saved to: {args.output_dir}/")
        print(f"\nTo create a video:")
        print(f"  cd {args.output_dir}")
        print(f"  ffmpeg -framerate 10 -i frame_%04d.png -c:v libx264 -pix_fmt yuv420p output.mp4")
