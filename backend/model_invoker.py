import os
import threading
import torch
from transformers import AutoProcessor, AutoModelForCausalLM, BitsAndBytesConfig
from PIL import Image
import io
import wandb

# Global Lock for GPU resources
FREQ_LOCK = threading.Lock()

class MedGemmaInvoker:
    def __init__(self, model_id: str = "google/medgemma-1.5-4b-it"):
        """
        Initialize the MedGemma model with 4-bit quantization.
        Requires GPU - will fail if CUDA is not available.
        """
        self.model_id = model_id
        
        # Enforce GPU requirement
        if not torch.cuda.is_available():
            raise RuntimeError(
                "ERROR: CUDA/GPU is not available! This model requires a GPU to run. "
                "Please ensure you have a CUDA-compatible GPU and PyTorch with CUDA support installed."
            )
        
        self.device = "cuda"
        
        # Print GPU information
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
        print(f"=" * 60)
        print(f"GPU DETECTED: {gpu_name}")
        print(f"GPU Memory: {gpu_memory:.2f} GB")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"PyTorch Version: {torch.__version__}")
        print(f"Loading model: {model_id} on {self.device}...")
        print(f"=" * 60)
        
        # Quantization Config (4-bit)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16
        )

        try:
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                device_map="auto"
            )
            
            # Verify model is on GPU
            if hasattr(self.model, 'device'):
                actual_device = next(self.model.parameters()).device
                if actual_device.type != 'cuda':
                    raise RuntimeError(
                        f"ERROR: Model was loaded on {actual_device.type} instead of CUDA! "
                        "This should not happen. Please check your GPU setup."
                    )
                print(f"✓ Model successfully loaded on GPU: {actual_device}")
            else:
                # Check if model has any CUDA parameters
                sample_param = next(self.model.parameters())
                if sample_param.device.type != 'cuda':
                    raise RuntimeError(
                        f"ERROR: Model parameters are on {sample_param.device.type} instead of CUDA! "
                        "This should not happen. Please check your GPU setup."
                    )
                print(f"✓ Model successfully loaded on GPU: {sample_param.device}")
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise e

    def process_query(self, text: str, image_bytes: bytes = None, history: list = None) -> str:
        """
        Process a query (text + optional image) using the model.
        Thread-safe using a global lock.
        """
        with FREQ_LOCK:
            return self._unsafe_process_query(text, image_bytes, history)

    def _unsafe_process_query(self, text: str, image_bytes: bytes = None, history: list = None) -> str:
        # Verify GPU is still available before processing
        if not torch.cuda.is_available():
            raise RuntimeError(
                "ERROR: CUDA/GPU became unavailable during processing! "
                "This should not happen. Check GPU stability."
            )
        
        # 0. Format Prompt (Gemma 3 Chat Format with Image Support)
        # Check if text already has formatting to avoid double wrapping if we add history later
        if "<start_of_turn>" not in text:
            # Include image token in prompt when image is provided
            if image_bytes:
                # Format: user turn with image token, then question text
                # MedGemma requires <start_of_image> token to indicate image placement
                formatted_text = f"<start_of_turn>user\n<start_of_image>\n{text}<end_of_turn>\n<start_of_turn>model\n"
            else:
                formatted_text = f"<start_of_turn>user\n{text}<end_of_turn>\n<start_of_turn>model\n"
        else:
            formatted_text = text

        try:
            # 1. Inputs Preparation
            if image_bytes:
                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                inputs = self.processor(text=formatted_text, images=image, return_tensors="pt").to(self.device)
            else:
                inputs = self.processor(text=formatted_text, return_tensors="pt").to(self.device)
            
            # Verify inputs are on GPU
            if inputs.input_ids.device.type != 'cuda':
                raise RuntimeError(
                    f"ERROR: Input tensors are on {inputs.input_ids.device.type} instead of CUDA! "
                    "This should not happen."
                )
            
            input_len = inputs.input_ids.shape[-1]

            # 2. Generation
            # Monitor with W&B
            with torch.no_grad():
                generate_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=True,
                    temperature=0.4, # Low temp for medical accuracy
                )
            
            # 3. Decode (Slice off input tokens to avoid repetition)
            generated_ids = generate_ids[:, input_len:]
            generated_text = self.processor.batch_decode(
                generated_ids, 
                skip_special_tokens=True, 
                clean_up_tokenization_spaces=False
            )[0]
            
            return generated_text
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise e

        # Cleanup input text from output if needed (depends on model behavior)
        # For now, return raw generation
        return generated_text

# Singleton instance
_invoker_instance = None

def get_invoker():
    global _invoker_instance
    if _invoker_instance is None:
        _invoker_instance = MedGemmaInvoker()
    return _invoker_instance
