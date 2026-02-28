#!/usr/bin/env python3
"""
Generate edited images for Basic Benchmark using FLUX Kontext model with LoRA adapter.

Usage:
    # Single GPU:
    CUDA_VISIBLE_DEVICES=1 \
    python generate_basic_bench_images.py \
        --basic_edit /home/aiscuser/ImgEdit/Benchmark/Basic/basic_edit.json \
        --origin_img_root /home/aiscuser/ImgEdit/Benchmark/singleturn \
        --output_dir /blob/v-tianyuchen/Projects/jepo/editflow_ckpts/imgedit_bench/edited_images/flux_kontext_nft/ \
        --model_path /blob/v-tianyuchen/Projects/jepo/editflow_ckpts/models--erichuang1999999--edit-flow/snapshots/f3343d75af7c80cba3b34ac5d4cf8380c56acc0c/nft_kontext_ifonly_420/ \
        --pretrained_model black-forest-labs/FLUX.1-Kontext-dev \
        --num_inference_steps 15
    
    # Multi-GPU with accelerate (8 GPUs):
    accelerate launch --num_processes=8 generate_basic_bench_images.py \
        --basic_edit /home/aiscuser/ImgEdit/Benchmark/Basic/basic_edit.json \
        --origin_img_root /home/aiscuser/ImgEdit/Benchmark/singleturn \
        --output_dir /blob/v-tianyuchen/Projects/jepo/editflow_ckpts/imgedit_bench/edited_images/flux_kontext_nft/ \
        --model_path /blob/v-tianyuchen/Projects/jepo/editflow_ckpts/models--erichuang1999999--edit-flow/snapshots/f3343d75af7c80cba3b34ac5d4cf8380c56acc0c/nft_kontext_ifonly_420/ \
        --pretrained_model black-forest-labs/FLUX.1-Kontext-dev \
        --num_inference_steps 15
    
    # Process dataset in reverse order:
    accelerate launch --num_processes=8 generate_basic_bench_images.py \
        [same arguments as above] \
        --reverse
        
    accelerate launch --num_processes=8 generate_basic_bench_images.py \
    --basic_edit /home/aiscuser/ImgEdit/Benchmark/Basic/basic_edit.json \
    --origin_img_root /home/aiscuser/ImgEdit/Benchmark/singleturn \
    --output_dir /blob/v-tianyuchen/Projects/jepo/editflow_ckpts/imgedit_bench/edited_images/flux_kontext_base/ \
    --model_path "" \
    --pretrained_model black-forest-labs/FLUX.1-Kontext-dev \
        --num_inference_steps 6
            
"""

import argparse
import json
import os
from pathlib import Path
import torch
from PIL import Image
from diffusers import FluxKontextPipeline
from peft import PeftModel
import logging
from tqdm import tqdm
from accelerate import Accelerator
from accelerate.utils import gather_object
import time

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BasicBenchImageGenerator:
    def __init__(
        self,
        pretrained_model="black-forest-labs/FLUX.1-Kontext-dev",
        model_path=None,
        accelerator=None,
        torch_dtype=torch.bfloat16
    ):
        self.accelerator = accelerator
        self.device = accelerator.device if accelerator else "cuda"
        self.torch_dtype = torch_dtype
        
        logger.info(f"Loading FLUX Kontext pipeline from {pretrained_model}")
        self.pipeline = FluxKontextPipeline.from_pretrained(
            pretrained_model,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=False
        )
        
        # Freeze base models
        self.pipeline.vae.requires_grad_(False)
        self.pipeline.text_encoder.requires_grad_(False)
        self.pipeline.text_encoder_2.requires_grad_(False)
        self.pipeline.transformer.requires_grad_(False)
        
        # Move to device using accelerator
        if self.accelerator:
            self.pipeline.vae = self.accelerator.prepare(self.pipeline.vae)
            self.pipeline.text_encoder = self.accelerator.prepare(self.pipeline.text_encoder)
            self.pipeline.text_encoder_2 = self.accelerator.prepare(self.pipeline.text_encoder_2)
            self.pipeline.transformer = self.accelerator.prepare(self.pipeline.transformer)
        else:
            self.pipeline.vae.to(self.device, dtype=torch_dtype)
            self.pipeline.text_encoder.to(self.device, dtype=torch_dtype)
            self.pipeline.text_encoder_2.to(self.device, dtype=torch_dtype)
            self.pipeline.transformer.to(self.device)
        
        # Load LoRA adapter if provided
        if model_path and os.path.exists(model_path):
            logger.info(f"Loading LoRA adapter from {model_path}")
            self.pipeline.transformer = PeftModel.from_pretrained(
                self.pipeline.transformer, 
                model_path
            )
            logger.info("LoRA adapter loaded successfully")
        
        # Disable safety checker
        self.pipeline.safety_checker = None
        
        self.pipeline.set_progress_bar_config(disable=True)
        
        # Clear cache after model loading
        if "cuda" in str(self.device):
            torch.cuda.empty_cache()
        
        logger.info("Pipeline initialization complete")
    
    def generate_edited_image(
        self,
        original_image_path,
        prompt,
        num_inference_steps=6,
        guidance_scale=2.5,
        width=1024,
        height=1024 
    ):
        """Generate edited image from original image and prompt."""
        try:
            # Load and preprocess original image
            original_image = Image.open(original_image_path).convert("RGB")
            original_image = original_image.resize((width, height))
            
            # Generate edited image
            with torch.autocast(device_type='cuda', dtype=self.torch_dtype):
                result = self.pipeline(
                    prompt=prompt,
                    image=original_image,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    width=width,
                    height=height,
                    generator=torch.Generator(device=self.device).manual_seed(42)
                )
            
            # Clear cache after generation to free memory
            if "cuda" in str(self.device):
                torch.cuda.empty_cache()
                
            return result.images[0]
        
        except Exception as e:
            logger.error(f"Error generating image for {original_image_path}: {e}")
            return None

def split_tasks_for_distributed(tasks, accelerator):
    """Split tasks across processes for distributed processing."""
    task_items = list(tasks.items())
    
    # Add reverse argument support here
    if hasattr(accelerator, 'reverse') and accelerator.reverse:
        task_items = task_items[::-1]
    
    # Split tasks for current process
    num_processes = accelerator.num_processes
    process_index = accelerator.process_index
    
    tasks_per_process = len(task_items) // num_processes
    remainder = len(task_items) % num_processes
    
    start_idx = process_index * tasks_per_process + min(process_index, remainder)
    end_idx = start_idx + tasks_per_process + (1 if process_index < remainder else 0)
    
    return task_items[start_idx:end_idx]

def main():
    parser = argparse.ArgumentParser(description="Generate edited images for Basic Benchmark")
    parser.add_argument(
        "--basic_edit", 
        required=True,
        help="Path to basic_edit.json file"
    )
    parser.add_argument(
        "--origin_img_root", 
        required=True,
        help="Root directory containing original images"
    )
    parser.add_argument(
        "--output_dir", 
        default="./edited_images",
        help="Output directory for generated images"
    )
    parser.add_argument(
        "--model_path",
        help="Path to LoRA adapter model (adapter_model.safetensors)"
    )
    parser.add_argument(
        "--pretrained_model",
        default="black-forest-labs/FLUX.1-Kontext-dev",
        help="Pretrained model identifier"
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=15,
        help="Number of inference steps"
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=3.5,
        help="Guidance scale for generation"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=1024,
        help="Output image resolution"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for generation"
    )
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="Process dataset in reverse order"
    )
    
    args = parser.parse_args()
    
    # Initialize accelerator
    accelerator = Accelerator()
    
    # Store reverse flag in accelerator for access in other functions
    accelerator.reverse = args.reverse
    
    # Create output directory (only on main process)
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # Wait for main process to create directory
    accelerator.wait_for_everyone()
    
    # Load basic_edit.json
    if accelerator.is_main_process:
        logger.info(f"Loading basic_edit.json from {args.basic_edit}")
    
    with open(args.basic_edit, 'r') as f:
        basic_edit_data = json.load(f)
    
    if accelerator.is_main_process:
        logger.info(f"Found {len(basic_edit_data)} edit tasks")
        logger.info(f"Using {accelerator.num_processes} processes")
        if args.reverse:
            logger.info("Processing dataset in reverse order")
    
    # Split tasks for this process
    task_subset = split_tasks_for_distributed(basic_edit_data, accelerator)
    
    if accelerator.is_main_process:
        logger.info(f"Process {accelerator.process_index} will handle {len(task_subset)} tasks")
    
    # Initialize generator
    generator = BasicBenchImageGenerator(
        pretrained_model=args.pretrained_model,
        model_path=args.model_path,
        accelerator=accelerator
    )
    
    successful_generations = 0
    failed_generations = 0
    
    # Process assigned tasks
    for i, (key, task_data) in enumerate(task_subset):
        image_id = task_data["id"]
        prompt = task_data["prompt"]
        edit_type = task_data["edit_type"]
        
        original_image_path = os.path.join(args.origin_img_root, image_id)
        
        if not os.path.exists(original_image_path):
            if accelerator.is_main_process:
                logger.warning(f"Original image not found: {original_image_path}")
            failed_generations += 1
            continue
        
        if accelerator.is_main_process:
            progress = f"[{i+1}/{len(task_subset)}]"
            logger.info(f"{progress} Processing {key}: {edit_type} - {prompt[:50]}...")
        
        try:
            edited_image = generator.generate_edited_image(
                original_image_path=original_image_path,
                prompt=prompt,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                width=args.resolution,
                height=args.resolution
            )
            
            if edited_image is not None:
                output_path = os.path.join(args.output_dir, f"{key}.png")
                edited_image.save(output_path)
                successful_generations += 1
            else:
                if accelerator.is_main_process:
                    logger.error(f"Failed to generate image for key: {key}")
                failed_generations += 1
                
        except Exception as e:
            if accelerator.is_main_process:
                logger.error(f"Error processing {key}: {e}")
            failed_generations += 1
    
    # Wait for all processes to complete
    accelerator.wait_for_everyone()
    
    # Gather results from all processes
    all_results = gather_object([{"successful": successful_generations, "failed": failed_generations}])
    
    # Calculate total results (only on main process)
    if accelerator.is_main_process:
        total_successful = sum(result["successful"] for result in all_results)
        total_failed = sum(result["failed"] for result in all_results)
    
        logger.info(f"Generation complete: {total_successful} successful, {total_failed} failed")
        
        # Create summary report
        summary = {
            "total_tasks": len(basic_edit_data),
            "successful_generations": total_successful,
            "failed_generations": total_failed,
            "output_directory": args.output_dir,
            "model_used": args.pretrained_model,
            "lora_adapter": args.model_path if args.model_path else "None",
            "num_processes_used": accelerator.num_processes,
            "reverse_order": args.reverse
        }
    
        summary_path = os.path.join(args.output_dir, "generation_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Summary saved to: {summary_path}")
    else:
        # Non-main processes just log their completion
        logger.info(f"Process {accelerator.process_index} completed: {successful_generations} successful, {failed_generations} failed")

if __name__ == "__main__":
    main()