"""LoRA fine-tuning template for the Stable Diffusion generator.

Run this on a machine with a GPU and internet access (e.g. Google Colab or
Kaggle). It fine-tunes the UNet with LoRA on a folder of fashion images.

Quick start:
  1. pip install -r requirements-ml.txt
  2. Put training images in data/finetune/  (filenames become captions,
     e.g. "red_summer_dress.png" -> "red summer dress")
  3. python scripts/finetune_lora.py
  4. The adapter is saved to models/lora/ and auto-loaded by the generator.

This template is intentionally minimal and readable. For production-grade
training (EMA, mixed precision, validation, prior preservation) see the
official diffusers example:
  https://github.com/huggingface/diffusers/tree/main/examples/text_to_image

Note: LoRA adapters saved by peft may need conversion to be loaded via
`pipe.load_lora_weights`. The generator wraps that call in try/except and
falls back to the base model if the format is incompatible.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config

TRAIN_DIR = ROOT / "data" / "finetune"
RESOLUTION = 512
LEARNING_RATE = 1e-4
LORA_RANK = 16
MAX_STEPS = 1500
BATCH_SIZE = 1


def main():
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from PIL import Image
    from diffusers import StableDiffusionPipeline, DDPMScheduler
    from peft import LoraConfig, get_peft_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU detected - training will be extremely slow.")

    images = [p for p in TRAIN_DIR.glob("*")
              if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    if not images:
        raise FileNotFoundError(f"No training images found in {TRAIN_DIR}")
    print(f"Found {len(images)} training images.")

    pipe = StableDiffusionPipeline.from_pretrained(config.SD_MODEL_ID, torch_dtype=torch.float32)
    pipe.to(device)
    unet, vae, text_encoder, tokenizer = pipe.unet, pipe.vae, pipe.text_encoder, pipe.tokenizer
    noise_scheduler = DDPMScheduler.from_pretrained(config.SD_MODEL_ID, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_RANK,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_config)
    unet.train()

    tfm = transforms.Compose([
        transforms.Resize(RESOLUTION),
        transforms.CenterCrop(RESOLUTION),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    class FashionDS(Dataset):
        def __len__(self):
            return len(images)

        def __getitem__(self, i):
            img = Image.open(images[i]).convert("RGB")
            caption = images[i].stem.replace("_", " ")
            return tfm(img), caption

    loader = DataLoader(FashionDS(), batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.AdamW(
        [p for p in unet.parameters() if p.requires_grad], lr=LEARNING_RATE
    )

    step = 0
    while step < MAX_STEPS:
        for pixel_values, captions in loader:
            pixel_values = pixel_values.to(device)
            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor
                tokens = tokenizer(
                    list(captions), padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True, return_tensors="pt",
                ).to(device)
                enc_hidden = text_encoder(tokens.input_ids)[0]

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],), device=device,
            ).long()
            noisy = noise_scheduler.add_noise(latents, noise, timesteps)

            pred = unet(noisy, timesteps, enc_hidden).sample
            loss = torch.nn.functional.mse_loss(pred, noise)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            step += 1
            if step % 50 == 0:
                print(f"step {step}/{MAX_STEPS}  loss {loss.item():.4f}")
            if step >= MAX_STEPS:
                break

    config.LORA_DIR.mkdir(parents=True, exist_ok=True)
    unet.save_pretrained(str(config.LORA_DIR))
    print(f"Saved LoRA adapter -> {config.LORA_DIR}")


if __name__ == "__main__":
    main()
