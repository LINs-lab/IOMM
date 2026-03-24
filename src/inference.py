import os
import torch
import json
from torchvision.utils import save_image
from safetensors import safe_open

from networks.iomm_configs import get_model_config
from methodes.sampler import UnifiedSampler
from safetensors.torch import load_file


device = torch.device("cuda")


print("Initializing IOMM model...")

class Args:
    class ModelArgs:
        lmm_type = 'internvl3_2b'
        vae_type = "dcae_f32c32"
        diff_type = 'krea_stable_1.6B'
        vae_in_channel=16
        patch_size=1
        unify_type="RQA"
        unify_num_blocks=1
        mlp_ratio=4.0
        use_swiglu=False
        max_length=2048
        vae_model_name_or_path = 'mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers'
        vlm_model_name_or_path = 'OpenGVLab/InternVL3-2B'
    model = ModelArgs()

args = Args()

model_config = get_model_config(args)
target_class = model_config.pop("type")
model = target_class(**model_config)
model = model.to(torch.bfloat16)
model.eval()


checkpoint_path = "/PATH/TO/IOMM-B.safetensors"
print(f"Loading checkpoint from {checkpoint_path}")
loaded_tensors = load_file(checkpoint_path)

m, u = model.load_state_dict(loaded_tensors, strict=False)

model.to(device)
print("Model loaded successfully!")


method = UnifiedSampler()

sampler = method.sampling_loop

output_base_dir = "./outputs"
os.makedirs(output_base_dir, exist_ok=True)
print(f"Output directory: {output_base_dir}")

with torch.no_grad():
    demox = model.sample(
        ["portrait photo of a girl, photograph, highly detailed face, depth of field"],
        cfg_scale=4.5,
        seed=42,
        height=512,
        width=512,
        sampler=sampler,
        return_traj=False,
    )

img_tensor = demox.squeeze(0)  # [C, H, W]
img_normalized = (img_tensor + 1) / 2
img_normalized = img_normalized.clamp(0, 1)

output_filename = f"demo.png"
output_path = os.path.join(output_base_dir, output_filename)
save_image(img_normalized.cpu(), output_path)

print(f"    Saved to {output_path}")