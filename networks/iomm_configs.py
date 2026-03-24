import torch
from .iomm import IOMM
from .internvl3.modeling_internvl_chat import InternVLChatModel
from transformers import (
    AutoTokenizer,
)
from diffusers import (
    AutoencoderDC,
)


def _build_internvl3_2b_config(vlm_model_name_or_path):
    """Return LMM and connector configs for InternVL3-2B backbone."""
    connector_config = {
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_hidden_layers": 6,
        "_attn_implementation": "flash_attention_2",
        "num_attention_heads": 24,
    }
    lmm_config = {
        "type": InternVLChatModel.from_pretrained,
        "pretrained_model_name_or_path": vlm_model_name_or_path,
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "use_flash_attn": True,
    }
    return lmm_config, connector_config


MODEL_CONFIG_BUILDERS = {
    "internvl3_2b": _build_internvl3_2b_config,
}

def _build_dcae_config(vae_model_name_or_path):
    """Return dcae config."""
    dcae_config = dict(
        name="dcae_f32c32",
        type=AutoencoderDC.from_pretrained,
        pretrained_model_name_or_path=vae_model_name_or_path,
        torch_dtype=torch.bfloat16,
    )
    return dcae_config

VAE_BUILDERS = {
    "dcae_f32c32": _build_dcae_config,
}


def get_model_config(train_config):
    """
    Get model configuration based on model type specified in train_config.

    Args:
        train_config: Training configuration dict containing model type and paths

    Returns:
        model_config: Dictionary with complete model configuration

    Supported model types:
        - internvl3_2b_sana_1_6b_hf: InternVL3-2B with SANA 1.6B
    """
    # Extract model type from config
    lmm_model_type = train_config.model.lmm_type
    vae_model_type = train_config.model.vae_type

    # Validate model type
    if lmm_model_type not in MODEL_CONFIG_BUILDERS:
        raise ValueError(
            f"Unknown model type: {lmm_model_type}. "
            f"Supported types: {list(MODEL_CONFIG_BUILDERS.keys())}"
        )
    if vae_model_type not in VAE_BUILDERS:
        raise ValueError(
            f"Unknown vae type: {vae_model_type}. "
            f"Supported types: {list(VAE_BUILDERS.keys())}"
        )

    # Build LMM and connector configurations for the requested model type
    lmm_config, connector_config = MODEL_CONFIG_BUILDERS[lmm_model_type](
        train_config.model.vlm_model_name_or_path
    )

    vae_config = VAE_BUILDERS[vae_model_type](
        train_config.model.vae_model_name_or_path
    )

    prompt_template = dict(
        IMG_START_TOKEN="<img>",
        IMG_END_TOKEN="</img>",
        IMG_CONTEXT_TOKEN="<IMG_CONTEXT>",
        SYSTEM="<|im_start|>system\n{system}<|im_end|>\n",
        INSTRUCTION=("<|im_start|>user\n{input}<|im_end|>\n" "<|im_start|>assistant\n"),
        SUFFIX="<|im_end|>",
        SUFFIX_AS_EOS=True,
        SEP="\n",
        STOP_WORDS=["<|im_end|>"],
        GENERATION="Generate an image: {input}",
        CFG="Generate an image.",
    )

    # Tokenizer configuration
    tokenizer = dict(
        type=AutoTokenizer.from_pretrained,
        pretrained_model_name_or_path=train_config.model.vlm_model_name_or_path,
        trust_remote_code=True,
        padding_side="right",
        fix_mistral_regex=True
    )

    # Complete model configuration
    model_config = dict(
        type=IOMM,
        num_queries=256,
        connector=connector_config,
        lmm=lmm_config,
        vae=vae_config,
        tokenizer=tokenizer,
        prompt_template=prompt_template,
        vae_in_channel=train_config.model.vae_in_channel,
        patch_size=train_config.model.patch_size,
        unify_type=train_config.model.unify_type,
        unify_num_blocks=train_config.model.unify_num_blocks,
        mlp_ratio=train_config.model.mlp_ratio,
        use_swiglu=train_config.model.use_swiglu,
        max_length=train_config.model.max_length,
    )
    return model_config
