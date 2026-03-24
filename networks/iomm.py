import torch
import torch.nn as nn
from torch.nn.modules.module import T
import einops

from .connector import ConnectorConfig, ConnectorEncoder
from .flux_stable.flux_krea import FLUX_models
from .query_model import RQA


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)




class GenTransformer(torch.nn.Module):
    def __init__(self, transformer, proj_type, diff_type, max_length=256, patch_size=1) -> None:
        super().__init__()
        self.transformer = transformer
        if hasattr(transformer, "config"):
            self.config = transformer.config
            self.in_channels = transformer.config.in_channels
        else:
            self.in_channels = transformer.in_channels
            
        self.proj_type = proj_type
        self.diff_type = diff_type
        self.patch_size = patch_size

        if self.diff_type in FLUX_models:
            self.forward = self.forward_krea
        else:
            raise ValueError(f"Unsupported type {self.diff_type}")



    def forward_krea(self, z, t, c, **kwargs):
        if kwargs.get("cfg_scale", 0) == 0:
            h, w = z.shape[2:]
            prepared_c = self.prepare_krea(z, c, self.llm2dit(c[0]))
            timestep = t.expand(
                z.shape[0]
            )  # * 1000, the time embedder has the time factor
            prediction = self.transformer(
                hidden_states=prepared_c["img"],
                img_ids=prepared_c["img_ids"],
                encoder_hidden_states=prepared_c["txt"],
                txt_ids=prepared_c["txt_ids"],
                timesteps=timestep,
                pooled_projections=prepared_c["vec"],
                guidance=None,
                attention_mask=c[1],
            )
            prediction = einops.rearrange(prediction,
                                            "b (h w) (c ph pw) -> b c (h ph) (w pw)", 
                                            h=h // self.transformer.patch_size, 
                                            w=w // self.transformer.patch_size,
                                            ph= self.transformer.patch_size,
                                            pw=self.transformer.patch_size,
                                        )
          
            return prediction
        else:
            return self.forward_with_cfg(z, t, c, **kwargs)

    def llm2dit(self, x):
        if self.proj_type == "proj_enc":
            return self.connector(self.projector(x))
        elif self.proj_type == "enc_proj":
            return self.projector(self.connector(x))
        elif self.proj_type == "proj_enc_proj":
            return self.projector[1](self.connector(self.projector[0](x)))
        else:
            raise ValueError(f"Unknown proj type: {self.proj_type}")
    
    def prepare_krea(
        self, img: torch.Tensor, cond, prompt: list[str]
    ) -> dict[str, torch.Tensor]:
        
        bs = img.shape[0]
        patchify_noise, img_ids = self.transformer.patchify(img)

        txt_ids = torch.zeros(bs, prompt.shape[1], 3)

        outputs = {
            "img": patchify_noise.to(img.device),
            "img_ids": img_ids.to(img.device),
            "txt": prompt.to(img.device),
            "txt_ids": txt_ids.to(img.device),
            "vec": None,
        }
        return outputs

    def forward_with_cfg(self, x, t, c, cfg_scale, cfg_interval=None, **kwargs):
        """
        Forward pass for classifier-free guidance with interval, impl by UCGM.
        """
        t = t.flatten()
        if t[0] >= cfg_interval[0] and t[0] <= cfg_interval[1]:
            half = x[: len(x) // 2]
            combined = torch.cat([half, half], dim=0)
            model_out = self.forward(combined, t, c, **kwargs)

            eps, rest = (
                model_out[:, : self.in_channels],
                model_out[:, self.in_channels :],
            )
            cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
            half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)

            eps = torch.cat([half_eps, half_eps], dim=0)
            eps = torch.cat([eps, rest], dim=1)
        else:
            half = x[: len(x) // 2]
            t = t[: len(t) // 2]
            c = [c_[: len(c_) // 2] for c_ in c]
            half_eps = self.forward(half, t, c, **kwargs)
            eps = torch.cat([half_eps, half_eps], dim=0)

        return eps


class IOMM(nn.Module):
    def __init__(
        self,
        lmm,
        vae,
        patch_size,
        vae_in_channel,
        tokenizer,
        prompt_template,
        connector,
        mlp_ratio,
        use_swiglu=False,
        num_queries=256,
        vit_input_size=448,
        max_length=512,
        proj_type="enc_proj",
        unify_type="RQA",
        unify_num_blocks=1,
        diff_type="krea_stable_1.6B",
    ):
        super().__init__()

        self.lmm = self.builder(lmm)
        self.register_buffer("vit_mean", torch.tensor(IMAGENET_MEAN), persistent=False)
        self.register_buffer("vit_std", torch.tensor(IMAGENET_STD), persistent=False)

        self.lmm.requires_grad_(False)

        self.vae_in_channel = vae_in_channel
        if diff_type in FLUX_models:
            self.transformer = FLUX_models[diff_type](
                patch_size=patch_size,
                in_channels=vae_in_channel * 2,
                mlp_ratio=mlp_ratio,
                use_swiglu=use_swiglu,
            )
            print(
                f"transformer parameters size {sum(p.numel() / 1e9 for p in self.transformer.parameters())}"
            )
            assert_size = self.transformer.context_in_dim
        else:
            raise ValueError(f"Unknown diff type: {diff_type}")


        self.transformer = GenTransformer(self.transformer, proj_type, diff_type, patch_size=1)

        vae_type = vae.pop("name")
        self.vae = self.builder(vae)
        self.vae.requires_grad_(False)
        if vae_type == "dcae_f32c32":
            self.latents_to_pixels = self.latents_to_pixels_dcae
            self.vae_compression = 32
        else:
            raise ValueError(f"Unknown vae type: {vae_type}")
        

        self.tokenizer = self.builder(tokenizer)
        self.prompt_template = prompt_template
        self.vit_input_size = vit_input_size
        self.max_length = max_length
        if prompt_template["IMG_CONTEXT_TOKEN"] not in self.tokenizer.vocab:
            print("Add special token IMG_CONTEXT_TOKEN to tokenizer")
            self.tokenizer.add_special_tokens({'additional_special_tokens': [prompt_template["IMG_CONTEXT_TOKEN"]]})
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(
            prompt_template["IMG_CONTEXT_TOKEN"]
        )


        self.num_queries = num_queries
        self.transformer.connector = ConnectorEncoder(ConnectorConfig(**connector))
        self.proj_type = proj_type
        if self.proj_type == "proj_enc":
            assert self.transformer.connector.config.hidden_size == assert_size
            self.transformer.projector = nn.Linear(
                self.llm.config.hidden_size,
                self.transformer.connector.config.hidden_size,
            )
        elif self.proj_type == "enc_proj":
            assert (
                self.transformer.connector.config.hidden_size
                == self.llm.config.hidden_size
            )
            self.transformer.projector = nn.Linear(
                self.transformer.connector.config.hidden_size,
                assert_size,
            )
        elif self.proj_type == "proj_enc_proj":
            self.transformer.projector = nn.ModuleList(
                [
                    nn.Linear(
                        self.llm.config.hidden_size,
                        self.transformer.connector.config.hidden_size,
                    ),
                    nn.Linear(
                        self.transformer.connector.config.hidden_size,
                        assert_size,
                    ),
                ]
            )
        else:
            raise ValueError(f"Unknown proj type: {self.proj_type}")



        if unify_type == "RQA":
            self.unify_model = RQA(
                num_queries=num_queries,
                hidden_size=self.llm.config.hidden_size,
                num_blocks=unify_num_blocks,
            )
        else:
            raise ValueError(f"Unknown unify type: {unify_type}")

        self.imgs_dtype = torch.float32

    def builder(self, cfg_dict):
        if isinstance(cfg_dict, dict):
            target_class = cfg_dict.pop("type")
            return target_class(**cfg_dict)
        else:
            return cfg_dict


    @property
    def llm(self):
        return self.lmm.language_model

    @property
    def device(self):
        return self.llm.device

    @property
    def dtype(self):
        return self.llm.dtype

    def train(self: T, mode: bool = True) -> T:
        super().train(mode=mode)
        if self.vae is not None:
            self.vae.train(mode=False)

        return self

    def latents_to_pixels_dcae(self, z):
        scaling_factor = self.vae.config.scaling_factor
        x_rec = self.vae.decode(z.to(self.vae.dtype) / scaling_factor)[0]
        return x_rec

    def prepare_forward_input(
        self,
        x,
        inputs_embeds=None,
        input_ids=None,
        attention_mask=None,
        past_key_values=None,
        mv_padding=False,
    ):
        b, l, _ = x.shape
        assert l > 0
        attention_mask = attention_mask.to(device=self.device, dtype=torch.bool)
        valid_len = attention_mask.sum(dim=1)
        attention_mask = torch.cat(
            [attention_mask, attention_mask.new_ones(b, l)], dim=1
        )
        position_ids = torch.cumsum(attention_mask, dim=1) - 1
        position_ids[position_ids < 0] = 0

        # prepare context
        if past_key_values is not None:
            output_embeds = x
            position_ids = position_ids[:, -l:]
        else:
            if inputs_embeds is None:
                input_ids = input_ids.to(self.device)
                inputs_embeds = self.llm.get_input_embeddings()(input_ids)

            if mv_padding:

                output_embeds = inputs_embeds.new_zeros(
                    (b, l + inputs_embeds.shape[1], inputs_embeds.shape[2])
                )
                for i in range(b):
                    output_embeds[i, : valid_len[i], :] = inputs_embeds[
                        i, : valid_len[i], :
                    ]
                    output_embeds[i, valid_len[i] : l + valid_len[i], :] = x[i, :, :]
                    attention_mask[i, : l + valid_len[i]] = 1
                    attention_mask[i, l + valid_len[i] :] = 0

            else:
                output_embeds = torch.cat([inputs_embeds, x], dim=1)

        inputs = dict(
            inputs_embeds=output_embeds.to(torch.bfloat16),
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )

        return inputs


    @torch.no_grad()
    def sample(
        self,
        prompts,
        images=None,
        cfg_scale=4.5,
        seed=None,
        height=512,
        width=512,
        times=1,
        return_traj=False,
        sampler=None,
    ):
        do_cfg = cfg_scale > 0.0
        if images == None:
            (
                prompt_embeds,
                prompt_attention_mask,
                neg_prompt_embeds,
                neg_prompt_attention_mask,
            ) = self.encode_prompt(prompts, do_cfg=do_cfg)
        else:
            raise NotImplementedError("sample with images not implemented yet")

        noise = torch.randn(
            [
                prompt_embeds.shape[0] * times, 
                self.vae_in_channel * 2,
                height // self.vae_compression, 
                width // self.vae_compression],
            generator=torch.Generator(device="cuda").manual_seed(seed),
            device=self.device,
            dtype=prompt_embeds.dtype,
        )

        
        if do_cfg:
            prompt_embeds = torch.cat(
                (times * [prompt_embeds] + times * [neg_prompt_embeds]), dim=0
            )
            pooled_prompt_embeds = torch.cat(
                (times * [prompt_attention_mask] + times * [neg_prompt_attention_mask]),
                dim=0,
            )
            latents = torch.cat([noise] * 2)
            model_fn = self.transformer
        else:
            latents = noise
            prompt_embeds = torch.cat(times * [prompt_embeds], dim=0)
            pooled_prompt_embeds = torch.cat(times * [prompt_attention_mask], dim=0)
            model_fn = self.transformer

        prompt_embeds = prompt_embeds.to(torch.bfloat16)
        pooled_prompt_embeds = pooled_prompt_embeds.to(torch.bfloat16)
        latents = latents.to(torch.bfloat16)

        
        cond = (prompt_embeds, pooled_prompt_embeds)

        
        if do_cfg:
            model_kwargs = dict(
                c=cond,
                cfg_scale=cfg_scale,
                cfg_interval=[0.0, 1.0],
            )
        else:
            model_kwargs = dict(c=cond)

        latents = sampler(latents, model_fn, **model_kwargs)
        if do_cfg:
            latents, _ = latents.chunk(2, dim=1)

        if latents.shape[0] > 10:
            latents = latents[1::2].reshape(-1, *latents.shape[2:])
        else:
            latents = latents.reshape(-1, *latents.shape[2:])

        latents = latents if return_traj else latents[-len(prompts) * times :]

        if return_traj:
            images = []
            for i in range(len(latents)):
                latent = latents[i : i + 1].to(self.device)
                image = self.latents_to_pixels(latent)
                images.append(image)
            images = torch.cat(images, dim=0)
            return images
        else:
            images = self.latents_to_pixels(latents.to(self.device))

        return images

    def prepare_text_conditions(
        self, input_prompts, do_cfg=False, cfg_prompt=None, **kwargs
    ):

        if cfg_prompt is None:
            cfg_prompt = self.prompt_template["CFG"]
        else:
            cfg_prompt = self.prompt_template["GENERATION"].format(
                input=cfg_prompt.strip()
            )
        cfg_prompt = self.prompt_template["INSTRUCTION"].format(input=cfg_prompt)
        if self.prompt_template.get("IMG_START_TOKEN_FOR_GENERATION", True):
            cfg_prompt += self.prompt_template["IMG_START_TOKEN"]

        prompts = []
        for prompt in input_prompts:
            prompt = self.prompt_template["GENERATION"].format(input=prompt)
            prompt = self.prompt_template["INSTRUCTION"].format(input=prompt)
            if self.prompt_template.get("IMG_START_TOKEN_FOR_GENERATION", True):
                prompt += self.prompt_template["IMG_START_TOKEN"]
            prompts.append(prompt)

        if do_cfg:
            prompts = prompts + len(prompts) * [cfg_prompt]

        inputs = self.tokenizer(
            prompts,
            add_special_tokens=True,
            return_tensors="pt",
            **kwargs,
        )

        return inputs

    def encode_prompt(self, input_prompts, do_cfg=True, inputs=None):

        if inputs is None:
            inputs = self.prepare_text_conditions(
                input_prompts,
                do_cfg=do_cfg,
                **dict(padding=True),
            ).to(self.device)
        else:
            inputs = inputs.to(self.device)

        input_ids = inputs.get("input_ids", None).squeeze(1)
        inputs_embeds = inputs.get("inputs_embeds", None)
        attention_mask = inputs.get("attention_mask", None).squeeze(1)

        if inputs_embeds is None and input_ids is not None:
            inputs_embeds = self.llm.get_input_embeddings()(input_ids)
        else:
            inputs_embeds = inputs_embeds.squeeze(1)

        bsz = attention_mask.shape[0]
        if do_cfg:
            assert bsz % 2 == 0

        new_inputs = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
        }
        hidden_states = self.unify_model(
            new_inputs, self.llm.model if hasattr(self.llm, "model") else self.llm, prepare_forward_input=self.prepare_forward_input
        )
        attention_mask = torch.ones(
            bsz, self.num_queries, device=self.device, dtype=torch.bool
        )

        if do_cfg:
            prompt_embeds = hidden_states[: bsz // 2]
            prompt_attention_mask = attention_mask[: bsz // 2]
            neg_prompt_embeds = hidden_states[bsz // 2 :]
            neg_prompt_attention_mask = attention_mask[bsz // 2 :]
        else:
            prompt_embeds = hidden_states
            prompt_attention_mask = attention_mask

        if do_cfg:
            return (
                prompt_embeds.to(self.imgs_dtype),
                prompt_attention_mask.to(torch.bool),
                neg_prompt_embeds.to(self.imgs_dtype),
                neg_prompt_attention_mask.to(torch.bool),
            )
        else:
            return (
                prompt_embeds.to(self.imgs_dtype),
                prompt_attention_mask.to(torch.bool),
                None,
                None,
            )


    