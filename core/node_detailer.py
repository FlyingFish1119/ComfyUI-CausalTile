from __future__ import annotations

import logging

import comfy.samplers

from .causal_core import (
    first_or_single,
    run_causal_detail,
    run_causal_detail_advanced,
    run_causal_detail_custom,
    run_causal_detail_custom_advanced,
)

LOGGER = logging.getLogger(__name__)


class CausalTileDetailer:
    """按 plan 顺序逐块裁剪视野框、原尺寸重绘并单向羽化贴回 latent 画布。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "tile_plan": ("CAUSAL_TILE_PLAN",),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "denoise": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01}),
                "first_denoise": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01}),
                "edge_denoise": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01}),
                "feather": ("INT", {"default": 16, "min": 0, "max": 256, "step": 4}),
                "noise_mask_feather": ("INT", {"default": 16, "min": 0, "max": 256, "step": 4}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "detail"
    CATEGORY = "CausalTile"

    def detail(self,
               latent,
               tile_plan,
               model,
               clip,
               negative_prompt,
               seed,
               steps,
               cfg,
               sampler_name,
               scheduler,
               denoise,
               first_denoise,
               edge_denoise,
               feather,
               noise_mask_feather):
        # 这一行打出来，说明 ComfyUI 已经把 model/clip 搬进显存、真的进了节点函数
        # 看不到这一行，就是卡在 ComfyUI 自己的模型加载阶段，跟本节点的逻辑无关
        print("[CausalTile] 节点已进入执行：模型与 LATENT 就绪", flush=True)
        plan = tile_plan
        samples = latent["samples"]

        final = run_causal_detail(
            latent_canvas=samples,
            plan=plan,
            model=model,
            clip=clip,
            negative_prompt=negative_prompt,
            seed=seed,
            steps=steps,
            cfg=cfg,
            sampler_name=sampler_name,
            scheduler=scheduler,
            denoise=denoise,
            first_denoise=first_denoise,
            edge_denoise=edge_denoise,
            feather=feather,
            noise_mask_feather=noise_mask_feather,
        )

        LOGGER.info(
            "CausalTileDetailer: 完成 %d 块, 输出 latent %s（对应 %dx%d 像素），解码交给下游节点",
            len(plan.tiles), tuple(final.shape), plan.width, plan.height,
        )
        return ({"samples": final},)


class CausalTileDetailerAdvanced:
    """基于 KSamplerAdvanced 的分块重绘节点，支持起止步数、加噪控制与残余噪声输出。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "tile_plan": ("CAUSAL_TILE_PLAN",),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "add_noise": (["enable", "disable"],),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "start_at_step": ("INT", {"default": 0, "min": 0, "max": 10000}),
                "first_start_step": ("INT", {"default": -1, "min": -1, "max": 10000}),
                "edge_start_step": ("INT", {"default": -1, "min": -1, "max": 10000}),
                "end_at_step": ("INT", {"default": 10000, "min": 0, "max": 10000}),
                "return_with_leftover_noise": (["disable", "enable"],),
                "feather": ("INT", {"default": 16, "min": 0, "max": 256, "step": 4}),
                "noise_mask_feather": ("INT", {"default": 16, "min": 0, "max": 256, "step": 4}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "detail"
    CATEGORY = "CausalTile"

    def detail(self,
               latent,
               tile_plan,
               model,
               clip,
               negative_prompt,
               add_noise,
               noise_seed,
               steps,
               cfg,
               sampler_name,
               scheduler,
               start_at_step,
               first_start_step,
               edge_start_step,
               end_at_step,
               return_with_leftover_noise,
               feather,
               noise_mask_feather):
        print("[CausalTile] 高级节点已进入执行：模型与 LATENT 就绪", flush=True)
        plan = tile_plan
        samples = latent["samples"]

        final = run_causal_detail_advanced(
            latent_canvas=samples,
            plan=plan,
            model=model,
            clip=clip,
            negative_prompt=negative_prompt,
            add_noise=add_noise,
            noise_seed=noise_seed,
            steps=steps,
            cfg=cfg,
            sampler_name=sampler_name,
            scheduler=scheduler,
            start_at_step=start_at_step,
            first_start_step=first_start_step,
            edge_start_step=edge_start_step,
            end_at_step=end_at_step,
            return_with_leftover_noise=return_with_leftover_noise,
            feather=feather,
            noise_mask_feather=noise_mask_feather,
        )

        LOGGER.info(
            "CausalTileDetailerAdvanced: 完成 %d 块, 输出 latent %s（对应 %dx%d 像素），解码交给下游节点",
            len(plan.tiles), tuple(final.shape), plan.width, plan.height,
        )
        return ({"samples": final},)


class CausalTileDetailerCustom:
    """基于 SamplerCustom 的分块重绘节点，接入自定义 SAMPLER 与 SIGMAS。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "tile_plan": ("CAUSAL_TILE_PLAN",),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "add_noise": ("BOOLEAN", {"default": True}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS",),
                "feather": ("INT", {"default": 16, "min": 0, "max": 256, "step": 4}),
                "noise_mask_feather": ("INT", {"default": 16, "min": 0, "max": 256, "step": 4}),
            },
            "optional": {
                "first_sigmas": ("SIGMAS",),
                "edge_sigmas": ("SIGMAS",),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "detail"
    CATEGORY = "CausalTile"

    def detail(self,
               latent,
               tile_plan,
               model,
               clip,
               negative_prompt,
               add_noise,
               noise_seed,
               cfg,
               sampler,
               sigmas,
               feather,
               noise_mask_feather,
               first_sigmas=None,
               edge_sigmas=None):
        print("[CausalTile] 自定义采样节点已进入执行：模型与 LATENT 就绪", flush=True)
        plan = tile_plan
        samples = latent["samples"]

        final = run_causal_detail_custom(
            latent_canvas=samples,
            plan=plan,
            model=model,
            clip=clip,
            negative_prompt=negative_prompt,
            add_noise=add_noise,
            noise_seed=noise_seed,
            cfg=cfg,
            sampler=sampler,
            sigmas=sigmas,
            feather=feather,
            noise_mask_feather=noise_mask_feather,
            first_sigmas=first_sigmas,
            edge_sigmas=edge_sigmas,
        )

        LOGGER.info(
            "CausalTileDetailerCustom: 完成 %d 块, 输出 latent %s（对应 %dx%d 像素），解码交给下游节点",
            len(plan.tiles), tuple(final.shape), plan.width, plan.height,
        )
        return ({"samples": final},)


class CausalTileDetailerCustomAdvanced:
    """基于 SamplerCustomAdvanced 的分块重绘节点，支持 GUIDER/NOISE 等单值复用或逐块列表输入。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "tile_plan": ("CAUSAL_TILE_PLAN",),
                "noise": ("NOISE",),
                "guider": ("GUIDER",),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS",),
                "feather": ("INT", {"default": 16, "min": 0, "max": 256, "step": 4}),
                "noise_mask_feather": ("INT", {"default": 16, "min": 0, "max": 256, "step": 4}),
            },
            "optional": {
                "first_sigmas": ("SIGMAS",),
                "edge_sigmas": ("SIGMAS",),
            },
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_IS_LIST = (False,)
    FUNCTION = "detail"
    CATEGORY = "CausalTile"

    def detail(self,
               latent,
               tile_plan,
               noise,
               guider,
               sampler,
               sigmas,
               feather,
               noise_mask_feather,
               first_sigmas=None,
               edge_sigmas=None):
        print("[CausalTile] 自定义高级采样节点已进入执行：引导器与 LATENT 就绪", flush=True)
        latent_obj = first_or_single(latent)
        plan = first_or_single(tile_plan)
        feather_val = int(first_or_single(feather, 16))
        noise_mask_feather_val = int(first_or_single(noise_mask_feather, 16))
        first_sigmas_val = first_or_single(first_sigmas)
        edge_sigmas_val = first_or_single(edge_sigmas)
        samples = latent_obj["samples"]

        final = run_causal_detail_custom_advanced(
            latent_canvas=samples,
            plan=plan,
            noise=noise,
            guider=guider,
            sampler=sampler,
            sigmas=sigmas,
            feather=feather_val,
            noise_mask_feather=noise_mask_feather_val,
            first_sigmas=first_sigmas_val,
            edge_sigmas=edge_sigmas_val,
        )

        LOGGER.info(
            "CausalTileDetailerCustomAdvanced: 完成 %d 块, 输出 latent %s（对应 %dx%d 像素），解码交给下游节点",
            len(plan.tiles), tuple(final.shape), plan.width, plan.height,
        )
        return ({"samples": final},)
