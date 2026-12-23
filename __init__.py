from .core.node_detailer import (
    CausalTileDetailer,
    CausalTileDetailerAdvanced,
    CausalTileDetailerCustom,
    CausalTileDetailerCustomAdvanced,
)
from .core.node_prompt import CausalTilePrompt
from .core.node_recommend_grid import CausalTileRecommendGrid
from .core.node_split import CausalTileSplit
from .llm.llm_image_to_prompt import LLMImageToPrompt, LLMMultiImageToPrompt
from .llm.llm_model_loader import LLMModelLoader
from .llm.server_routes import register_routes

NODE_CLASS_MAPPINGS = {
    "CausalTileSplit": CausalTileSplit,
    "CausalTileRecommendGrid": CausalTileRecommendGrid,
    "CausalTilePrompt": CausalTilePrompt,
    "CausalTileDetailer": CausalTileDetailer,
    "CausalTileDetailerAdvanced": CausalTileDetailerAdvanced,
    "CausalTileDetailerCustom": CausalTileDetailerCustom,
    "CausalTileDetailerCustomAdvanced": CausalTileDetailerCustomAdvanced,
    "LLMModelLoader": LLMModelLoader,
    "LLMImageToPrompt": LLMImageToPrompt,
    "LLMMultiImageToPrompt": LLMMultiImageToPrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CausalTileSplit": "CausalTile 拆图",
    "CausalTileRecommendGrid": "CausalTile 推荐网格",
    "CausalTilePrompt": "CausalTile 设置提示词",
    "CausalTileDetailer": "CausalTile 分块重绘",
    "CausalTileDetailerAdvanced": "CausalTile 分块重绘（高级）",
    "CausalTileDetailerCustom": "CausalTile 分块重绘（自定义）",
    "CausalTileDetailerCustomAdvanced": "CausalTile 分块重绘（自定义高级）",
    "LLMModelLoader": "LLM Model Loader",
    "LLMImageToPrompt": "LLM Image To Prompt",
    "LLMMultiImageToPrompt": "LLM Multi Image To Prompt",
}

WEB_DIRECTORY = "./web"

register_routes()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
