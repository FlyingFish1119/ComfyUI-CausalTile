# ComfyUI-CausalTile

一个给 ComfyUI 用的大图分块重绘节点。

大图切块重绘时，常见做法是把图切成一堆独立的小块各画各的，画完再拼回去——重绘幅度一拉高，接缝、色差、光影错位就全出来了。**CausalTile** 换了个思路：严格按**从左到右、从上到下**的顺序挨个重绘，画当前块时，只把**左边和上边刚刚画好**的区域拉进视野当参考，右边和下边还没轮到的旧图一律不带进来。全程在 Latent 里裁剪、采样、羽化贴回，最后统一解码。

![ComfyUI](https://img.shields.io/badge/ComfyUI-custom%20node-1f425f?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

## 效果预览

<p align="center">
  <img src="workflow/CausalTile_preview.png" width="100%" alt="平涂插画示例"><br>
  <sub><b>平涂插画</b> · 7680 × 4320 · 5 × 9 = 45 块</sub>
</p>

<table>
  <tr>
    <td align="center" valign="top" width="50%">
      <img src="workflow/CausalTile_preview_realistic.png" width="100%" alt="写实画面示例"><br>
      <sub><b>写实画面</b> · 5760 × 4320 · 5 × 7 = 35 块</sub>
    </td>
    <td align="center" valign="top" width="50%">
      <img src="workflow/CausalTile_preview_cyberpunk.png" width="100%" alt="赛博朋克示例"><br>
      <sub><b>赛博朋克</b> · 3072 × 3072 · 5 × 5 = 25 块</sub>
    </td>
  </tr>
</table>

> 上面三张都是直接跑出来的缩略图（原图分别为 7680×4320、5760×4320、3072×3072），PNG 里嵌了完整工作流，拖进 ComfyUI 就能还原；也可以直接导入仓库里的 [`workflow/CausalTile.json`](workflow/CausalTile.json)。

## 为什么这么做

常规切块重绘（比如 `DetailerForEach` 那套）拉高分辨率时，通常容易踩三个坑：

1. **各块互不知情**：相邻两块各算各的，重绘幅度稍微大一点，跨块的线条、色调、光影就会脱节。
2. **一直在参考旧底图**：哪怕扩了重叠区，裁出来的还是没重绘过的原图，后面画的块根本不知道前面已经改成了什么样。
3. **四面外扩反而拖后腿**：往四周扩视野会把右边和下边还没重绘的糊底图一起送进采样器，白占显存不说，还会把旧质感带进当前块。

CausalTile 的处理方式很直接：

```text
┌─────────────────────────────────────────┐
│  view_box（实际送进采样器的视野）          │
│  左、上都是刚重绘好的最新内容，权重为 0     │
│                                         │
│            ┌──────┬─────────────────────┤
│            │ 羽化 │                     │
├────────────┼──────┼─────────────────────┤
│            │ 0→1  │      tile_box       │
│            │ 过渡 │    （基础网格块）     │
│            │      │                     │
│            │      │     paint_box       │
│            │      │  （实际重绘区域）     │
└────────────┴──────┴─────────────────────┘
```

- **按行接力**：从 `(0, 0)` 开始，从左到右、从上到下逐块采样。每画完一块就立刻按权重混回主 Latent 画布，下一块直接从更新后的画布上裁视野，保证参考到的永远是最新结果。
- **只向左上扩**：
  - `tile_box`：按 `rows × columns` 均分出来的基础网格块。
  - `paint_box`：在 `tile_box` 基础上向左、向上扩出重叠区（`overlap_ratio`），用于接缝融合；首行不向上扩，首列不向左扩。
  - `view_box`：在 `paint_box` 基础上继续向左、向上按 `view_factor` 拉伸视野，给采样器留足上下文；右、下边界永远卡死在当前块边缘。
- **单向羽化**：左、上侧的纯参考区权重为 `0`，进入 `paint_box` 后在羽化宽度内线性过渡到 `1`；右、下边不做羽化，留给后面的块去覆盖，每条接缝只融合一次。
- **全程 Latent 空间**：拆图时会自动向 `VAE` 读取空间压缩倍数（优先 `spacial_compression_decode()`，其次 `downscale_ratio`，兜底 `8`），除不尽的尺寸自动在右、下边缘复制补齐，全部块算完再裁回原尺寸。兼容 4D 图像 Latent `[B, C, H, W]` 和 5D 视频 Latent `[B, C, T, H, W]`，最后交给外部节点统一解码，避免分块独立解码带来的色差。

## 安装

进到 ComfyUI 的 `custom_nodes` 目录克隆下来，重启 ComfyUI 即可：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/FlyingFish1119/ComfyUI-CausalTile.git
```

安装后在右键菜单的 **`CausalTile`** 分类下就能找到所有节点。不需要额外装依赖，直接用 ComfyUI 环境自带的 `torch`、`Pillow`、`requests`（和 `aiohttp`）。

## 推荐连线

```text
  [底图]
    ├──> CausalTile 拆图 ──> tile_plan ──> CausalTile 设置提示词 ──> plan ─┐
    │          ↑ vae（只用来读压缩倍数）                                    │
    │                                                                      │
    └──> VAE Encode (Tiled) ──> latent ─────────────────────────────┐      │
                                                                    ↓      ↓
  [model] ──> Differential Diffusion ───────────────────> CausalTile 分块重绘（或高级版）
                                                                    │
                                                                    ↓ latent
                                                           VAE Decode (Tiled) ──> 最终图像
```

上手前注意三件事：

1. **放大要放在拆图前面**：节点内部不做缩放，直接按输入图当前的分辨率切块采样。想出大图，先把底图用放大节点（如 `Upscale Image (using Model)`、`ImageScale`）拉到目标尺寸，再同时连给 `CausalTile 拆图` 和 `VAE Encode (Tiled)`。
2. **编解码用 Tiled VAE**：大图显存吃紧，建议用 `VAE Encode (Tiled)` 和 `VAE Decode (Tiled)`。连到 `CausalTile 拆图` 上的 `vae` 只用来读压缩倍数，不会跑编解码。
3. **模型后面串一个 `Differential Diffusion`**：这是 ComfyUI 内置节点，串在 `model` 进入重绘节点之前，单向羽化的 `noise_mask` 才能按连续权重平滑过渡，而不是硬切。

## 节点说明

### 1. `CausalTile 拆图` (`CausalTileSplit`)

负责算分块几何规划，并把每一块的视野图裁出来（裁的是带左、上上下文的 `view_box`，方便直接喂给 VLM 反推每块的局部提示词）。

| 参数 | 类型 / 默认值 | 说明 |
| --- | --- | --- |
| `image` | `IMAGE` | 待重绘底图（需已放大到目标分辨率） |
| `vae` | `VAE` | 仅用于读取像素到 Latent 的空间压缩倍数 |
| `rows` / `columns` | `INT`，默认 `4` (`1~16`) | 网格切分的行数与列数 |
| `overlap_ratio` | `FLOAT`，默认 `0.2` (`0.0~1.0`) | `paint_box` 向左、向上延伸的重叠比例，内部按压缩倍数向上对齐 |
| `view_factor` | `FLOAT`，默认 `2.0` (`1.0~4.0`) | `view_box` 相对 `paint_box` 向左、向上拉伸的视野倍数（触及画布边界截断到 `0`） |
| `mark_box` | `view_box` / `paint_box` / `tile_box`，默认 `view_box` | （可选）`marked_images` 中实线方框标记的框类型 |
| `mark_color` | `red` / `green` / `blue` / `yellow` / `cyan` / `magenta`，默认 `red` | （可选）`marked_images` 实线方框的颜色 |
| `mark_width` | `INT`，默认 `0` (`0~64`) | （可选）方框线宽；`0` 表示按画布长边自适应 |

**输出**：`tile_plan` (`CAUSAL_TILE_PLAN`)、`tile_images` (`IMAGE` 列表，行优先顺序)、`marked_images` (`IMAGE` 列表，按相同顺序在原图上画框标记对应分块)。

---

### 2. `CausalTile 设置提示词` (`CausalTilePrompt`)

把提示词写进分块规划里（会返回新的 `plan`，不改原对象）。

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `plan` | `CAUSAL_TILE_PLAN` | 来自 `CausalTile 拆图` |
| `prompts` | `STRING` | 支持单条字符串（全图共用）或字符串列表（长度需等于 `rows × columns`，按行优先一一对应） |

---

### 3. `CausalTile 分块重绘` (`CausalTileDetailer`)

基于常规 `KSampler` 的逐块重绘节点，适合大多数直接按 `denoise` 控制重绘幅度的工作流。单次运行内相同提示词的 CLIP 编码结果会自动缓存复用。

| 参数 | 类型 / 默认值 | 说明 |
| --- | --- | --- |
| `latent` | `LATENT` | 外部编码好的底图 Latent；尺寸与规划画布不一致时会自动在右、下补齐或裁切，跑完裁回原尺寸 |
| `tile_plan` | `CAUSAL_TILE_PLAN` | 来自 `CausalTile 设置提示词` |
| `model` / `clip` | `MODEL` / `CLIP` | 采样模型与文本编码器 |
| `negative_prompt` | `STRING` | 反向提示词 |
| `seed` / `steps` / `cfg` / `sampler_name` / `scheduler` | 同常规采样器 | 第 `k` 块（从 `0` 起算）实际使用的种子为 `seed + k` |
| `denoise` | `FLOAT`，默认 `0.35` | 内部块（`row > 0` 且 `col > 0`，左、上均有参考）的重绘幅度 |
| `first_denoise` | `FLOAT`，默认 `-1.0` | 首块 `(0, 0)` 的重绘幅度（没有任何已重绘参考）；填负数时跟随 `denoise` |
| `edge_denoise` | `FLOAT`，默认 `-1.0` | 首行和首列边缘块的重绘幅度（只有单侧参考）；填负数时跟随 `denoise` |
| `feather` | `INT`，默认 `16` (`0~256`) | 采样结果贴回主画布时，左、上交界处的线性过渡宽度（单位：图像像素） |
| `noise_mask_feather` | `INT`，默认 `16` (`0~256`) | 送进采样器的 `noise_mask` 在左、上交界处的羽化宽度（单位：图像像素） |

> `feather` 和 `noise_mask_feather` 在内部都会换算成 Latent 像素，上限自动卡在重叠区宽度以内，避免侵蚀基础块内部。如果想拉大羽化宽度，把拆图节点的 `overlap_ratio` 一起调大就行。

---

### 4. `CausalTile 分块重绘（高级）` (`CausalTileDetailerAdvanced`)

基于 ComfyUI `KSampler (Advanced)` 的逐块重绘节点。切块顺序、视野裁剪、提示词缓存、单向羽化贴回全部和基础版一致，区别在于把重绘控制换成了高级采样器的起止步数和加噪开关——适合需要多段采样接力、换模型/Refiner 分步去噪，或者想精确控制 `start_at_step` / `end_at_step` 的工作流。

| 参数 | 类型 / 默认值 | 说明 |
| --- | --- | --- |
| `add_noise` | `enable` / `disable`，默认 `enable` | 是否给当前块注入随机噪声；接在上一段留了残余噪声的 Latent 后面时选 `disable` |
| `noise_seed` | `INT`，默认 `0` | 基础随机种子，第 `k` 块实际使用 `noise_seed + k` |
| `start_at_step` | `INT`，默认 `0` | 内部块（`row > 0` 且 `col > 0`）的起始采样步数（固定按完整噪声表 `denoise = 1.0` 截取） |
| `first_start_step` | `INT`，默认 `-1` | 首块 `(0, 0)` 的起始步数；填 `-1` 时跟随 `start_at_step` |
| `edge_start_step` | `INT`，默认 `-1` | 首行、首列边缘块的起始步数；填 `-1` 时跟随 `start_at_step` |
| `end_at_step` | `INT`，默认 `10000` | 结束采样步数（大于等于 `steps` 时跑完最后一步） |
| `return_with_leftover_noise` | `disable` / `enable`，默认 `disable` | 提前结束步数时是否保留残余噪声；`disable` 强制完整去噪，`enable` 保留噪声交给下游继续采 |

其余参数（`latent`、`tile_plan`、`model`、`clip`、`negative_prompt`、`steps`、`cfg`、`sampler_name`、`scheduler`、`feather`、`noise_mask_feather`）和基础版完全相同。

---

### 5. `CausalTile 分块重绘（自定义）` (`CausalTileDetailerCustom`)

基于 ComfyUI `SamplerCustom` 的逐块重绘节点。切块顺序、视野裁剪、提示词缓存与单向羽化贴回与前两版一致，采样器与噪声表改为从外部直接接入 `SAMPLER` 与 `SIGMAS`，方便搭配第三方自定义采样器（如 Clownshark / RES4LYF）、自定义调度器与 `SplitSigmas` 等节点使用。

| 参数 | 类型 / 默认值 | 说明 |
| --- | --- | --- |
| `add_noise` | `BOOLEAN`，默认 `True` | 是否给当前块注入随机噪声；接在带残余噪声的 Latent 后面时设为 `False` |
| `noise_seed` | `INT`，默认 `0` | 基础随机种子，第 `k` 块实际使用 `noise_seed + k` |
| `cfg` | `FLOAT`，默认 `8.0` | CFG 引导强度 |
| `sampler` | `SAMPLER` | 外部传入的自定义采样器对象（如 `KSamplerSelect` 或第三方采样器节点输出） |
| `sigmas` | `SIGMAS` | 内部块（`row > 0` 且 `col > 0`）使用的噪声调度表 |
| `first_sigmas` | `SIGMAS`（可选） | 首块 `(0, 0)` 专用噪声调度表；不连时跟随 `sigmas` |
| `edge_sigmas` | `SIGMAS`（可选） | 首行、首列边缘块专用噪声调度表；不连时跟随 `sigmas` |

其余参数（`latent`、`tile_plan`、`model`、`clip`、`negative_prompt`、`feather`、`noise_mask_feather`）和基础版完全相同。

---

### 6. `CausalTile 分块重绘（自定义高级）` (`CausalTileDetailerCustomAdvanced`)

基于 ComfyUI `SamplerCustomAdvanced` 的逐块重绘节点。节点本身不绑定 `model` / `clip` / `cfg`，而是直接接收外部构造好的 `GUIDER`（以及 `NOISE`、`SAMPLER`、`SIGMAS`）：**传 1 个就全图复用，传与分块数相等的列表就按行优先逐块一一对应**，完全不关心外部引导器如何构造（如 `BasicGuider`、`CFGGuider`、`DualCFGGuider`、`PerpNegGuider` 或任意第三方 Guider 插件）。执行前会一次性校验各列表长度，不匹配时立即报错，不会采到中途才中断。

| 参数 | 类型 / 默认值 | 说明 |
| --- | --- | --- |
| `latent` | `LATENT` | 外部编码好的底图 Latent |
| `tile_plan` | `CAUSAL_TILE_PLAN` | 来自 `CausalTile 拆图`（无需经过设置提示词） |
| `noise` | `NOISE` | 支持单个（复用时对副本自动做 `seed + k` 偏移，不改动原对象）或与分块数等长的 `NOISE` 列表（逐块原样使用） |
| `guider` | `GUIDER` | 支持单个（全图复用）或与分块数等长的 `GUIDER` 列表（按行优先每块一个） |
| `sampler` | `SAMPLER` | 外部自定义采样器对象（支持单个或与分块数等长的列表） |
| `sigmas` | `SIGMAS` | 内部块（`row > 0` 且 `col > 0`）使用的噪声调度表（支持单个或与分块数等长的列表） |
| `first_sigmas` | `SIGMAS`（可选） | 首块 `(0, 0)` 专用噪声调度表；不连时跟随 `sigmas` |
| `edge_sigmas` | `SIGMAS`（可选） | 首行、首列边缘块专用噪声调度表；不连时跟随 `sigmas` |
| `feather` / `noise_mask_feather` | `INT`，默认 `16` | 单向羽化贴回宽度与 `noise_mask` 羽化宽度 |

---

### 附：LLM 局部提示词反推节点

仓库里顺带配了两个可选辅助节点（用法见 `workflow/CausalTile.json`）：

- **`LLM Model Loader`**：填 OpenAI 兼容接口的 `base_url`、`api_key`（支持 `env:环境变量名`），点节点上的「刷新模型列表」按钮可直接拉取可用模型。
- **`LLM Image To Prompt`**：把 `CausalTile 拆图` 输出的 `tile_images` 并发发给多模态模型反推各块局部提示词，输出直接连给 `CausalTile 设置提示词`。如果整图用同一条提示词，这两个节点可以不接。

## License

[MIT](LICENSE)
