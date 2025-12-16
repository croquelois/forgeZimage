# forgeZimage

ZImage implementation for Forge

## Installation

1) clone `git clone git@github.com:lllyasviel/stable-diffusion-webui-forge.git`
2) go inside `cd stable-diffusion-webui-forge`
3) inside your forge root directory, apply the patch: `git apply forge.patch` it will modify `backend/loader.py`, `backend/modules/k_prediction.py`
4) add `huggingface/Tongyi-MAI` directory inside `backend/huggingface`
5) add `diffusion_engine/zimage.py` file inside `backend/diffusion_engine`
6) add `nn/llama.py` and `nn/lumina.py` files inside `backend/nn`
7) add `text_processing/qwen3_engine.py` file inside `backend/text_processing`
8) add `patch_huggingface_guess.py` file inside `backend`

## Result

![forge](forge.png)

![cthulhu](cthulhu.png)

## Credit

first @lllyasviel of course for https://github.com/lllyasviel/stable-diffusion-webui-forge

It is mostly based on the implementation from:
- @Haoming02 in https://github.com/Haoming02/sd-webui-forge-classic
- @maybleMyers in https://github.com/maybleMyers/chromaforge

who themselves use ComfyUI and Huggingface as source of truth and inspiration


