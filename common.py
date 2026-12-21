# common.py
import os
# transformers 5 turns on Hub kernels by default and then fails when the `kernels` package is missing
# (and the Qwen3.5 kernel needs triton, which Windows lacks). Off for every model we load; older transformers ignore it.
os.environ.setdefault("USE_HUB_KERNELS", "0")
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


def is_legacy_qwen(model_name):
    """Qwen2-VL / Qwen2.5-VL: inputs are built with qwen_vl_utils (the setup all old results used)."""
    return "Qwen2-VL" in model_name or "Qwen2.5-VL" in model_name


def load_model(model_name="Qwen/Qwen2-VL-2B-Instruct",
               min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28, load_4bit=False, load_8bit=False, lora=""):
    """Qwen2-VL (transformers 4.45 works), Qwen2.5-VL (transformers >= 4.49, README 1), or any newer
    image-text-to-text model through AutoModelForImageTextToText (Qwen3-VL, Qwen3.5, ...: transformers 5, README 1.2).
    load_4bit / load_8bit: quantized weights (bitsandbytes) so the model fits on the GPU.
    lora: folder of a LoRA adapter from train_judge_lora.py (needs peft); empty = the original model."""
    print(f"Loading model: {model_name}{' (4-bit)' if load_4bit else ' (8-bit)' if load_8bit else ''} ...", flush=True)
    if "Qwen2.5-VL" in model_name:
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass  # transformers >= 4.49
    elif "Qwen2-VL" in model_name:
        ModelClass = Qwen2VLForConditionalGeneration
    else:
        from transformers import AutoModelForImageTextToText as ModelClass
    kw = {"torch_dtype": torch.bfloat16, "device_map": {"": 0} if torch.cuda.is_available() else "cpu"}
    if not is_legacy_qwen(model_name):
        # transformers 5 downloads "hub kernels" (fast GPU code) when the `kernels` package is installed; the one
        # for Qwen3.5 needs triton, which Windows does not have. The plain PyTorch code gives the same results.
        kw["use_kernels"] = False
    if load_4bit or load_8bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
                                     if load_4bit else BitsAndBytesConfig(load_in_8bit=True))
    model = ModelClass.from_pretrained(model_name, **kw)
    if lora:
        from peft import PeftModel
        print(f"Adding LoRA adapter: {lora}", flush=True)
        model = PeftModel.from_pretrained(model, lora)
    # We always decode greedily (do_sample=False); the checkpoints ship sampling settings that only trigger a
    # "temperature is set ... only used in sample-based generation" warning on every call. Greedy output is unchanged.
    for attr in ("temperature", "top_p", "top_k"):
        if hasattr(model.generation_config, attr):
            setattr(model.generation_config, attr, None)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    if is_legacy_qwen(model_name):
        processor = AutoProcessor.from_pretrained(model_name, min_pixels=min_pixels, max_pixels=max_pixels)
    else:
        processor = AutoProcessor.from_pretrained(model_name)
        ip = getattr(processor, "image_processor", None)
        size = getattr(ip, "size", None)
        # Qwen3-VL / Qwen3.5: same pixel budget as the Qwen2.5-VL runs (--min_pixels / --max_pixels).
        # transformers 5 stores size as a SizeDict, which is NOT a dict: before 2026-12-21 this check used
        # isinstance(size, dict), so the cap was silently skipped and images went in at full resolution.
        if size is not None and getattr(size, "shortest_edge", None) is not None or (
                isinstance(size, dict) and "shortest_edge" in size):
            ip.size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}
            from PIL import Image
            grid = ip(images=[Image.new("RGB", (4000, 3000), "gray")], return_tensors="pt")["image_grid_thw"]
            n_patch = int(grid.prod())
            merge = getattr(ip, "merge_size", 2) or 2
            patch = getattr(ip, "patch_size", 16) or 16
            print(f"Image cap: a 4000x3000 image -> {n_patch // (merge * merge)} image tokens "
                  f"(max_pixels {max_pixels})", flush=True)
            if n_patch * patch * patch > 1.1 * max_pixels:
                raise RuntimeError(f"--max_pixels {max_pixels} is not applied by {type(ip).__name__} "
                                   f"({n_patch} patches); images would go in at full size and use too much memory")
        processor._new_api = True
    print(f"Model loaded. Device: {model.device}", flush=True)
    return model, processor


# Which token spellings count as "Yes" / "No" for the first generated token.
# The model's first token is "Yes"/"No" WITHOUT a leading space (verified by
# an old diagnostic script: 100/100 first tokens were "Yes" or "No").
# "space" is the old (buggy) setting, kept only to reproduce old results.
TOKEN_MODES = {
    "nospace": (["Yes"], ["No"]),
    "space": ([" Yes"], [" No"]),
    "lse": (["Yes", " Yes"], ["No", " No"]),
}


@torch.no_grad()
def p_yes(model, inputs, yes_ids, no_ids):
    """P(Yes) of the first answer token, Yes vs No only (used by --yes_threshold and calibrate_yes_threshold.py)."""
    logits = model(**inputs).logits[0, -1].float()
    ly = torch.logsumexp(logits[yes_ids], 0)
    ln = torch.logsumexp(logits[no_ids], 0)
    return torch.sigmoid(ly - ln).item()


def get_yes_no_token_ids(processor, mode="nospace"):
    """Return (yes_ids, no_ids) as lists of token ids."""
    if mode not in TOKEN_MODES:
        raise ValueError(f"unknown token mode: {mode} (choose from {list(TOKEN_MODES)})")
    yes_words, no_words = TOKEN_MODES[mode]
    tok = processor.tokenizer
    yes_ids = [tok(w, add_special_tokens=False).input_ids[0] for w in yes_words]
    no_ids = [tok(w, add_special_tokens=False).input_ids[0] for w in no_words]
    return yes_ids, no_ids


def yes_no_logits(last_logits, yes_ids, no_ids):
    """Combine logits of all Yes / No spellings with logsumexp (a single id -> its own logit).
    Keeps the autograd graph, so the PGD attack can use it too."""
    logit_yes = torch.logsumexp(last_logits[yes_ids].float(), dim=0)
    logit_no = torch.logsumexp(last_logits[no_ids].float(), dim=0)
    return logit_yes, logit_no


def parse_answer(output_text):
    text = output_text.strip().lower()
    if text.startswith("yes"):
        return "Yes"
    elif text.startswith("no"):
        return "No"
    elif "yes" in text and "no" not in text:
        return "Yes"
    elif "no" in text and "yes" not in text:
        return "No"
    else:
        return "Unclear"


def build_inputs(processor, image_path, question, device):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image_path},
        {"type": "text", "text": question},
    ]}]
    if getattr(processor, "_new_api", False):
        # newer models: the processor loads and resizes the image itself; enable_thinking=False makes Qwen3.5
        # answer at once (its template then adds an empty think block), so the first new token is Yes / No
        from PIL import Image
        messages[0]["content"][0] = {"type": "image", "image": Image.open(image_path).convert("RGB")}
        return processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                             return_tensors="pt", enable_thinking=False).to(device)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt"
    ).to(device)
    return inputs


@torch.no_grad()
def generate_with_pixel_values(model, processor, inputs, pixel_values, max_new_tokens=10):
    if getattr(processor, "_new_api", False):
        generated_ids = model.generate(**{**inputs, "pixel_values": pixel_values}, max_new_tokens=max_new_tokens,
                                       do_sample=False)
    else:
        generated_ids = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=inputs.image_grid_thw,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0]
    return output_text
