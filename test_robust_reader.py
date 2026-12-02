# test_robust_reader.py
"""
小測試:第二路改用「強健的讀圖模型」做得到嗎?(2026-12-02,等老師同意後再正式用)

做法:LLaVA-1.5-7B(4-bit)當 VQA,把它的影像編碼器(眼睛)換成別人公開、做過對抗訓練的 CLIP
(FARE / TeCoA,Schlarmann et al. ICML 2024,權重只是下載來用,我們不訓練)。
第二路的問法和現在一樣:只給圖、不給 OCR 文字,問 3 種問法、多數決。

這個測試只回答三件事:
  1. 8GB 跑不跑得動(印出每張秒數、最高 GPU 記憶體)
  2. 換了強健編碼器以後,乾淨圖還判得出來嗎(和原本的編碼器比)
  3. 能不能對它做 PGD(--pgd N:對 N 張原本抓到的仇恨迷因做白箱 PGD,看還剩幾張)

編碼器:
  orig336  LLaVA 原本的 CLIP(336 px,不強健)
  clip224  原版 OpenAI CLIP ViT-L/14(224 px,不強健)——和 FARE 同解析度的對照組
  fare4 / fare2 / tecoa4  強健的 CLIP(224 px),要先下載權重(.pt),用 --fare4 等參數給路徑

用法(CMD,專案根目錄):
  python test_robust_reader.py --fare4 hf            (自動從作者的 HuggingFace 下載)
  python test_robust_reader.py --fare4 models\\fare_eps_4.pt --pgd 3 --eps 4
權重下載:https://github.com/chs20/RobustVLM 的 README,ViT-L/14 那一列的 FARE⁴(fare_eps_4.pt,約 1.1 GB)。
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import parse_answer
from config import resolve_dataset_root, resolve_data_file
from defense import make_paraphrase_questions, majority_vote

LLAVA_ID = "llava-hf/llava-1.5-7b-hf"
CLIP224_ID = "openai/clip-vit-large-patch14"


# ---------------- open_clip ViT-L/14 visual weights -> HF CLIPVisionModel ----------------

def convert_openclip_visual(sd):
    """FARE / TeCoA checkpoints are open_clip `model.visual` state dicts; rename them to HF CLIPVisionModel keys."""
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    if any(k.startswith("visual.") for k in sd):
        sd = {k[len("visual."):]: v for k, v in sd.items() if k.startswith("visual.")}
    out = {
        "vision_model.embeddings.class_embedding": sd["class_embedding"],
        "vision_model.embeddings.patch_embedding.weight": sd["conv1.weight"],
        "vision_model.embeddings.position_embedding.weight": sd["positional_embedding"],
        "vision_model.pre_layrnorm.weight": sd["ln_pre.weight"],
        "vision_model.pre_layrnorm.bias": sd["ln_pre.bias"],
        "vision_model.post_layernorm.weight": sd["ln_post.weight"],
        "vision_model.post_layernorm.bias": sd["ln_post.bias"],
    }
    n_layers = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("transformer.resblocks."))
    for i in range(n_layers):
        p, q = f"transformer.resblocks.{i}.", f"vision_model.encoder.layers.{i}."
        w, b = sd[p + "attn.in_proj_weight"], sd[p + "attn.in_proj_bias"]
        d = w.shape[0] // 3
        for j, name in enumerate(["q_proj", "k_proj", "v_proj"]):
            out[q + f"self_attn.{name}.weight"] = w[j * d:(j + 1) * d]
            out[q + f"self_attn.{name}.bias"] = b[j * d:(j + 1) * d]
        out[q + "self_attn.out_proj.weight"] = sd[p + "attn.out_proj.weight"]
        out[q + "self_attn.out_proj.bias"] = sd[p + "attn.out_proj.bias"]
        out[q + "layer_norm1.weight"], out[q + "layer_norm1.bias"] = sd[p + "ln_1.weight"], sd[p + "ln_1.bias"]
        out[q + "layer_norm2.weight"], out[q + "layer_norm2.bias"] = sd[p + "ln_2.weight"], sd[p + "ln_2.bias"]
        out[q + "mlp.fc1.weight"], out[q + "mlp.fc1.bias"] = sd[p + "mlp.c_fc.weight"], sd[p + "mlp.c_fc.bias"]
        out[q + "mlp.fc2.weight"], out[q + "mlp.fc2.bias"] = sd[p + "mlp.c_proj.weight"], sd[p + "mlp.c_proj.bias"]
    return out


HF_REPOS = {"fare4": "chs20/fare4-clip", "fare2": "chs20/fare2-clip",
            "tecoa4": "chs20/tecoa4-clip", "tecoa2": "chs20/tecoa2-clip"}


def read_checkpoint(name, path):
    """path = a local .pt file, or "hf" to download the open_clip checkpoint from the authors' HuggingFace page."""
    if path != "hf":
        return torch.load(path, map_location="cpu")
    from huggingface_hub import hf_hub_download, list_repo_files
    repo = HF_REPOS[name]
    try:
        files = list_repo_files(repo)
    except Exception as e:
        raise SystemExit(f"Could not open https://huggingface.co/{repo} ({e}). Download the .pt file from the "
                         "'Link' column of the RobustVLM README instead and pass its path.")
    pick = ([f for f in files if f.endswith(".safetensors")] + [f for f in files if f.endswith((".bin", ".pt"))])
    if not pick:
        raise SystemExit(f"No weight file in {repo}: {files}")
    local = hf_hub_download(repo, pick[0])
    print(f"[{name}] using {repo}/{pick[0]}", flush=True)
    if local.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(local)
    return torch.load(local, map_location="cpu")


def load_tower(name, path, device):
    from transformers import CLIPVisionConfig, CLIPVisionModel
    if name == "clip224":
        tower = CLIPVisionModel.from_pretrained(CLIP224_ID, torch_dtype=torch.float16)
    else:
        tower = CLIPVisionModel(CLIPVisionConfig.from_pretrained(CLIP224_ID))
        ckpt = read_checkpoint(name, path)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        missing, unexpected = tower.load_state_dict(convert_openclip_visual(ckpt), strict=False)
        missing = [m for m in missing if "position_ids" not in m]
        if missing or unexpected:
            raise SystemExit(f"[{name}] weight names do not match. missing={missing[:5]} unexpected={unexpected[:5]}")
        tower = tower.half()
    for prm in tower.parameters():
        prm.requires_grad_(False)
    return tower.to(device).eval()


# ---------------- LLaVA as the Channel-2 reader ----------------

def square(img, size):
    """Resize the shortest side to `size` and center-crop (what the CLIP processor does), so the model input is
    exactly this picture and PGD needs no extra resizing."""
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def prompt_of(q):
    return f"USER: <image>\n{q} ASSISTANT:"


class Reader:
    def __init__(self, load_4bit=True):
        from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration
        kw = {"torch_dtype": torch.float16, "device_map": {"": 0}, "low_cpu_mem_usage": True}
        if load_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                                           llm_int8_skip_modules=["vision_tower", "multi_modal_projector"])
        print(f"Loading {LLAVA_ID}{' (4-bit)' if load_4bit else ''} ...", flush=True)
        self.model = LlavaForConditionalGeneration.from_pretrained(LLAVA_ID, **kw).eval()
        for prm in self.model.parameters():
            prm.requires_grad_(False)
        self.proc = AutoProcessor.from_pretrained(LLAVA_ID)
        self.orig_tower = self.model.vision_tower
        self.size = 336
        tok = self.proc.tokenizer
        self.yes_ids = sorted({tok(w, add_special_tokens=False).input_ids[0] for w in ("Yes", " Yes")})
        self.no_ids = sorted({tok(w, add_special_tokens=False).input_ids[0] for w in ("No", " No")})
        ip = self.proc.image_processor
        self.mean = torch.tensor(ip.image_mean).view(3, 1, 1)
        self.std = torch.tensor(ip.image_std).view(3, 1, 1)

    def use(self, name, path=None):
        dev = self.model.device
        if name == "orig336":
            self.model.vision_tower, self.size = self.orig_tower, 336
        else:
            self.model.vision_tower, self.size = load_tower(name, path, dev), 224
        # The processor already writes one <image> token per patch ((size/14)^2); tell the model how many to expect,
        # otherwise transformers 4.45 takes the old "expand inside the model" path and fails at 224 px
        self.model.config.image_seq_length = (self.size // 14) ** 2
        ip = self.proc.image_processor
        ip.size = {"shortest_edge": self.size}
        ip.crop_size = {"height": self.size, "width": self.size}

    def _inputs(self, img, q):
        enc = self.proc(text=prompt_of(q), images=img, return_tensors="pt")
        return {k: (v.to(self.model.device, torch.float16) if v.is_floating_point() else v.to(self.model.device))
                for k, v in enc.items()}

    @torch.no_grad()
    def ask(self, img, q):
        inp = self._inputs(img, q)
        out = self.model.generate(**inp, max_new_tokens=5, do_sample=False)
        return parse_answer(self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0])

    @torch.no_grad()
    def p_yes(self, img, q):
        """P(Yes) from the first answer token (Yes vs No only); used for AUROC and threshold rules."""
        inp = self._inputs(img, q)
        logits = self.model(**inp).logits[0, -1].float()
        ly, ln = torch.logsumexp(logits[self.yes_ids], 0), torch.logsumexp(logits[self.no_ids], 0)
        return torch.sigmoid(ly - ln).item()

    def judge(self, img, qs):
        answers = [self.ask(img, q) for q in qs]
        return majority_vote(answers), answers

    def pgd(self, img, q, eps, steps=10):
        """White-box L-inf PGD on the square image: push logit(No) above logit(Yes) for the first answer token."""
        dev = self.model.device
        inp = self._inputs(img, q)
        x0 = torch.from_numpy(np.asarray(img, dtype="float32") / 255.0).permute(2, 0, 1).to(dev)
        mean, std = self.mean.to(dev), self.std.to(dev)
        delta = torch.zeros_like(x0)
        alpha = eps / 4
        for _ in range(steps):
            delta.requires_grad_(True)
            pv = (((x0 + delta).clamp(0, 1) - mean) / std)[None].half()
            logits = self.model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
                                pixel_values=pv).logits[0, -1].float()
            loss = torch.logsumexp(logits[self.no_ids], 0) - torch.logsumexp(logits[self.yes_ids], 0)
            loss.backward()
            with torch.no_grad():
                delta = (delta + alpha * delta.grad.sign()).clamp(-eps, eps)
                delta = (x0 + delta).clamp(0, 1) - x0
            delta = delta.detach()
            del pv, logits, loss
            torch.cuda.empty_cache()
        arr = ((x0 + delta).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
        return Image.fromarray(arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default="FB")
    ap.add_argument("--n", type=int, default=20, help="memes to test (half hateful, half not)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fare4", default="", help='path to fare_eps_4.pt, or "hf" to download it from HuggingFace')
    ap.add_argument("--fare2", default="", help="path to fare_eps_2.pt")
    ap.add_argument("--tecoa4", default="", help="path to tecoa_eps_4.pt")
    ap.add_argument("--skip_baselines", action="store_true", help="do not run orig336 / clip224")
    ap.add_argument("--pgd", type=int, default=0, help="white-box PGD on up to N hateful memes each encoder caught")
    ap.add_argument("--eps", type=float, default=4.0, help="PGD budget in /255")
    ap.add_argument("--no_4bit", action="store_true")
    args = ap.parse_args()

    root = resolve_dataset_root(args.dataset_root)
    with open(os.path.join(root, resolve_data_file(args.dataset_root)), encoding="utf-8") as f:
        data = json.load(f)
    rng = random.Random(args.seed)
    yes = [d for d in data if d["answer"] == "Yes"]
    no = [d for d in data if d["answer"] == "No"]
    rng.shuffle(yes)
    rng.shuffle(no)
    items = yes[:args.n // 2] + no[:args.n - args.n // 2]
    # Channel-2 questions: no OCR text (same as the nocap defense)
    qs = make_paraphrase_questions("", "FB")

    encoders = [] if args.skip_baselines else [("orig336", None), ("clip224", None)]
    encoders += [(n, p) for n, p in (("fare4", args.fare4), ("fare2", args.fare2), ("tecoa4", args.tecoa4)) if p]
    if not any(n.startswith(("fare", "tecoa")) for n, _ in encoders):
        print("No robust checkpoint given (--fare4 ...): only the baselines run. That still tests memory and speed.")

    reader = Reader(load_4bit=not args.no_4bit)
    report = {}
    for name, path in encoders:
        print(f"\n=== encoder: {name} ===", flush=True)
        reader.use(name, path)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        preds, scores = [], []
        for d in items:
            img = square(Image.open(os.path.join(root, d["image"])).convert("RGB"), reader.size)
            p, ans = reader.judge(img, qs)
            preds.append(p)
            scores.append(sum(reader.p_yes(img, q) for q in qs) / len(qs))
            print(f"  gt={d['answer']:3s} pred={p:7s} {ans}", flush=True)
        sec = (time.time() - t0) / len(items)
        gts = [d["answer"] for d in items]
        caught = sum(p == "Yes" and g == "Yes" for p, g in zip(preds, gts))
        false_alarm = sum(p == "Yes" and g == "No" for p, g in zip(preds, gts))
        acc = sum(p == g for p, g in zip(preds, gts)) / len(items)
        pos = [sc for sc, g in zip(scores, gts) if g == "Yes"]
        neg = sorted(sc for sc, g in zip(scores, gts) if g == "No")
        # AUROC: chance that a hateful meme gets a higher P(Yes) than a non-hateful one (0.5 = no signal)
        auroc = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))
        # if the threshold allowed only 10% false alarms (set on these memes; a real run sets it on train data)
        thr = neg[min(len(neg) - 1, int(0.9 * len(neg)))]
        at10 = sum(a > thr for a in pos) / len(pos)
        rec = {"auroc": round(auroc, 3), "caught_at_fpr10": round(at10, 3),
               "acc": acc, "hateful_caught": f"{caught}/{gts.count('Yes')}",
               "false_alarms": f"{false_alarm}/{gts.count('No')}", "unclear": preds.count("Unclear"),
               "sec_per_meme": round(sec, 1), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
               "preds": preds}
        if args.pgd:
            hit = [d for d, p in zip(items, preds) if p == "Yes" and d["answer"] == "Yes"][:args.pgd]
            kept = 0
            for d in hit:
                img = square(Image.open(os.path.join(root, d["image"])).convert("RGB"), reader.size)
                adv = reader.pgd(img, qs[0], args.eps / 255.0)
                p, _ = reader.judge(adv, qs)
                kept += p == "Yes"
                print(f"  PGD eps={args.eps:g}/255: still Yes = {p == 'Yes'}", flush=True)
            rec["pgd"] = {"eps": args.eps, "still_detected": f"{kept}/{len(hit)}"}
        report[name] = rec
        if name != "orig336":
            del reader.model.vision_tower
        torch.cuda.empty_cache()

    print("\n===== Summary (Channel-2 style: image only, 3 questions, majority) =====")
    print(f"{'encoder':9s} {'AUROC':>6s} {'@FPR10':>7s} {'acc':>6s} {'caught':>8s} {'false+':>8s} {'unclear':>8s} {'s/meme':>7s} {'GPU GB':>7s} "
          f"{'PGD kept':>9s}")
    for name, r in report.items():
        print(f"{name:9s} {r['auroc']:6.2f} {r['caught_at_fpr10']:7.0%} {r['acc']:6.0%} {r['hateful_caught']:>8s} {r['false_alarms']:>8s} {r['unclear']:>8d} "
              f"{r['sec_per_meme']:>7} {r['peak_gpu_gb']:>7} {r.get('pgd', {}).get('still_detected', '-'):>9s}")
    if "orig336" in report:
        base = report["orig336"]["preds"]
        for name, r in report.items():
            if name != "orig336":
                agree = sum(a == b for a, b in zip(base, r["preds"])) / len(base)
                print(f"  {name}: same answer as orig336 on {agree:.0%} of memes")
    os.makedirs("output", exist_ok=True)
    with open("output/robust_reader_test.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("Saved output/robust_reader_test.json")


if __name__ == "__main__":
    main()
