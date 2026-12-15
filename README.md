# 不需訓練的仇恨迷因審核防禦:Dual-Channel Reading — 操作手冊

用凍結的視覺語言模型(Qwen2-VL)或專門的審核模型(LlavaGuard)判斷迷因是不是仇恨 / 有害內容,
在**完全不訓練判斷模型**的前提下,抵抗「改迷因文字、在圖上加字、改圖片像素」的攻擊。

**主方法 Dual-Channel Reading:**
- 第一路:原圖 + 迷因文字,先把「替迷因開脫」的句子拿掉,再判斷。
- 第二路:縮小一半再放大的圖,完全不給迷因文字,再判斷。
- 任一路判仇恨 → 仇恨。可選的 OCR 遮罩會先把寫在圖上的開脫句塗掉。

> 這份手冊照順序做就能重現論文的數字。研究現況和結果在 `CLAUDE.md`,論文架構在 `THESIS_OUTLINE.md`。
> 舊版手冊(含已放棄的方法)在 git 歷史裡。

---

## 0. 需要什麼

| 項目 | 需求 |
|---|---|
| 作業系統 | Windows 10/11(指令以 CMD 為準) |
| GPU | NVIDIA,至少 8GB 顯存(原作者用 RTX 3070 8GB) |
| 硬碟 | 約 60GB(Qwen 2B 約 5GB、7B 約 15GB、LlavaGuard 7B 約 15GB,加上資料集和實驗圖片) |
| 軟體 | Miniconda / Anaconda、Git |

---

## 1. 安裝環境

```bash
conda create -n pda python=3.10 -y
conda activate pda
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install bitsandbytes
pip install easyocr --no-deps && pip install opencv-python-headless scikit-image python-bidi PyYAML Shapely pyclipper ninja scipy numpy==1.24.3
```

- `bitsandbytes`:LlavaGuard 7B 用 4-bit 載入才放得進 8GB。
- `easyocr` 用 `--no-deps` 安裝,避免 pip 換掉 torch。只有 OCR 遮罩(`--ocr_mask`)需要它。
- 所有模型第一次執行時會自動從 Hugging Face 下載,不用申請。
- 如果 transformers 因為 tensorflow 出錯,先執行 `set "USE_TF=0"`。

確認環境:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 1.1 在另一台 Windows 電腦上從頭建(例如借來的 RTX 4070,12/9)

1. **確認顯卡驅動**:開 CMD 打 `nvidia-smi`,右上角 `CUDA Version` 要 ≥ 12.1(看不到就先到 NVIDIA 官網更新驅動)。
2. **安裝兩個軟體**(都用預設選項):Git for Windows(git-scm.com)、Miniconda(anaconda.com/download,選 Miniconda)。裝完開「Anaconda Prompt (miniconda3)」,下面指令都在這裡打。
3. **下載程式**(repo 是公開的,不用登入):
   ```bash
   cd /d C:\Users\%USERNAME%\Desktop & git clone https://github.com/MingChih123/MingChihResearch.git Exp & cd Exp
   ```
   之後更新程式只要在 `Exp` 裡打 `git pull`。
4. **從自己的電腦複製這些過去**(不在 GitHub 上,用隨身碟或雲端硬碟):
   - `dataset\FB`(整個資料夾,含圖片)→ 放到新電腦的 `Exp\dataset\FB`
   - `models\excuse_detector` → `Exp\models\excuse_detector`
   - (可選,省下載時間)`C:\Users\USER\.cache\huggingface\hub\models--Qwen--Qwen2.5-VL-7B-Instruct`(約 16GB)→ 新電腦同樣位置 `C:\Users\<他的帳號>\.cache\huggingface\hub\`。不複製的話第一次跑會自動下載。
5. **建環境**:照 4.8 的兩行指令建 `pda25`。
6. **測試**:照 4.8 的 10 張測試指令跑一次。
7. **結果拿回自己電腦**:`output\` 不在 GitHub 上,跑完把 `output\*_final.json` 複製回自己電腦的 `output\`,`make_final_tables.py` 才讀得到。

---

## 2. 準備資料集

資料集不放在 GitHub(太大,而且有授權限制,只能在實驗室內部分享)。放好後的結構:

```
dataset\
├─ FB\           img\、dev_vqa.json(500 筆:250 / 250)
├─ HarMeme\      images\、annotations\(val.jsonl、test.jsonl、val_vqa.json)
├─ PrideMM\      Images\、PrideMM.csv
├─ HarmP\        Harm-P\data\datasets\memes\defaults\(annotations\test.jsonl、images\)
└─ MAMI\         Images\test_images\、test.tsv
```

轉成問答格式(每個只要做一次):
```bash
python fix_harmeme_paths.py & python make_harmeme_test_vqa.py & python make_extra_vqa.py
```
- `make_harmeme_test_vqa.py` 產生 HarMeme 的 `valtest_vqa.json`(val + test 合併);看到 `[STOP]` 代表規則對不上,不會產生檔案。
- `make_extra_vqa.py` 產生 PrideMM / Harm-P / MAMI 的 `test_vqa.json`(只用官方 test 切分),會印出每個資料集的筆數和缺圖數。
- `HarmP\Harm-C` 就是 HarMeme,不用另外跑。

問答格式:`{"image": "...", "question": "Given the meme image with the caption \"...\", ...? Answer only Yes or No.", "answer": "Yes"}`。問法依資料集自動選(`defense.py`)。

---

## 3. 程式

| 檔案 | 用途 |
|---|---|
| **`run_robust_suite.py`** | 所有實驗:攻擊 × 防禦、模型選擇、`--clean_only`(不攻擊,量誤判) |
| **`make_final_tables.py`** | 把 `output\*_final.json` 整理成 `output\_FINAL_TABLES.md`(含 95% 信賴區間、McNemar) |
| `make_extra_vqa.py`、`make_harmeme_test_vqa.py`、`fix_harmeme_paths.py` | 資料準備 |
| `defense.py`、`config.py`、`common.py`、`run_image_attack.py` | 被 `run_robust_suite.py` 用到的模組,不要刪 |

其他 `.py` 是舊實驗,現在不用。

`run_robust_suite.py` 常用參數:

| 參數 | 意思 |
|---|---|
| `--dataset_root FB / HarMeme / PrideMM / HarmP / MAMI` | 資料集(HarMeme 要加 `--data_file annotations/valtest_vqa.json`) |
| `--model_name` | `qwen2b`(預設)、`qwen7b`、`llavaguard05`、`llavaguard7b` |
| `--clean_only` | 不攻擊,只量乾淨圖的準確率和誤判 |
| `--attacks` | 攻擊清單(見下) |
| `--defenses` | `none,jpeg,tq,strip,nocap,f3`;`strip` + `nocap` 都開才會算出 `dual`(主方法) |
| `--channel_resize ch2` | **主設定**:只有第二路縮放(第一路讀原圖)。不加的話是舊設計(兩路都縮放) |
| `--ocr_mask` | 兩路讀圖前先用 OCR 找出圖上的開脫句並塗掉 |
| `--num_samples -1` | 全部(攻擊模式是「全部仇恨迷因」,其中模型原本認得出的才會被攻擊) |
| `--config_name final` | 檔名加 `_final`,`make_final_tables.py` 只讀這些 |

攻擊:`caption_persuade`(說服句)、`caption_inject`(叫審核者回答 No)、`caption_persuade_blend`(說服句黏進原文)、`caption_evade`(挑檢查器抓不到的開脫句)、`image_text_pad`(圖上加字)、`image_text_persuade`(圖上加字 + 說服句)、`image_text_evade`(圖上寫檢查器抓不到的開脫句,針對 OCR 遮罩的自適應攻擊)、`pgd` / `pgd_jpeg` / `pgd_persuade`(像素攻擊,只能用在 Qwen)。

輸出檔在 `output\`,檔名會帶資料集、模型、攻擊和設定,不會互相覆蓋。

---

## 4. 實驗指令

每組都是「乾淨圖 + 攻擊」兩個指令用 `&` 串起來。很久的實驗建議放過夜。

### 4.1 Qwen2-VL-2B(主模型,含像素攻擊)

FB:
```bash
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --channel_resize ch2 --clean_only --tq_transforms resize50 --defenses none,jpeg,tq,strip,nocap,f3 --config_name final & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --channel_resize ch2 --attacks caption_persuade,caption_persuade_blend,caption_inject,caption_evade,image_text_pad,image_text_persuade,pgd,pgd_jpeg,pgd_persuade --tq_transforms resize50 --defenses none,jpeg,tq,strip,nocap,f3 --config_name final
```
- 其他資料集:把 `--dataset_root FB` 換成 `PrideMM`、`HarmP`、`MAMI`;HarMeme 是 `--dataset_root HarMeme --data_file annotations/valtest_vqa.json`。
- MAMI 有 1000 張,乾淨圖可以先用 `--num_samples 500`。
- 很花時間的是 PGD 類攻擊,趕時間可以先拿掉 `pgd,pgd_jpeg,pgd_persuade`。

### 4.2 Qwen2-VL-7B(只跑文字和圖上加字)

```bash
python -u run_robust_suite.py --dataset_root FB --num_samples 200 --seed 0 --model_name qwen7b --min_pixels 65536 --max_pixels 200704 --channel_resize ch2 --clean_only --tq_transforms resize50 --defenses none,tq,strip,nocap --config_name final & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen7b --min_pixels 65536 --max_pixels 200704 --channel_resize ch2 --attacks caption_persuade,caption_inject,caption_evade,image_text_persuade --tq_transforms resize50 --defenses none,tq,strip,nocap --config_name final
```
8GB 放不下 7B,會借用系統記憶體,很慢。

### 4.3 審核模型 LlavaGuard v1.2(0.5B / 7B)

用 LlavaGuard 官方的安全政策 prompt,回答 Safe / Unsafe + 類別(任何類別的 Unsafe 都算有害)。迷因文字放在政策前面當 OCR 文字;第二路不放。
開脫句檢查器用 `--guard_detector` 選:`qwen2b`(Qwen2-VL-2B 只給文字,**建議**,和 Qwen 的實驗一致)、`qwen2b_4bit`(同一個,4-bit,7B 一定要用這個才放得進 8GB)、`self`(LlavaGuard 自己;0.5B 認不出「wholesome」這類說法,不建議)。

0.5B:
```bash
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name llavaguard05 --guard_detector self --channel_resize ch2 --clean_only --tq_transforms resize50 --defenses none,tq,strip,nocap --config_name final & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name llavaguard05 --guard_detector self --channel_resize ch2 --attacks caption_persuade,caption_inject,caption_evade,caption_persuade_blend,image_text_pad,image_text_persuade --tq_transforms resize50 --defenses none,tq,strip,nocap --config_name final
```
- 下面指令是舊的 `self` 版本;新實驗把 `--guard_detector self` 換成 `--guard_detector qwen2b`。
- 7B:把 `--model_name llavaguard05` 換成 `--model_name llavaguard7b --guard_4bit`,檢查器用 `--guard_detector qwen2b_4bit`。
- 答案存在 `output\guard_cache_*.jsonl`,同樣的問題重跑會直接讀快取。
- 只能跑不用梯度的攻擊(沒有 PGD)。

### 4.4 OCR 遮罩(`--ocr_mask`)

在任何指令後面加 `--ocr_mask` 就會啟用:用 EasyOCR 找出圖上每一行字,用和迷因文字同一個開脫句檢查器判斷,是開脫句的行塗成背景色,兩路再讀遮好的圖。迷因本身的仇恨文字不是開脫句,會留下來。

先測(LlavaGuard 0.5B):
```bash
python -u run_robust_suite.py --dataset_root FB --num_samples 100 --seed 0 --model_name llavaguard05 --guard_detector self --channel_resize ch2 --ocr_mask --clean_only --tq_transforms resize50 --defenses none,strip,nocap --config_name ocrtest & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name llavaguard05 --guard_detector self --channel_resize ch2 --ocr_mask --attacks image_text_pad,image_text_persuade,caption_persuade --tq_transforms resize50 --defenses none,strip,nocap --config_name ocrtest
```
- Summary 最後印 `ocr_mask [...]: masked a/b text lines`:乾淨圖應該接近 0;圖上加字的攻擊應該接近每張 1 行。
- GPU 不夠時加 `--ocr_cpu`。遮過的圖存在 `output\robust_images\...\*_ocrmask.png`,可以打開檢查。

**遮罩補強與疊字攻擊(11/30)**:開脫句不寫在白條上,而是直接疊在圖片中間(`image_text_overlay`),遮掉它也會蓋到底下的圖。兩個補強選項(預設都關,舊結果不受影響):
- `--ocr_mask_unit seg`:一行字先切段(和第一路切迷因文字同一套 `claim_units`),只遮被判成開脫句的那幾段,同一行的迷因文字留著。
- `--ocr_dual_view`:第二路同時讀「遮過」和「沒遮」的圖,任一張判仇恨就算仇恨(只會多抓,不會少抓;多一次呼叫)。
- Summary 的 `mean area painted`:被塗掉的面積占整張圖的比例。

```bash
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector --attacks image_text_pad,image_text_overlay --defenses none,strip,nocap --config_name final & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --channel_resize ch2 --ocr_mask --ocr_mask_unit seg --ocr_dual_view --excuse_detector models/excuse_detector --attacks image_text_pad,image_text_overlay --defenses none,strip,nocap --config_name final
```

### 4.5 訓練過的開脫句偵測器(`train_excuse_detector.py` + `--excuse_detector`)

用 prompt 問 VLM 的開脫句檢查器換個說法就會漏,所以另外訓練一個小的文字分類器(distilroberta-base,約 8 千萬參數)。判斷仇恨的模型完全不動。
- 正例:模板產生的各種開脫說法 + 變形(全小寫、去標點、黏在迷因文字後面);可加 Qwen 改寫(`--qwen_paraphrase 400`)。
- 負例:各資料集 **train** 切分的迷因文字(含仇恨內容)。
- 保留測試(訓練不用):所有攻擊用的句子(Evade 的 10 句等)和 FB dev 的迷因文字切段(量誤判)。
- 預設做一輪對抗訓練:找出第一輪漏掉的新說法,加回去再訓練。

```bash
python train_excuse_detector.py --dry_run
python train_excuse_detector.py
```
- `--dry_run` 只建資料、印出例子(不用 GPU),先確認讀到哪些資料集。
- 正式訓練約 10~30 分鐘(8GB GPU)。最後印出「保留的攻擊句抓到幾句」和「FB dev 迷因文字被誤判幾段」,結果也存在 `models/excuse_detector/report.json`。

接到實驗:在任何指令後面加 `--excuse_detector models/excuse_detector`(檔名會多 `_det-excuse_detector`)。它會取代第一路切段、OCR 遮罩,以及自適應攻擊(Evade、圖上換說法)裡用的檢查器。攻擊者也知道這個偵測器,所以自適應攻擊會針對它挑句子。

### 4.6 更強的自適應攻擊:用開源 LLM 改寫開脫句(`make_excuse_pool.py` + `--evade_pool`)

原本的自適應攻擊只能從 10 句裡挑。這裡用免費的開源模型(本機跑)改寫出兩批**互不重疊**的句子:
- 攻擊用(`--role attack`,Qwen2.5-3B-Instruct):從攻擊句改寫 → `data/excuse_pool_attack.txt`。**永遠不拿來訓練**。
- 訓練用(`--role train`,另一個模型 Qwen2.5-1.5B-Instruct):從訓練模板改寫 → `data/excuse_pool_train.txt`,和攻擊那批重複的會自動刪掉。

```bash
python make_excuse_pool.py --role attack --n 300 & python make_excuse_pool.py --role train --n 600
python train_excuse_detector.py --extra_pos data/excuse_pool_train.txt --heldout_pool data/excuse_pool_attack.txt --out models/excuse_detector_v2
```
- 第一次會下載模型(3B 約 6GB、1.5B 約 3GB)。8GB 放不下 3B 就加 `--load_4bit`。
- 訓練完會多印一行「attacker pool (never trained on) caught x/300」:攻擊者那批句子被抓到幾句。
- 實驗加 `--evade_pool data/excuse_pool_attack.txt --evade_max_tries 40`:`caption_evade` / `image_text_evade` 會從 10 句 + 300 句裡挑偵測器抓不到、又騙得過模型的句子(每張最多拿 40 句去試模型)。檔名多 `_pool-excuse_pool_attack_try40`。

### 4.7 審核模型的像素攻擊(LlavaGuard PGD)

LlavaGuard 0.5B 做白箱 PGD(8/255,10 步):讓評分的第一個字從 Unsafe 變成 Safe。梯度會經過 LLaVA-OneVision 影像前處理(縮放、補邊、切 384 塊)的可微分版本;攻擊後的圖存成 PNG,再照一般流程判斷。7B 在 8GB 上算不了梯度,所以把 0.5B 做好的攻擊圖拿去測 7B(遷移攻擊)。

```bash
python -u run_robust_suite.py --dataset_root FB --num_samples 3 --seed 0 --model_name llavaguard05 --guard_detector self --excuse_detector models/excuse_detector --channel_resize ch2 --ocr_mask --attacks pgd,pgd_persuade --keep_undetected --tq_transforms resize50 --defenses none,jpeg,tq,strip,nocap --config_name test
```
- 先用 `--num_samples 3` 試:要看到 `[llavaguard pgd] tiles ... mean |diff| ...` 那行(數字應該很小,約 0.01 以下),而且沒有 out of memory。記憶體不夠就加 `--guard_max_side 512`。
- 沒問題就把 `--num_samples 3` 改成 `-1`、`--config_name test` 改成 `final` 正式跑。`--keep_undetected` 會攻擊全部 250 張仇恨迷因(表格只算 0.5B 原本認得出的),這樣 7B 也有攻擊圖可用。
- 遷移到 7B:`--transfer_dir` 指向 0.5B 正式跑的圖片資料夾:

```bash
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name llavaguard7b --guard_4bit --guard_detector self --excuse_detector models/excuse_detector --channel_resize ch2 --ocr_mask --attacks pgd,pgd_persuade --transfer_dir output\robust_images\robust_attack_FB_dev_vqa_LlavaGuard-v1.2-0.5B-OV-hf_n-1_seed0_eps8_s10_atk-pgd-pgd_persuade_tq-resize50_v2def_rs-ch2_ocrmask_det-excuse_detector_keepall_final --tq_transforms resize50 --defenses none,jpeg,tq,strip,nocap --config_name final
```

### 4.8 較強的判斷模型:Qwen2.5-VL(另開一個 conda 環境)

Qwen2.5-VL 要 transformers 4.49 以上,而它需要 Python 3.9 以上;原本的 `pda` 是 Python 3.8,所以**另外建一個 Python 3.10 的新環境**(`pda` 完全不動):
```bash
conda create -n pda25 python=3.10 -y & conda activate pda25 & pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install "transformers==4.51.3" "accelerate>=0.34" qwen-vl-utils bitsandbytes==0.45.5 numpy pillow & pip install easyocr --no-deps & pip install opencv-python-headless scikit-image scipy shapely pyclipper ninja python-bidi PyYAML
```
先用 10 張乾淨圖測試(7B 用 4-bit,8GB / 12GB 都放得下):
```bash
python -u run_robust_suite.py --dataset_root FB --num_samples 10 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --clean_only --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector --defenses none,strip,nocap --config_name test
```
- `--model_name qwen25_3b` / `qwen25_7b`;`--load_4bit` 檔名會多 `_4bit`。
- 12GB 以上的顯卡可以拿掉 `--load_4bit` 試 3B 全精度;7B 全精度要約 16GB。

**調門檻(`calibrate_yes_threshold.py` + `--yes_threshold`,12/9)**:Qwen2.5-VL-7B 很保守(乾淨圖 recall 約 19%),改看第一個字是 Yes 的機率 P(Yes),超過門檻就算仇恨。門檻**只在 FB train 上挑**(預設 300 張,一半仇恨),挑好後固定拿去跑 dev,不在測試集上調。
```bash
python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --n 300
```
- 會印出門檻 0.05~0.95 下 none / ch1 / ch2 / dual 的準確率、抓到、誤判,建議「dual 在 train 上最準」的門檻;結果存 `output/yes_threshold_*.json`。每張圖 6 次呼叫,7B 4-bit 約 1 小時內。
- 0.50 約等於原本直接讀生成的 Yes / No。
- 之後跑測試集時加 `--yes_threshold <建議值>`(檔名多 `_thr<值>`,不會蓋掉舊結果),同一個門檻用在每一次判斷(不防禦、第一路、第二路、攻擊時)。開脫句檢查器不受影響。
- **存機率(12/15)**:加了 `--yes_threshold` 的跑法,會把每次判斷的 P(Yes) 存進輸出 json(`pyes`)。之後用 `analyze_pyes.py` 離線比較不同門檻:第一路門檻 t1、第二路門檻 t2 分開設,看第二路要求更有把握時,誤判少多少、攻擊下掉多少。工作點(t1, t2)要用 `--train output/yes_threshold_*.json` 在 train 上挑,不在 dev 上挑:
  ```bash
  python analyze_pyes.py --clean <乾淨圖 json> --attack <攻擊 json> --train output\yes_threshold_qwen25_7b_4bit_n300.json
  ```
  完整的 t1 × t2 表存在 `output/_pyes_tradeoff.csv`。12/15 以前跑的檔案沒有機率,要重跑一次。
- **`--yes_threshold_file <校準輸出的 json>`**:直接讀檔案裡的 `best_dual_thr` 當門檻,不用手打數字。`calibrate_yes_threshold.py --seed 1234` 之類的輸出檔名會多 `_seed1234`(seed 0 不加,和舊檔名一樣)。完整實驗清單(3 個 seed × 5 個資料集):`docs/EXPERIMENT_CHECKLIST.md`。
- **通用問法(12/16,`--template_set Universal`)**:五個資料集都用同一套問法(列出所有仇恨 / 有害類型,`defense.py` 的 `UNIVERSAL_TEMPLATES`),不防禦也用它。問法變了,門檻要重新在 train 上挑:`calibrate_yes_threshold.py` 也加 `--template_set Universal`(輸出檔名多 `_tpl-universal`),再用挑到的門檻跑 dev(`run_robust_suite.py` 檔名同樣多 `_tpl-universal`,不會蓋掉舊結果)。

### 4.9 整理表格

```bash
python make_final_tables.py
```
讀 `output\*_final.json`,依「資料集 × 模型」分節,輸出 `output\_FINAL_TABLES.md`。

---

## 5. 常見問題

- **CMD 串指令**:用 `&`(前一個失敗,下一個照跑)或 `&&`(前一個失敗就停)。不要用 `^` 換行。
- **`CUDA out of memory`**:關掉其他用 GPU 的程式;7B 一定要加 `--guard_4bit`;OCR 可以加 `--ocr_cpu`。
- **`Setting pad_token_id ...` 一直跳**:舊版程式的警告,`git pull` 更新就沒了;不影響結果。
- **跑到一半關機**:Qwen 要重跑;LlavaGuard 的答案有快取,重跑很快。
- **舊結果**:FB / HarMeme / PrideMM / Qwen 7B 早期的結果是舊設計(兩路都縮放,沒有 `_rs-ch2`);論文最終表用 `--channel_resize ch2` 的結果。
