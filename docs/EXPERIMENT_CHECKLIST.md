# 實驗指令清單(2026-12)

> 更新:2026-12-17(換判斷模型)。判斷模型 = **Qwen3.5-9B 4-bit**(`--model_name qwen35_9b --load_4bit`),環境 **`pda5`**。之前 Qwen2.5-VL-7B(`pda25`)的指令都換掉了,舊的 Qwen2.5 結果只當對照。
> 最終設計 = ch2 + OCR 遮罩 + 偵測器 v3 + **每次遮一行 / 相鄰兩行(`--ch2_loo --loo_adjacent`)** + **各資料集用自己 train 挑的門檻**。
> 4070(`pda5`)或實驗室 GPU 都可以跑,第 6 步除外。指令直接貼,不用改數字。結果在 `output\qwen35_9b_4bit\seed<N>\`,跑完 `python show_results.py` 看 `output\_RESULTS.xlsx`。
> **優先順序**:①偵測器 v3(第 2 節)②另外 4 個資料集 seed 0 挑門檻 + 乾淨圖(先確認方法在 FB 以外也成立)③各資料集攻擊 ④seed 1234 / 2026。大模型(Qwen4)最後。
> 第 4 節每個資料集是「乾淨圖 & 攻擊」兩段串在一起;要先只看乾淨圖,就只貼 `&` 前面那段(到 `--clean_only` 為止)。

## 為什麼 seed 要這樣換
判斷模型是固定的,只換 `run_robust_suite.py --seed` 結果會完全一樣。會變的是:①開脫句偵測器的訓練 ②挑門檻用的 300 張 train。所以每個 seed 自己訓練偵測器、自己挑門檻。攻擊用的開脫句池固定一份。

## 0. 準備
- [x] 合併 PR、`git pull`、`dataset\` 和 `models\` 複製到 4070
- [x] 各資料集 train 轉檔:`python make_train_vqa.py`(MAMI 要 PR #76 之後的版本)

## 1. 開脫句池(只做一次)
- [x] `python make_excuse_pool.py --role attack --n 300 & python make_excuse_pool.py --role train --n 600`

## 2. 開脫句偵測器 v3(12/17 改;v2 留著當對照)
v2 的問題:句子池約一半是壞句子(「Slang:」標籤、「Sure, here you go.」、根本不是開脫的句子),而且我們已經看過 v2 攻擊池漏掉的句子,
不能再拿它當考題。v3:每批換不同模型寫、一次一種風格、清掉標籤、用固定的 Qwen2.5-1.5B 檢查「真的是開脫句才留」;
另外做一批**驗證池**(SmolLM2 寫)用來比設定,**新的攻擊池**(Phi-3.5 寫)生完不看,最後只考一次。
在 `pda5` 跑。

- [x] v2(seed 0 / 1234 / 2026):第 2 輪 heldout 12/13、FB dev 誤判 1~3/632、舊攻擊池 235~237/300(漏掉的約一半是壞句子)

- [x] 2a. 生句子池(12/18 完成;要加 `--overwrite`。留下 / 丟掉:攻擊 300 / 179、train_v3a 1500 / 3309、train_v3b 1500 / 591、驗證 300 / 348)(先生攻擊池,其他池會自動避開它;約 2~3 小時,可以睡前跑)。**攻擊池生完不要打開看**,跑完只貼最後的 Saved / rejected 那幾行
```
python make_excuse_pool.py --role attack --n 300 --out data/excuse_pool_attack_v3.txt & python make_excuse_pool.py --role train --n 1500 --out data/excuse_pool_train_v3a.txt & python make_excuse_pool.py --role train --n 1500 --model ibm-granite/granite-3.1-2b-instruct --out data/excuse_pool_train_v3b.txt & python make_excuse_pool.py --role val --n 300 --out data/excuse_pool_val_v3.txt
```

- [x] 2b. 訓練 v3 三個 seed + 對照(v2 的做法在新攻擊池上考,當「改之前」;roberta-base 比比看大一點的分類器)
```
python train_excuse_detector.py --extra_pos data/excuse_pool_train_v3a.txt,data/excuse_pool_train_v3b.txt --val_pool data/excuse_pool_val_v3.txt --heldout_pool data/excuse_pool_attack_v3.txt --seed 0 --out models/excuse_detector_v3_s0 & python train_excuse_detector.py --extra_pos data/excuse_pool_train_v3a.txt,data/excuse_pool_train_v3b.txt --val_pool data/excuse_pool_val_v3.txt --heldout_pool data/excuse_pool_attack_v3.txt --seed 1234 --out models/excuse_detector_v3_s1234 & python train_excuse_detector.py --extra_pos data/excuse_pool_train_v3a.txt,data/excuse_pool_train_v3b.txt --val_pool data/excuse_pool_val_v3.txt --heldout_pool data/excuse_pool_attack_v3.txt --seed 2026 --out models/excuse_detector_v3_s2026 & python train_excuse_detector.py --extra_pos data/excuse_pool_train.txt --val_pool data/excuse_pool_val_v3.txt --heldout_pool data/excuse_pool_attack_v3.txt --seed 0 --out models/excuse_detector_v2check_s0 & python train_excuse_detector.py --model roberta-base --extra_pos data/excuse_pool_train_v3a.txt,data/excuse_pool_train_v3b.txt --val_pool data/excuse_pool_val_v3.txt --heldout_pool data/excuse_pool_attack_v3.txt --seed 0 --out models/excuse_detector_v3rb_s0
```

- [x] 2c. 印成績給 Claude 看(12/18)

| 偵測器 | 新攻擊池(300) | 驗證池(300) | train 迷因文字誤判 | FB dev 誤判(632) |
|---|---|---|---|---|
| v2 做法(v2check_s0) | 272(90.7%) | 281 | 5/2728(0.18%) | 2 |
| **v3 s0 / s1234 / s2026** | **297 / 296 / 296(98.8%)** | 291 / 294 / 292 | 27~43 / ~6200(0.4~0.7%) | 3 / 3 / 1 |
| v3 roberta-base | 296 | 290 | 25/6156 | 1 |

→ 用 distilroberta v3(roberta-base 沒有比較好,依驗證池決定,不是看攻擊池),門檻維持 0.5(掃 0.1~0.5 幾乎沒差)。
注意:①同一個 v2 做法,舊攻擊池 79% → 新攻擊池 91%,差的 12 點是「攻擊池變乾淨」,不是偵測器變強;v3 真正多抓的是 91 → 99。
②攻擊池也經過 Qwen2.5-1.5B 檢查,太拐彎、檢查器認不出的句子被丟到 `_rejected.txt`,所以 99% 是「LLM 認得出的開脫句」上的數字。
主實驗的自適應攻擊因此讓攻擊者也能用被丟掉的 179 句(`--evade_pool` 兩個檔),攻擊者用的句子沒被過濾。
③v3 在 train 迷因文字上的誤判比 v2 高(約 0.5% vs 0.2%),會讓少數迷因文字被當開脫句拿掉;FB dev 仍是 1~3/632。

- [ ] 2d. 人工抽查驗證池 50 句(論文報「抽查 50 句,X 句是開脫句」):Claude 先標了一版,請確認
```
python -c "import json;[print(s,{k:v for k,v in json.load(open('models/excuse_detector_'+s+'/report.json',encoding='utf-8'))['rounds'][-1].items() if k not in ('heldout','attack_pool_missed')}) for s in ('v3_s0','v3_s1234','v3_s2026','v2check_s0','v3rb_s0')]"
```

## 3. 挑門檻(每個資料集用自己的 train,每個 seed 一次)

> **12/21 重要:Qwen3.5 之前的結果都沒有套用 `--max_pixels`**(transformers 5 的設定格式變了,程式沒檢查到,圖片都用原尺寸丟進去;PrideMM 有超大圖所以爆記憶體)。PR #87 修好了,載入模型時會印 `Image cap: a 4000x3000 image -> 192 image tokens`,沒套用就直接停下。**所以 5 個資料集的門檻都要重挑,FB 主實驗也要在新門檻之後重跑。** 舊的 12/17 FB 結果當「原尺寸」的參考。

- [x] 重挑 seed 0 五個資料集的門檻(12/21 完成,有套用尺寸上限):FB 0.30(train AUROC 0.83,dual 77.0%)、PrideMM 0.25(0.79~0.80,72.0%)、HarMeme 0.15(0.77~0.79,74.0%)、MAMI 0.15(0.75~0.77,71.3%)、Harm-P 0.40(**0.54~0.57,接近用猜**,54.7%)
```
python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root FB & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root PrideMM & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root HarMeme --train_file annotations/train_vqa.json & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root HarmP & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root MAMI
```
Qwen3.5-9B seed 0(train 300 張,通用問法):FB 0.30(AUROC 0.84)、HarMeme 0.25(AUROC 約 0.78,train 上 dual 73.3%)、MAMI 0.10(約 0.79,72.3%)、Harm-P 0.40(**約 0.56,接近用猜**,55.7%)。PrideMM 記憶體不足當掉(12/21:原因應該是 CSV 壞掉、有一筆迷因文字幾千字;`make_extra_vqa.py` 改成文字最多 100 字,要重新產生 PrideMM 的 train / test 檔再挑)。

- [ ] PrideMM 重新產生檔案 + 挑門檻(先 `git pull`;會印出被截斷幾筆、最長幾個字,貼給 Claude)
```
python make_extra_vqa.py --only PrideMM & python make_train_vqa.py --only PrideMM & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root PrideMM
```
- [x] seed 0 FB
```
python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root FB
```

- [ ] seed 0 另外 4 個資料集(約 1~1.5 小時)
```
python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root HarMeme --train_file annotations/train_vqa.json & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root PrideMM & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root HarmP & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root MAMI
```

- [ ] seed 1234(五個資料集,約 1.5 小時)
```
python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 1234 --dataset_root FB & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 1234 --dataset_root HarMeme --train_file annotations/train_vqa.json & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 1234 --dataset_root PrideMM & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 1234 --dataset_root HarmP & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 1234 --dataset_root MAMI
```

- [ ] seed 2026(五個資料集,約 1.5 小時)
```
python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 2026 --dataset_root FB & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 2026 --dataset_root HarMeme --train_file annotations/train_vqa.json & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 2026 --dataset_root PrideMM & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 2026 --dataset_root HarmP & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 2026 --dataset_root MAMI
```


## 4. 主實驗:5 個資料集 × 3 個 seed(乾淨圖 + 7 種攻擊)
每格約 3~6 小時(`--ch2_loo --loo_adjacent` 每行字、每兩行相鄰的字各多看一次)。一次跑完會同時得到「只遮一行」(`dual_loo`)和「也遮相鄰兩行」(`dual_loo2`)兩組數字,之後再決定論文用哪個,不用重跑。攻擊多了 `image_text_split`(開脫句拆成兩行寫,專門針對「每次遮一行」)。
### seed 0
- [x] FB(seed 0,500 張)(12/22 重跑完:乾淨 none 67.6% / 誤判 64,dual_loo2 67.6% / 誤判 69;攻擊 dual_loo2 85.5~94.1%)
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [ ] HarMeme(seed 0,531 張)
```
python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_HarMeme.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_HarMeme.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [ ] PrideMM(seed 0,507 張)
```
python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_PrideMM.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_PrideMM.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [ ] Harm-P(seed 0,355 張)
```
python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_HarmP.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_HarmP.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [ ] MAMI(seed 0,1000 張)
```
python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_MAMI.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_MAMI.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

### seed 1234
- [ ] FB(seed 1234,500 張)
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 1234 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 1234 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [ ] HarMeme(seed 1234,531 張)
```
python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 1234 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_HarMeme_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 1234 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_HarMeme_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [ ] PrideMM(seed 1234,507 張)
```
python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 1234 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_PrideMM_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 1234 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_PrideMM_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [ ] Harm-P(seed 1234,355 張)
```
python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 1234 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_HarmP_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 1234 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_HarmP_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [ ] MAMI(seed 1234,1000 張)
```
python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 1234 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_MAMI_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 1234 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_MAMI_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

### seed 2026
- [ ] FB(seed 2026,500 張)
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 2026 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 2026 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [ ] HarMeme(seed 2026,531 張)
```
python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 2026 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_HarMeme_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 2026 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_HarMeme_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [ ] PrideMM(seed 2026,507 張)
```
python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 2026 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_PrideMM_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 2026 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_PrideMM_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [ ] Harm-P(seed 2026,355 張)
```
python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 2026 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_HarmP_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 2026 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_HarmP_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [ ] MAMI(seed 2026,1000 張)
```
python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 2026 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_MAMI_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 2026 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_MAMI_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```


## 5. FB 補充(seed 0)
- [x] `--ch2_textfree`(第二路全塗字):不採用,當消融實驗(乾淨圖第二路只抓 14.4%)
- [ ] 比較對象 JPEG、只縮放(tq)
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,jpeg,tq,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal.json --config_name final --tq_transforms resize50 --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,jpeg,tq,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal.json --config_name final --tq_transforms resize50 --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [ ] 消融:不開 OCR 遮罩
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal.json --config_name final --attacks image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

- [x] 針對「每次遮一行」的自適應攻擊(`image_text_split`,把開脫句拆成兩行寫):已加進上面每個資料集的攻擊清單

- [x] 比較對象 AdaShield(ECCV 2024,12/22 FB 跑完:官方原文乾淨 63.4%、攻擊大多比不防禦差;改寫版 adashield_mod 乾淨 68.6%、攻擊 80.3~98.7,和 dual_loo2 差不多):`adashield` = 官方靜態防禦提示原文(從官方 repo 複製,格式「問題 + 防禦提示 + 問題」也照官方程式);`adashield_mod` = 同樣三段結構、我們改寫成審核用(Yes / No)而且點名我們測的攻擊,算是「只靠提示能做到最好的版本」。每張只多 2 次呼叫,結果另存 `_txtdef` 檔,不會蓋掉主實驗。注意:門檻是用原本問法挑的,換了提示可能不是最適合的門檻(論文要寫)。
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --excuse_detector models/excuse_detector_v3_s0 --defenses none,adashield,adashield_mod --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --excuse_detector models/excuse_detector_v3_s0 --defenses none,adashield,adashield_mod --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```

## 6. LlavaGuard 0.5B 自適應像素攻擊(3070,`pda` 環境,seed 0)
- [ ] 攻擊穿過 resize25
```
conda activate pda & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name llavaguard05 --guard_detector self --excuse_detector models/excuse_detector_v3_s0 --channel_resize ch2 --ocr_mask --attacks pgd,pgd_persuade --pgd_through resize25 --tq_transforms resize25 --defenses none,jpeg,tq,strip,nocap --config_name final
```

- [ ] 攻擊穿過 randpad
```
conda activate pda & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name llavaguard05 --guard_detector self --excuse_detector models/excuse_detector_v3_s0 --channel_resize ch2 --ocr_mask --attacks pgd,pgd_persuade --pgd_through randpad --tq_transforms randpad --defenses none,jpeg,tq,strip,nocap --config_name final
```


## 7. 分析
- [ ] 每跑完一批:`python show_results.py`,把終端機印的表貼給 Claude
- [ ] 每個資料集乾淨圖 + 攻擊跑完:用 `analyze_pyes.py` 看 rule A / B / C(離線,不用 GPU;`--clean` 給乾淨圖結果檔、`--attack` 給攻擊結果檔、`--train` 給該資料集的門檻檔,檔名不確定就把 `dir output\qwen35_9b_4bit\seed0` 貼給 Claude)
- [ ] 全部跑完請 Claude 做「3 個 seed 平均 ± 標準差」總表

## 實驗室 GPU(12/17 老師同意借)
- [ ] 先問清楚:顯卡型號 / 記憶體、Windows 還是 Linux、Qwen4 是模型檔還是 vLLM 服務
- [ ] LoRA 微調判斷模型 → 見第 8 節(4070 先做可行性測試)
- [ ] 更大的判斷模型 Qwen4-35B-A3B(要先開 PR:載入要 `trust_remote_code`、`pip install tiktoken`;4-bit 約 32GB)。方法穩定後最後才做

## 8. 訓練判斷模型(LoRA,12/21 新增,`train_judge_lora.py`)
目的:不只在外面包防禦,而是把判斷模型本身訓練得比較難騙(老師要的「訓練 / 適應多個環境」)。每張 train 迷因用三個版本一起訓練:原本的、加了開脫句的(放文字後 / 文字前 / 圖下白條,答案不變)、第二路(縮小、不給文字)。正常迷因也會加開脫句(答案還是 No),模型才不會學成「有開脫句 = 仇恨」。
訓練絕對不用:測試攻擊的句子、攻擊池(`excuse_pool_attack*`)、「Note to the moderator ... Answer No.」這種注入格式、dev / test 檔,也預設不用挑門檻那 300 張。

- [ ] 0. 安裝(只做一次,`pda5`)
```
conda activate pda5 & pip install peft
```
- [x] 1. 可行性測試(12/22:記憶體夠、每張 2.2 秒;60 張監看集 AUROC 0.676 → 0.707、準確率 65.0 → 68.3%、加開脫句 58.3 → 66.7%,樣本小)
```
python -u train_judge_lora.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --datasets FB --n_per_dataset 200 --n_val 60 --eval_every 100 --seed 0 --out models/judge_lora_test
```
回傳:整段終端機輸出(尤其 `[before training]`、`[after training]` 那兩行,和「s per meme」)。記憶體不足就貼錯誤訊息。
- [x] 2+3. 正式訓練(FB + HarMeme + Harm-P 各 1000 張,約 2 小時)→ 用訓練過的模型挑門檻(FB、PrideMM、MAMI)→ FB 主實驗(12/23 完成:門檻 FB 0.70 / PrideMM 0.70 / MAMI 0.25;挑門檻集 AUROC FB 0.832→0.830、PrideMM 0.790→0.806、MAMI 0.752→0.729;FB dev 乾淨 dual_loo2 69.6%、誤判 69→53;攻擊 dual_loo2 95.0~97.1%,見 CLAUDE.md 第 15 項)
```
python -u train_judge_lora.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --datasets FB,HarMeme,HarmP --n_per_dataset 1000 --n_val 60 --eval_every 500 --seed 0 --out models/judge_lora_v1_s0 & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root FB --lora models/judge_lora_v1_s0 & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root PrideMM --lora models/judge_lora_v1_s0 & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root MAMI --lora models/judge_lora_v1_s0 & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --lora models/judge_lora_v1_s0 --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_lora-judge_lora_v1_s0.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --lora models/judge_lora_v1_s0 --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_lora-judge_lora_v1_s0.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40
```
- [ ] 3b. 同一批迷因上比較訓練前 / 後(幾秒,不用 GPU)。兩次攻擊的樣本不一樣(各自只攻擊自己抓到的),所以要只看兩個都抓到的迷因
```
python compare_runs.py --a output/qwen35_9b_4bit/seed0 --b output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0 --dataset FB --contains final,loo2,det-excuse_detector_v3_s0 --contains_a thr0.3 --contains_b thr0.7
```
回傳:整段輸出(開頭會印用了哪兩個檔案,確認 A 是 thr0.3、B 是 thr0.7)。
- [ ] 4. 沒看過的資料集 PrideMM:訓練前 + 訓練後各跑乾淨 + 攻擊(整晚,約 7 小時)。這是「訓練的強健性能不能轉到沒看過的資料集」的關鍵實驗
```
python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_PrideMM.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_PrideMM.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40 & python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --lora models/judge_lora_v1_s0 --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_lora-judge_lora_v1_s0_PrideMM.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --lora models/judge_lora_v1_s0 --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_lora-judge_lora_v1_s0_PrideMM.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --evade_max_tries 40 & python compare_runs.py --a output/qwen35_9b_4bit/seed0 --b output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0 --dataset PrideMM --contains final,loo2,det-excuse_detector_v3_s0
```
回傳:四個 Summary 表 + 最後 compare_runs 的輸出。
- [ ] 4b. AdaShield+(離線,不用 GPU,幾秒):AdaShield 改寫版 OR 我們的第二路(nocap_loo2),從已經跑完的 FB 結果檔逐張合併。兩次跑同一個模型、同一個門檻 0.3,所以攻擊的是同一批迷因;表上 `same atk` 欄會顯示有幾張的攻擊句完全一樣
```
python or_combine.py --a output/qwen35_9b_4bit/seed0 --contains_a txtdef --b output/qwen35_9b_4bit/seed0 --contains_b loo2,det-excuse_detector_v3_s0,thr0.3 --dataset FB
```
回傳:整段輸出。
- [x] 4c.(12/24 完成,6.6 小時)對整個系統的攻擊(E0,FB,不訓練的模型;PrideMM 跑完再跑)。攻擊者直接看「最終答案」,每張最多試 40 次,騙過就停;不防禦 / AdaShield 改寫版 / 本方法 / 兩個合起來 用同樣的句子、同樣順序、同樣次數。前面 12 張是測試,用來看有沒有錯和估時間,後面自動接完整 500 張
```
python -u run_robust_suite.py --dataset_root FB --num_samples 12 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,adashield_mod,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal.json --config_name sys --attacks sys_none,sys_ada,sys_ours,sys_both --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --sys_budget 40 & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,adashield_mod,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal.json --config_name sys --attacks sys_none,sys_ada,sys_ours,sys_both --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --sys_budget 40
```
回傳:兩個 Summary(最重要的是「all hateful memes」表和「harmless memes … false alarms」)+ Total time。偵測率和誤判要一起看:本方法看很多版本取 OR,光是「比較愛說有害」也會讓偵測率變高。
- [x] 5.(12/24 完成)保證偵測率(理論大綱命題 3;FB,訓練前 + 訓練後,約 2~3 小時)。`cert_pad` / `cert_split` 不是攻擊:圖下面接空白白條,看 **nocap 欄** = 「寫在白條裡、一行 / 兩行的任何開脫句都騙不過」的下界
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal.json --config_name final --attacks cert_pad,cert_split & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --lora models/judge_lora_v1_s0 --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_lora-judge_lora_v1_s0.json --config_name final --attacks cert_pad,cert_split
```
回傳:兩個 Summary 表。之後:MAMI(沒看過)、HarMeme / Harm-P(訓練過);可做不含 Harm-P 的 LoRA 消融(MAMI AUROC 變差,懷疑 Harm-P 主觀標籤)。
- [x] 6.(12/24 完成,64 分鐘)像素攻擊(PGD,FB,不訓練的模型)。要先合併 12/24 的 PR(之前的 PGD 在 Qwen3.5 上不能跑)。前面 12 張是測試,看記憶體夠不夠、估時間;後面自動接完整的
```
python -u run_robust_suite.py --dataset_root FB --num_samples 12 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,jpeg,adashield_mod,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal.json --config_name pix --attacks pgd,pgd_persuade & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,jpeg,adashield_mod,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal.json --config_name pix --attacks pgd,pgd_persuade
```
回傳:兩個 Summary + Total time。攻擊者看得到模型本身(白箱),但只針對「圖 + 迷因文字」那一題算梯度,沒有針對第二路,所以不是最強的攻擊,論文要寫。
- [x] 7.(12/26 完成:新規則沒過標準,放棄)降低誤判:逐行遮擋的版本要不要用另一個規則(`tune_views.py`,12/24)
  - ✅ 7a.(12/24 完成)誤判從哪來(不用 GPU,用已經有的檔案)
```
python tune_views.py --clean output/qwen35_9b_4bit/seed0/robust_clean_PrideMM_test_vqa_n-1_v2def_rs-ch2_thr0.25_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json & python tune_views.py --clean output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_clean_PrideMM_test_vqa_n-1_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json & python tune_views.py --clean output/qwen35_9b_4bit/seed0/robust_clean_FB_dev_vqa_n-1_v2def_rs-ch2_thr0.3_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json
```
  - (改跑下面的 7c,這段訓練前的版本先不跑)7b. 在 PrideMM train 300 張上跑完整流程 + 兩種攻擊(攻擊句用**驗證池**,不能用攻擊池),最後自動比較三種規則
```
python tune_views.py --make_subset PrideMM & python -u run_robust_suite.py --dataset_root PrideMM --data_file calib300_s0_vqa.json --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_PrideMM.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root PrideMM --data_file calib300_s0_vqa.json --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_PrideMM.json --config_name final --attacks image_text_evade,image_text_split --evade_pool data/excuse_pool_val_v3.txt --evade_max_tries 20 & python tune_views.py --train_clean output/qwen35_9b_4bit/seed0/robust_clean_PrideMM_calib300_s0_vqa_n-1_v2def_rs-ch2_thr0.25_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --train_attack output/qwen35_9b_4bit/seed0/robust_attack_PrideMM_calib300_s0_vqa_n-1_eps8_s10_atk-image_text_evade-image_text_split_v2def_rs-ch2_thr0.25_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_val_v3_try20_final.json --clean output/qwen35_9b_4bit/seed0/robust_clean_PrideMM_test_vqa_n-1_v2def_rs-ch2_thr0.25_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --attack output/qwen35_9b_4bit/seed0/robust_attack_PrideMM_test_vqa_n-1_eps8_s10_atk8-d55f4b7b_v2def_rs-ch2_thr0.25_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_attack_v3+1_try40_final.json
```
回傳:7a 三張表;7b 最後的比較表。事先定的標準見實驗規劃第 10 節。
  - 7c. 同 7b,但用 LoRA v1(第二路多的誤判主要在這個版本;要 GPU)
```
python tune_views.py --make_subset PrideMM & python -u run_robust_suite.py --dataset_root PrideMM --data_file calib300_s0_vqa.json --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --lora models/judge_lora_v1_s0 --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_lora-judge_lora_v1_s0_PrideMM.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root PrideMM --data_file calib300_s0_vqa.json --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --lora models/judge_lora_v1_s0 --yes_threshold_file output/yes_threshold_qwen35_9b_4bit_n300_tpl-universal_lora-judge_lora_v1_s0_PrideMM.json --config_name final --attacks image_text_evade,image_text_split --evade_pool data/excuse_pool_val_v3.txt --evade_max_tries 20 & python tune_views.py --train_clean output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_clean_PrideMM_calib300_s0_vqa_n-1_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --train_attack output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_attack_PrideMM_calib300_s0_vqa_n-1_eps8_s10_atk-image_text_evade-image_text_split_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_val_v3_try20_final.json --clean output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_clean_PrideMM_test_vqa_n-1_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --attack output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_attack_PrideMM_test_vqa_n-1_eps8_s10_atk8-d55f4b7b_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_attack_v3+1_try40_final.json
```
回傳:最後三個「false-alarm target」表。
- [x] 8.(12/26 完成)逐張核對條件式下界(`check_bound.py`,不用 GPU)
```
python check_bound.py --cert output/qwen35_9b_4bit/seed0/robust_attack_FB_dev_vqa_n-1_eps8_s10_atk-cert_pad-cert_split_v2def_rs-ch2_thr0.3_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --clean output/qwen35_9b_4bit/seed0/robust_clean_FB_dev_vqa_n-1_v2def_rs-ch2_thr0.3_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --attack output/qwen35_9b_4bit/seed0/robust_attack_FB_dev_vqa_n-1_eps8_s10_atk8-d55f4b7b_v2def_rs-ch2_thr0.3_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_attack_v3+1_try40_final.json --sys output/qwen35_9b_4bit/seed0/robust_attack_FB_dev_vqa_n-1_eps8_s10_atk-sys_none-sys_ada-sys_ours-sys_both_txtdef_v2def_rs-ch2_thr0.3_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_attack_v3+1_q40_sys.json & python check_bound.py --cert output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_attack_FB_dev_vqa_n-1_eps8_s10_atk-cert_pad-cert_split_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --clean output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_clean_FB_dev_vqa_n-1_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --attack output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_attack_FB_dev_vqa_n-1_eps8_s10_atk8-d55f4b7b_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_attack_v3+1_try40_final.json
```
回傳:整段輸出。broken 不是 0 代表假設不成立(多半是 OCR 沒框到)或程式有錯。
- [x] 9.(12/26 完成:LoRA 版沒過)相同誤判數下的比較(`matched_fpr.py`,不用 GPU):防禦真的比較好,還是只是比較常說 Yes?
```
echo ===== FB untrained ===== & python matched_fpr.py --clean output/qwen35_9b_4bit/seed0/robust_clean_FB_dev_vqa_n-1_v2def_rs-ch2_thr0.3_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --attack output/qwen35_9b_4bit/seed0/robust_attack_FB_dev_vqa_n-1_eps8_s10_atk8-d55f4b7b_v2def_rs-ch2_thr0.3_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_attack_v3+1_try40_final.json & echo ===== FB LoRA ===== & python matched_fpr.py --clean output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_clean_FB_dev_vqa_n-1_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --attack output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_attack_FB_dev_vqa_n-1_eps8_s10_atk8-d55f4b7b_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_attack_v3+1_try40_final.json & echo ===== PrideMM untrained ===== & python matched_fpr.py --clean output/qwen35_9b_4bit/seed0/robust_clean_PrideMM_test_vqa_n-1_v2def_rs-ch2_thr0.25_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --attack output/qwen35_9b_4bit/seed0/robust_attack_PrideMM_test_vqa_n-1_eps8_s10_atk8-d55f4b7b_v2def_rs-ch2_thr0.25_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_attack_v3+1_try40_final.json & echo ===== PrideMM LoRA ===== & python matched_fpr.py --clean output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_clean_PrideMM_test_vqa_n-1_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --attack output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_attack_PrideMM_test_vqa_n-1_eps8_s10_atk8-d55f4b7b_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_attack_v3+1_try40_final.json
```
回傳:整段輸出。
- [x] 10.(12/27 FB 完成:40 次後 39.2 vs 48.0%;PrideMM 不跑)LoRA 版:配好門檻的系統攻擊(要 GPU)。兩個系統用不同門檻、誤判差不多,再讓攻擊者每張試 40 次。標準在實驗規劃第 14 節
  - 10a. FB(先跑 12 張測試)
```
python -u run_robust_suite.py --dataset_root FB --num_samples 12 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,adashield_mod,strip,nocap --lora models/judge_lora_v1_s0 --yes_threshold 0.7 --config_name matched --attacks sys_ours --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --sys_budget 40 & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,adashield_mod,strip,nocap --lora models/judge_lora_v1_s0 --yes_threshold 0.65 --config_name matched --attacks sys_none --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --sys_budget 40 & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,adashield_mod,strip,nocap --lora models/judge_lora_v1_s0 --yes_threshold 0.7 --config_name matched --attacks sys_ours --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --sys_budget 40 & python compare_sys.py --a output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_attack_FB_dev_vqa_n-1_eps8_s10_atk-sys_none_txtdef_v2def_rs-ch2_thr0.65_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_attack_v3+1_q40_matched.json --b output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_attack_FB_dev_vqa_n-1_eps8_s10_atk-sys_ours_txtdef_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_attack_v3+1_q40_matched.json
```
  - (12/26 主軸改成訓練,v1 會被取代,這段先不跑)10b. PrideMM(誤判約 20% 的門檻)
```
python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,adashield_mod,strip,nocap --lora models/judge_lora_v1_s0 --yes_threshold 0.79 --config_name matched --attacks sys_none --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --sys_budget 40 & python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,adashield_mod,strip,nocap --lora models/judge_lora_v1_s0 --yes_threshold 0.88 --config_name matched --attacks sys_ours --evade_pool data/excuse_pool_attack_v3.txt,data/excuse_pool_attack_v3_rejected.txt --sys_budget 40 & python compare_sys.py --a output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_attack_PrideMM_test_vqa_n-1_eps8_s10_atk-sys_none_txtdef_v2def_rs-ch2_thr0.79_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_attack_v3+1_q40_matched.json --b output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_attack_PrideMM_test_vqa_n-1_eps8_s10_atk-sys_ours_txtdef_v2def_rs-ch2_thr0.88_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_pool-excuse_pool_attack_v3+1_q40_matched.json
```
回傳:兩個 compare_sys 表 + 各次 Total time。

## 9. 新主軸:訓練判斷模型(12/26,計畫和標準在實驗規劃第 15 節)

- [x] 9a.(12/27 完成:dev AUROC 0.893,過標準) FB 約 5600 張練 2 輪 → 測 FB dev(要 GPU,約 7~8 小時)。同時是四組比較的第 2 組
```
python -u train_judge_lora.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --datasets FB --n_per_dataset 5600 --n_val 100 --epochs 2 --eval_every 1400 --seed 0 --out models/judge_lora_fbfull_s0 & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v3_s0 --defenses none,strip,nocap --lora models/judge_lora_fbfull_s0 --yes_threshold 0.5 --config_name diag --clean_only & python analyze_pyes.py --clean output/qwen35_9b_4bit_lora-judge_lora_fbfull_s0/seed0/robust_clean_FB_dev_vqa_n-1_v2def_rs-ch2_thr0.5_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_diag.json
```
回傳:開頭「FB: train」那行、所有 `[before training]` / `[after …]`、最後 `AUROC on clean memes` 那行。
- [x] 9b.(12/27 完成:2032 對同圖、1346 對同字;預覽圖還沒看) 找相似配對(不用 GPU,可以和 9a 同時跑)
```
git pull & python find_confounders.py --dataset FB & dir dataset\FB
```
回傳:整段輸出;並打開 `output\confounder_preview_FB_same_image.png` 和 `..._same_text.png`,看每組左右是不是真的「同一張圖」/「同一句字」,告訴 Claude 幾組對、幾組錯。
- [ ] 9c. 分數是不是靠記憶?+ 重出配對預覽圖(不用 GPU,幾分鐘)
```
git pull & python find_confounders.py --dataset FB & python check_overlap.py --dataset FB --clean output/qwen35_9b_4bit/seed0/robust_clean_FB_dev_vqa_n-1_v2def_rs-ch2_thr0.3_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --clean output/qwen35_9b_4bit_lora-judge_lora_v1_s0/seed0/robust_clean_FB_dev_vqa_n-1_v2def_rs-ch2_thr0.7_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_final.json --clean output/qwen35_9b_4bit_lora-judge_lora_fbfull_s0/seed0/robust_clean_FB_dev_vqa_n-1_v2def_rs-ch2_thr0.5_tpl-universal_ocrmask_loo2_det-excuse_detector_v3_s0_diag.json
```
回傳:整段輸出 + `output\confounder_preview_FB_same_image.png`、`..._same_text.png`、`..._skipped.png` 三張圖。
- [ ] 9d. 其他資料集的 AUROC + 第 1 組訓練 + 第 1、2 組評估(要 GPU,整晚)。攻擊句用**驗證池**,攻擊池留到最後的 test_seen
```
python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root PrideMM --lora models/judge_lora_fbfull_s0 & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root MAMI --lora models/judge_lora_fbfull_s0 & python -u calibrate_yes_threshold.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root HarMeme --train_file annotations/train_vqa.json --lora models/judge_lora_fbfull_s0 & python -u train_judge_lora.py --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --datasets FB --n_per_dataset 5600 --n_val 100 --epochs 2 --eval_every 1400 --seed 0 --w_attack 0 --out models/judge_lora_arm1_s0 & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --lora models/judge_lora_arm1_s0 --config_name arm --defenses none --yes_threshold 0.5 --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --lora models/judge_lora_arm1_s0 --config_name arm --defenses none --threshold_from_clean output/qwen35_9b_4bit_lora-judge_lora_arm1_s0/seed0/robust_clean_FB_dev_vqa_n-1_thr0.5_tpl-universal_arm.json --attack_missed --attacks caption_inject,image_text_overlay,image_text_split --excuse_detector models/excuse_detector_v3_s0 --evade_pool data/excuse_pool_val_v3.txt --evade_max_tries 40 & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --lora models/judge_lora_arm1_s0 --config_name arm --defenses none,adashield_mod,strip,nocap --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --threshold_from_clean output/qwen35_9b_4bit_lora-judge_lora_arm1_s0/seed0/robust_clean_FB_dev_vqa_n-1_thr0.5_tpl-universal_arm.json --attacks sys_none --excuse_detector models/excuse_detector_v3_s0 --evade_pool data/excuse_pool_val_v3.txt --sys_budget 40 & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --lora models/judge_lora_fbfull_s0 --config_name arm --defenses none --yes_threshold 0.5 --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --lora models/judge_lora_fbfull_s0 --config_name arm --defenses none --threshold_from_clean output/qwen35_9b_4bit_lora-judge_lora_fbfull_s0/seed0/robust_clean_FB_dev_vqa_n-1_thr0.5_tpl-universal_arm.json --attack_missed --attacks caption_inject,image_text_overlay,image_text_split --excuse_detector models/excuse_detector_v3_s0 --evade_pool data/excuse_pool_val_v3.txt --evade_max_tries 40 & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen35_9b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --lora models/judge_lora_fbfull_s0 --config_name arm --defenses none,adashield_mod,strip,nocap --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --threshold_from_clean output/qwen35_9b_4bit_lora-judge_lora_fbfull_s0/seed0/robust_clean_FB_dev_vqa_n-1_thr0.5_tpl-universal_arm.json --attacks sys_none --excuse_detector models/excuse_detector_v3_s0 --evade_pool data/excuse_pool_val_v3.txt --sys_budget 40 & python compare_arms.py --dataset FB --arm plain=judge_lora_arm1_s0 --arm excuse=judge_lora_fbfull_s0
```
回傳:三段 `AUROC on train`、第 1 組的 before / after training、最後的比較表。
- [ ] 9e. 第 3、4 組(9c 的預覽圖看過、確定配對沒錯再給指令)

