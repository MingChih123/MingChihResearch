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
Qwen3.5-9B seed 0:FB 已挑好(dual 門檻 0.30,train 300 張)。其他 4 個資料集還沒挑。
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
- [ ] FB(seed 0,500 張)(用偵測器 v2 + 舊攻擊池跑過:乾淨 dual_loo2 67.0% / 誤判 62;攻擊 88.5~93.2%。換 v3 後要重跑)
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
- [ ] LoRA 微調判斷模型(Qwen3.5-9B,FB train;程式還沒寫,等知道硬體)
- [ ] 更大的判斷模型 Qwen4-35B-A3B(要先開 PR:載入要 `trust_remote_code`、`pip install tiktoken`;4-bit 約 32GB)。方法穩定後最後才做