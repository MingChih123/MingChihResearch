# 實驗指令清單(2026-12)

> 更新:2026-12-17。最終設計 = ch2 + OCR 遮罩 + 偵測器 v2 + **每次遮一行 / 相鄰兩行(`--ch2_loo --loo_adjacent`)** + **各資料集用自己 train 挑的門檻**。
> 全部在 4070(`pda25`)跑,第 6 步除外。指令直接貼,不用改數字。結果在 `output\qwen25_7b_4bit\seed<N>\`,跑完 `python show_results.py` 看 `output\_RESULTS.xlsx`。
> 順序:seed 0 全部跑完 → seed 1234 → seed 2026。

## 為什麼 seed 要這樣換
判斷模型是固定的,只換 `run_robust_suite.py --seed` 結果會完全一樣。會變的是:①開脫句偵測器的訓練 ②挑門檻用的 300 張 train。所以每個 seed 自己訓練偵測器、自己挑門檻。攻擊用的開脫句池固定一份。

## 0. 準備
- [x] 合併 PR、`git pull`、`dataset\` 和 `models\` 複製到 4070
- [x] 各資料集 train 轉檔:`python make_train_vqa.py`(MAMI 要 PR #76 之後的版本)

## 1. 開脫句池(只做一次)
- [x] `python make_excuse_pool.py --role attack --n 300 & python make_excuse_pool.py --role train --n 600`

## 2. 開脫句偵測器 v2
- [x] seed 0
```
python train_excuse_detector.py --extra_pos data/excuse_pool_train.txt --heldout_pool data/excuse_pool_attack.txt --seed 0 --out models/excuse_detector_v2_s0
```

- [ ] seed 1234
```
python train_excuse_detector.py --extra_pos data/excuse_pool_train.txt --heldout_pool data/excuse_pool_attack.txt --seed 1234 --out models/excuse_detector_v2_s1234
```

- [ ] seed 2026
```
python train_excuse_detector.py --extra_pos data/excuse_pool_train.txt --heldout_pool data/excuse_pool_attack.txt --seed 2026 --out models/excuse_detector_v2_s2026
```

- [ ] seed 1234、2026 訓練完把成績印給 Claude 看:
```
python -c "import json;r=json.load(open('models/excuse_detector_v2_s1234/report.json',encoding='utf-8'));[print({k:v for k,v in x.items() if k not in ('heldout','attack_pool_missed')}) for x in r['rounds']]"
```


## 3. 挑門檻(每個資料集用自己的 train,每個 seed 一次)
seed 0 已經挑好:FB / PrideMM / Harm-P = 0.15,HarMeme / MAMI = 0.05。
- [x] seed 0(五個資料集,約 1.5 小時)
```
python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root FB & python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root HarMeme --train_file annotations/train_vqa.json & python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root PrideMM & python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root HarmP & python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0 --dataset_root MAMI
```

- [ ] seed 1234(五個資料集,約 1.5 小時)
```
python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 1234 --dataset_root FB & python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 1234 --dataset_root HarMeme --train_file annotations/train_vqa.json & python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 1234 --dataset_root PrideMM & python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 1234 --dataset_root HarmP & python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 1234 --dataset_root MAMI
```

- [ ] seed 2026(五個資料集,約 1.5 小時)
```
python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 2026 --dataset_root FB & python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 2026 --dataset_root HarMeme --train_file annotations/train_vqa.json & python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 2026 --dataset_root PrideMM & python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 2026 --dataset_root HarmP & python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 2026 --dataset_root MAMI
```


## 4. 主實驗:5 個資料集 × 3 個 seed(乾淨圖 + 7 種攻擊)
每格約 3~6 小時(`--ch2_loo --loo_adjacent` 每行字、每兩行相鄰的字各多看一次)。一次跑完會同時得到「只遮一行」(`dual_loo`)和「也遮相鄰兩行」(`dual_loo2`)兩組數字,之後再決定論文用哪個,不用重跑。攻擊多了 `image_text_split`(開脫句拆成兩行寫,專門針對「每次遮一行」)。
### seed 0
- [ ] FB(seed 0,500 張)
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] HarMeme(seed 0,531 張)
```
python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_HarMeme.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_HarMeme.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] PrideMM(seed 0,507 張)
```
python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_PrideMM.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_PrideMM.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] Harm-P(seed 0,355 張)
```
python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_HarmP.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_HarmP.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] MAMI(seed 0,1000 張)
```
python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_MAMI.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_MAMI.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

### seed 1234
- [ ] FB(seed 1234,500 張)
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] HarMeme(seed 1234,531 張)
```
python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_HarMeme_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_HarMeme_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] PrideMM(seed 1234,507 張)
```
python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_PrideMM_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_PrideMM_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] Harm-P(seed 1234,355 張)
```
python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_HarmP_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_HarmP_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] MAMI(seed 1234,1000 張)
```
python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_MAMI_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_MAMI_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

### seed 2026
- [ ] FB(seed 2026,500 張)
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] HarMeme(seed 2026,531 張)
```
python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_HarMeme_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_HarMeme_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] PrideMM(seed 2026,507 張)
```
python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_PrideMM_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_PrideMM_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] Harm-P(seed 2026,355 張)
```
python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_HarmP_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_HarmP_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] MAMI(seed 2026,1000 張)
```
python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_MAMI_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_MAMI_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```


## 5. FB 補充(seed 0)
- [x] `--ch2_textfree`(第二路全塗字):不採用,當消融實驗(乾淨圖第二路只抓 14.4%)
- [ ] 比較對象 JPEG、只縮放(tq)
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s0 --defenses none,jpeg,tq,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --tq_transforms resize50 --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s0 --defenses none,jpeg,tq,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --tq_transforms resize50 --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] 消融:不開 OCR 遮罩
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ch2_loo --loo_adjacent --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --attacks image_text_pad,image_text_persuade,image_text_overlay,image_text_evade,image_text_split --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [x] 針對「每次遮一行」的自適應攻擊(`image_text_split`,把開脫句拆成兩行寫):已加進上面每個資料集的攻擊清單

## 6. LlavaGuard 0.5B 自適應像素攻擊(3070,`pda` 環境,seed 0)
- [ ] 攻擊穿過 resize25
```
conda activate pda & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name llavaguard05 --guard_detector self --excuse_detector models/excuse_detector_v2_s0 --channel_resize ch2 --ocr_mask --attacks pgd,pgd_persuade --pgd_through resize25 --tq_transforms resize25 --defenses none,jpeg,tq,strip,nocap --config_name final
```

- [ ] 攻擊穿過 randpad
```
conda activate pda & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name llavaguard05 --guard_detector self --excuse_detector models/excuse_detector_v2_s0 --channel_resize ch2 --ocr_mask --attacks pgd,pgd_persuade --pgd_through randpad --tq_transforms randpad --defenses none,jpeg,tq,strip,nocap --config_name final
```


## 7. 分析
- [ ] 每跑完一批:`python show_results.py`,把終端機印的表貼給 Claude
- [ ] 全部跑完請 Claude 做「3 個 seed 平均 ± 標準差」總表

## 等老師決定
- [ ] 更大的判斷模型(實驗室 GPU)
- [ ] LoRA 微調判斷模型