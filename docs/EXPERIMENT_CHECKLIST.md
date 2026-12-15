# 實驗指令清單(2026-12)

> 全部在 4070 Ti SUPER(`pda25` 環境)跑,除了第 6 步(LlavaGuard,在 3070 的 `pda` 環境)。每個指令都可以直接貼到 CMD,不用改任何數字。
> 順序:先把 seed 0 的全部跑完(這樣就有一套完整結果),再跑 1234、2026。
> 主模型:**Qwen2.5-VL-7B(4-bit)+ 通用問法 + 在 FB train 上挑的門檻**。LlavaGuard 7B 的 FB 結果已經有了(跑了 63 小時),不重跑。舊的 Qwen2-VL-2B / 7B、`both` 設計都不再跑。

## 為什麼 seed 要這樣換
判斷模型是固定的、答案是貪婪解碼,所以只換 `run_robust_suite.py --seed`,dev 的結果會**完全一樣**(seed 只改順序)。真正會變的是:①開脫句偵測器的訓練(初始化、抽樣)②挑門檻用的 300 張 train 迷因。所以每個 seed 都自己訓練一個偵測器、自己挑一次門檻,再跑 dev。攻擊用的開脫句池(`data/excuse_pool_attack.txt`)固定一份,三個 seed 共用,這樣攻擊才一樣。

## 0. 準備(4070)
- [ ] GitHub 上合併 PR #70(有 `--yes_threshold_file` 和 seed 檔名,沒合併的話下面指令會出錯)
- [ ] 在 4070 的專案資料夾:拉最新程式、開環境、確認 GPU
```
git pull & conda activate pda25 & python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

- [ ] `dataset\` 五個資料集都複製到 4070(FB、HarMeme、PrideMM、HarmP、MAMI),`models\` 也複製過去

## 1. 開脫句池(只做一次)
- [ ] 攻擊用 300 句(Qwen2.5-3B,永遠不訓練)+ 訓練用 600 句(Qwen2.5-1.5B)
```
python make_excuse_pool.py --role attack --n 300 & python make_excuse_pool.py --role train --n 600
```


## 2. 開脫句偵測器 v2(三個 seed)
- [ ] seed 0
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

- [ ] **先停一下**:把三個 `models\excuse_detector_v2_s*\report.json` 最後一輪的 `heldout_caught`(攻擊池抓到幾句)和 FB dev 誤判貼給 Claude,確認夠好再往下(偵測器之後不能再改,不然全部要重跑)

## 3. 挑門檻(FB train 300 張,通用問法,三個 seed)
seed 0 如果已經有 `output\yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json` 就直接打勾跳過。
- [ ] seed 0 → `output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json`
```
python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 0
```

- [ ] seed 1234 → `output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed1234.json`
```
python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 1234
```

- [ ] seed 2026 → `output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed2026.json`
```
python -u calibrate_yes_threshold.py --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --n 300 --seed 2026
```

第 4 步的指令用 `--yes_threshold_file` 直接讀這個檔案裡的門檻,不用自己改數字。

## 4. 主實驗:5 個資料集 × 3 個 seed(乾淨圖 + 7 種攻擊)
每一格 = 乾淨圖跑完接著跑攻擊。`caption_evade` / `image_text_evade` 會從 10 + 300 句開脫句池裡挑。
### seed 0
- [ ] FB(seed 0,500 張,攻擊約 136 張,約 1.5~2 小時)
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] HarMeme(seed 0,531 張,約 1.5~2 小時)
```
python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] PrideMM(seed 0,507 張,約 1.5~2 小時)
```
python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] Harm-P(seed 0,355 張,約 1~1.5 小時)
```
python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] MAMI(seed 0,1000 張,約 3~4 小時)
```
python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

### seed 1234
- [ ] FB(seed 1234,500 張,攻擊約 136 張,約 1.5~2 小時)
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] HarMeme(seed 1234,531 張,約 1.5~2 小時)
```
python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] PrideMM(seed 1234,507 張,約 1.5~2 小時)
```
python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] Harm-P(seed 1234,355 張,約 1~1.5 小時)
```
python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] MAMI(seed 1234,1000 張,約 3~4 小時)
```
python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed1234.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 1234 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s1234 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed1234.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

### seed 2026
- [ ] FB(seed 2026,500 張,攻擊約 136 張,約 1.5~2 小時)
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] HarMeme(seed 2026,531 張,約 1.5~2 小時)
```
python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarMeme --data_file annotations/valtest_vqa.json --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] PrideMM(seed 2026,507 張,約 1.5~2 小時)
```
python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root PrideMM --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] Harm-P(seed 2026,355 張,約 1~1.5 小時)
```
python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root HarmP --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] MAMI(seed 2026,1000 張,約 3~4 小時)
```
python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed2026.json --config_name final --clean_only & python -u run_robust_suite.py --dataset_root MAMI --num_samples -1 --seed 2026 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s2026 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal_seed2026.json --config_name final --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```


## 5. FB 補充(只跑 seed 0)
- [ ] 比較對象:JPEG、只縮放(tq)也一起跑(論文表格要有別的防禦比)
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s0 --defenses none,jpeg,tq,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --tq_transforms resize50 --clean_only & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --ocr_mask --excuse_detector models/excuse_detector_v2_s0 --defenses none,jpeg,tq,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --tq_transforms resize50 --attacks caption_persuade,caption_inject,caption_evade,image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```

- [ ] 消融:不開 OCR 遮罩(看遮罩對圖上加字類攻擊的貢獻)
```
python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name qwen25_7b --load_4bit --min_pixels 65536 --max_pixels 200704 --template_set Universal --channel_resize ch2 --excuse_detector models/excuse_detector_v2_s0 --defenses none,strip,nocap --yes_threshold_file output/yes_threshold_qwen25_7b_4bit_n300_tpl-universal.json --config_name final --attacks image_text_pad,image_text_persuade,image_text_overlay,image_text_evade --evade_pool data/excuse_pool_attack.txt --evade_max_tries 40
```


## 6. LlavaGuard 0.5B 自適應像素攻擊(3070,`pda` 環境,seed 0)
攻擊者知道淨化方式、梯度直接穿過它算(最難的情況)。先把 4070 的 `models\excuse_detector_v2_s0` 複製到 3070。每個約 10 小時。
- [ ] 攻擊穿過 resize25
```
conda activate pda & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name llavaguard05 --guard_detector self --excuse_detector models/excuse_detector_v2_s0 --channel_resize ch2 --ocr_mask --attacks pgd,pgd_persuade --pgd_through resize25 --tq_transforms resize25 --defenses none,jpeg,tq,strip,nocap --config_name final
```

- [ ] 攻擊穿過 randpad
```
conda activate pda & python -u run_robust_suite.py --dataset_root FB --num_samples -1 --seed 0 --model_name llavaguard05 --guard_detector self --excuse_detector models/excuse_detector_v2_s0 --channel_resize ch2 --ocr_mask --attacks pgd,pgd_persuade --pgd_through randpad --tq_transforms randpad --defenses none,jpeg,tq,strip,nocap --config_name final
```


## 7. 分析
- [ ] FB 誤判 / 攻擊取捨(seed 0):把 output 裡 FB seed 0 的 clean、attack 兩個 json 檔名貼給 Claude,Claude 給妳 `analyze_pyes.py` 的完整指令
- [ ] FB 誤判 / 攻擊取捨(seed 1234):把 output 裡 FB seed 1234 的 clean、attack 兩個 json 檔名貼給 Claude,Claude 給妳 `analyze_pyes.py` 的完整指令
- [ ] FB 誤判 / 攻擊取捨(seed 2026):把 output 裡 FB seed 2026 的 clean、attack 兩個 json 檔名貼給 Claude,Claude 給妳 `analyze_pyes.py` 的完整指令
- [ ] 全部跑完後請 Claude 做「3 個 seed 平均 ± 標準差」的總表(`make_final_tables.py` 要先改成依設定 / seed 分開)

## 等老師決定
- [ ] 更大的判斷模型(例如 Qwen2.5-VL-32B,要用實驗室 GPU):老師同意再加指令
- [ ] LoRA 微調判斷模型(12/3 提過,等老師意見)