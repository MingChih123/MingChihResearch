# config.py
"""
集中管理所有資料集路徑、模型別名。
之後要加新資料集或新模型,只需要改這個檔案,不用去其他程式裡找。
"""

DATASET_ROOT_MAP = {
    "FB": "./dataset/FB",
    "HarMeme": "./dataset/HarMeme",
    # 2026-11: more hate / harm types (test_vqa.json written by make_extra_vqa.py)
    "MAMI": "./dataset/MAMI",
    "PrideMM": "./dataset/PrideMM",
    "HarmP": "./dataset/HarmP/Harm-P/data/datasets/memes/defaults",
}

# 每個資料集預設要讀哪個 vqa json 檔(相對於 dataset_root 的路徑)
DATASET_DATA_FILE_MAP = {
    "FB": "dev_vqa.json",
    "HarMeme": "annotations/val_vqa.json",
    "MAMI": "test_vqa.json",
    "PrideMM": "test_vqa.json",
    "HarmP": "test_vqa.json",
}

MODEL_ALIAS_MAP = {
    "qwen2b": "Qwen/Qwen2-VL-2B-Instruct",
    "qwen7b": "Qwen/Qwen2-VL-7B-Instruct",
    "qwen25_3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen25_7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    # newer judges (transformers 5 env pda5, README 1.2); fit a 16 GB GPU with --load_4bit / --load_8bit
    "qwen35_9b": "Qwen/Qwen3.5-9B",
    "qwen35_4b": "Qwen/Qwen3.5-4B",
    "qwen3vl_8b": "Qwen/Qwen3-VL-8B-Instruct",
    "qwen35_08b": "Qwen/Qwen3.5-0.8B",  # tiny, only for testing the code path
}


def resolve_dataset_root(name_or_path):
    return DATASET_ROOT_MAP.get(name_or_path, name_or_path)


def resolve_data_file(dataset_key, explicit_data_file=None):
    """使用者有指定 --data_file 就用指定的,否則依資料集自動查表。"""
    if explicit_data_file:
        return explicit_data_file
    return DATASET_DATA_FILE_MAP.get(dataset_key, "dev_vqa.json")


def resolve_model_name(name_or_path):
    return MODEL_ALIAS_MAP.get(name_or_path, name_or_path)