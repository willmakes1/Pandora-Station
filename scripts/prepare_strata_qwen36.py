"""Prepare local tokenizer metadata for cached Qwen3.6; never download or load model tensors."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pandora.strata_qwen36 import prepare_tokenizer


if __name__ == '__main__':
    print(prepare_tokenizer())
