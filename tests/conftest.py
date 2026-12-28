"""An offline, randomly initialized 16-dimensional BERT for integration tests."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    import torch
    from sentence_transformers import SentenceTransformer, models
    from transformers import BertConfig, BertModel, BertTokenizerFast

    torch.set_num_threads(1)
    torch.manual_seed(42)
    base = tmp_path_factory.mktemp("bert")
    vocab = "[PAD] [UNK] [CLS] [SEP] [MASK] query passage : hàng nhận thứ quầy cửa giờ tôi áo đổi hồ phòng có không giá cần cho hai đi".split()
    (base / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    BertTokenizerFast(
        vocab_file=str(base / "vocab.txt"), do_lower_case=False, model_max_length=64
    ).save_pretrained(base)
    BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=64,
        )
    ).save_pretrained(base)
    model = SentenceTransformer(
        modules=[models.Transformer(str(base), max_seq_length=64), models.Pooling(16)], device="cpu"
    )
    path = base / "tiny-e5"
    model.save_pretrained(str(path), create_model_card=False)
    return str(path)
