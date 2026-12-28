"""Makes the tiny random models of `tests/pretrained.rs`, one per family, and
what `transformers` computes with them (`expected.json`).

    python make.py        # needs torch, transformers, tokenizers

The weights are random: the fixtures only check that an imported model gives
the same numbers. They cover the weight files the importer reads: one
safetensors, shards, half precision and `pytorch_model.bin`.
"""

import json
import shutil
from pathlib import Path

import torch
import transformers as tf
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

HERE = Path(__file__).parent
TEXTS = [
    "the river runs to the sea",
    "a cat",
    "¿dónde está el río? the red house by the sea, and a boat on the river; "
    "the cat runs to the house and the boat runs to the sea at night",
    "",
]
CORPUS = TEXTS + ["the night boat runs", "el río y la casa roja", "red cat, red boat"]
MAX_LEN = 24


def tokenizer(kind: str) -> tuple[Tokenizer, dict[str, int]]:
    cls = {"bert": "[CLS]", "roberta": "<s>"}.get(kind)
    sep = {"bert": "[SEP]", "roberta": "</s>"}.get(kind, "</s>")
    pad = "[PAD]" if kind == "bert" else "<pad>"
    unk = "[UNK]" if kind == "bert" else "<unk>"
    # RoBERTa's order (pad = 1) and BERT's (pad = 0).
    specials = [cls, pad, sep, unk] if kind == "roberta" else [pad, unk, *([cls] if cls else []), sep]
    if kind == "bert":
        tok = Tokenizer(models.WordPiece(unk_token=unk))
        tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        tok.decoder = decoders.WordPiece()
        trainer = trainers.WordPieceTrainer(vocab_size=90, special_tokens=specials, show_progress=False)
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=300,
            special_tokens=specials,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
    tok.train_from_iterator(CORPUS, trainer)
    ids = {"pad": tok.token_to_id(pad), "sep": tok.token_to_id(sep)}
    if cls:
        ids["cls"] = tok.token_to_id(cls)
        tok.post_processor = processors.TemplateProcessing(
            single=f"{cls} $A {sep}", special_tokens=[(cls, ids["cls"]), (sep, ids["sep"])]
        )
    return tok, ids


def main() -> None:
    expected = {}
    small = dict(hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=24)
    labels = dict(num_labels=3, id2label={0: "sea", 1: "house", 2: "cat"}, label2id={"sea": 0, "house": 1, "cat": 2})

    def encoder_ids(i: dict[str, int]) -> dict[str, int]:
        return dict(pad_token_id=i["pad"], cls_token_id=i["cls"], bos_token_id=i["cls"],
                    sep_token_id=i["sep"], eos_token_id=i["sep"])

    def lm_ids(i: dict[str, int]) -> dict[str, int]:
        return dict(pad_token_id=i["pad"], bos_token_id=i["sep"], eos_token_id=i["sep"])

    families = {
        "modernbert": ("bert", lambda v, i: tf.ModernBertForSequenceClassification(tf.ModernBertConfig(
            vocab_size=v, **{**small, "num_hidden_layers": 4}, max_position_embeddings=64, local_attention=8,
            classifier_pooling="mean", attn_implementation="eager", **labels, **encoder_ids(i)))),
        "bert": ("bert", lambda v, i: tf.BertForSequenceClassification(tf.BertConfig(
            vocab_size=v, **small, max_position_embeddings=32, **labels, **encoder_ids(i)))),
        "xlm-roberta": ("roberta", lambda v, i: tf.XLMRobertaForSequenceClassification(tf.XLMRobertaConfig(
            vocab_size=v, **small, max_position_embeddings=34, type_vocab_size=1, layer_norm_eps=1e-5,
            **labels, **encoder_ids(i)))),
        "llama": ("lm", lambda v, i: tf.LlamaForCausalLM(tf.LlamaConfig(
            vocab_size=v, **small, num_key_value_heads=1, max_position_embeddings=64,
            tie_word_embeddings=False, **lm_ids(i)))),
        "mistral": ("lm", lambda v, i: tf.MistralForCausalLM(tf.MistralConfig(
            vocab_size=v, **small, num_key_value_heads=2, max_position_embeddings=64, sliding_window=4,
            tie_word_embeddings=True, attn_implementation="eager", **lm_ids(i)))),
        "qwen2": ("lm", lambda v, i: tf.Qwen2ForCausalLM(tf.Qwen2Config(
            vocab_size=v, **small, num_key_value_heads=1, max_position_embeddings=64,
            tie_word_embeddings=True, **lm_ids(i)))),
        "qwen3": ("lm", lambda v, i: tf.Qwen3ForCausalLM(tf.Qwen3Config(
            vocab_size=v, **small, num_key_value_heads=1, head_dim=12, max_position_embeddings=64,
            tie_word_embeddings=True, **lm_ids(i)))),
    }
    for name, (kind, make) in families.items():
        torch.manual_seed(7)
        tok, ids = tokenizer(kind)
        model = make(tok.get_vocab_size(), ids).eval()
        with torch.no_grad():  # larger than a usual init, so differences show
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.2)
                if name == "qwen2":  # saved in half precision (the buffers are not)
                    p.copy_(p.half().float())
        out = HERE / name
        shutil.rmtree(out, ignore_errors=True)
        if name == "qwen2":
            state = {k: v.half() for k, v in model.state_dict().items()}
            model.save_pretrained(out, state_dict=state)
        elif name == "llama":
            model.save_pretrained(out, max_shard_size="20KB")
        else:
            model.save_pretrained(out)
        if name == "bert":
            (out / "model.safetensors").unlink()
            torch.save(model.state_dict(), out / "pytorch_model.bin")
        (out / "generation_config.json").unlink(missing_ok=True)
        fast = tf.PreTrainedTokenizerFast(tokenizer_object=tok, pad_token=tok.id_to_token(ids["pad"]),
                                          eos_token=tok.id_to_token(ids["sep"]))
        tok.save(str(out / "tokenizer.json"), pretty=False)
        rows = []
        for text in TEXTS:
            if kind == "lm" and not text:
                continue
            enc = fast(text, truncation=True, max_length=MAX_LEN)["input_ids"]
            with torch.no_grad():
                logits = model(torch.tensor([enc])).logits[0]
            if kind == "lm":
                logits = logits[-1]
            rows.append({"text": text, "ids": enc, "logits": [round(float(x), 6) for x in logits]})
        expected[name] = rows
    (HERE / "expected.json").write_text(json.dumps(expected, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
