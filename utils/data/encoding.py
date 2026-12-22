import functools
import itertools

import torch
from transformers import CLIPModel, CLIPTokenizer

_MODEL_ID = "openai/clip-vit-base-patch32"
_TOKENIZER = None
_TEXT_ENCODER = None

_SENTENCE = (
    "This collected by {person} person doing {action} with {device} device "
    "mounted on {mounted} in {environment} environment with {annotation} "
    "annotation."
)


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = CLIPTokenizer.from_pretrained(
            _MODEL_ID,
            cache_dir="cache/clip_tokenizer",
        )
    return _TOKENIZER


def _text_encoder():
    global _TEXT_ENCODER
    if _TEXT_ENCODER is None:
        _TEXT_ENCODER = CLIPModel.from_pretrained(
            _MODEL_ID,
            cache_dir="cache/clip_text_encoder",
        ).text_model
    return _TEXT_ENCODER


def _clean(prompt):
    return prompt.replace("_", " ").replace("-", " ").replace("/", " ")


@functools.lru_cache(maxsize=1024)
def _encode_core(prompts_tuple):
    tokenizer = _tokenizer()
    text_encoder = _text_encoder()
    prompts = [_clean(p) for p in prompts_tuple]
    tokens = tokenizer(
        prompts,
        padding="max_length",
        truncation=True,
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    )
    dev = _device()
    text_encoder.to(dev)
    tokens = {k: v.to(dev) for k, v in tokens.items()}
    with torch.no_grad():
        text_outputs = text_encoder(**tokens)
    return text_outputs.last_hidden_state.cpu(), tokens["attention_mask"].cpu()


@functools.lru_cache(maxsize=None)
def _encode_attributes(attributes_tuple, mode):
    attributes = dict(attributes_tuple)
    combination = {
        key: [value] if value == "unknown" else ["unknown", value]
        for key, value in attributes.items()
    }
    keys = list(combination.keys())
    values = list(combination.values())
    sentences = []
    if mode == "train":
        for instance in itertools.product(*values):
            sentences.append(_SENTENCE.format(**dict(zip(keys, instance))))
    else:
        sentences.append(_SENTENCE.format(**attributes))
    return _encode_core(tuple(sentences))


def get_all_encodings(attributes, mode):
    return _encode_attributes(tuple(sorted(attributes.items())), mode)


def get_encoding(attributes, mode):
    encodings, masks = _encode_attributes(
        tuple(sorted(attributes.items())), mode
    )
    if encodings.shape[0] > 1:
        p = torch.ones(encodings.shape[0]) * 0.5
        p[:-1] = p[:-1] / p[:-1].numel() * 0.5
        choice = torch.multinomial(p, 1).item()
    else:
        choice = 0
    return encodings[choice].clone(), masks[choice].clone()
