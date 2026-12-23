# models: experiments only use tokenize, embed, embed_author and words.

import codecs
import unicodedata

import torch
from transformers import AutoModel, AutoTokenizer

MAX_LENGTH = 512
BATCH_SIZE = 32


def _byte_decoder():
    # LUAR's byte-level BPE back to bytes (necessary for separating words)
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = printable[:]
    shift = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + shift)
            shift += 1
    return {chr(char): byte for byte, char in zip(printable, chars)}


BYTE_DECODER = _byte_decoder()
BYTE_ENCODER = {byte: char for char, byte in BYTE_DECODER.items()}


def _piece_kind(text):
    if any(unicodedata.category(char)[0] in "LN" for char in text):
        return "word"
    if text.isspace():
        return "whitespace"
    return "symbol"


class LuarMud:
    name = "luar-mud"
    hub_id = "rrivera1849/LUAR-MUD"

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print("device:", self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.hub_id, trust_remote_code=True
        )
        self.model = AutoModel.from_pretrained(self.hub_id, trust_remote_code=True)
        self.model.eval()
        self.model.to(self.device)
        self.word_embeddings = self.model.transformer.embeddings.word_embeddings

    def tokenize(self, text):
        # truncated to MAX_LENGTH, <s> and </s> included
        token_ids = self.tokenizer(
            text, max_length=MAX_LENGTH, truncation=True, return_tensors="pt"
        )["input_ids"][0]
        return token_ids, self.tokenizer.convert_ids_to_tokens(token_ids.tolist())

    def words(self, tokens):
        # whitespace and symbols are units of their own
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pieces = []
        pending = []
        for position in range(1, len(tokens) - 1):
            pending.append(position)
            # a character split over several tokens belongs to the token that completes it
            text = decoder.decode(
                bytes(BYTE_DECODER[char] for char in tokens[position])
            )
            if text:
                pieces.append((text, pending))
                pending = []
        if pending:
            pieces.append((decoder.decode(b"", final=True), pending))

        units = []
        for text, positions in pieces:
            kind = _piece_kind(text)
            # a word piece without leading whitespace continues the word before it
            if (
                kind == "word"
                and units
                and units[-1][0] == "word"
                and not text[0].isspace()
            ):
                _, word, word_positions = units[-1]
                units[-1] = ("word", word + text, word_positions + positions)
            else:
                units.append((kind, text, positions))

        # whitespace units are named by their tokens (Ġ space, Ċ line break) to stay visible in the CSV
        result = []
        for kind, text, positions in units:
            if kind == "whitespace":
                text = "".join(BYTE_ENCODER[byte] for byte in text.encode("utf-8"))
            else:
                text = text.strip()
            result.append((text, positions))
        return result

    @torch.no_grad()
    def embed(self, token_ids, replace=None, batch_size=BATCH_SIZE):
        # one row per list in replace, [[]] is the plain embedding.
        # replaced positions get the mean word embedding of the text's content tokens (doc_mean)

        replace = [[]] if replace is None else replace
        token_ids = torch.as_tensor(token_ids)
        length = token_ids.shape[0]

        mask = torch.zeros(len(replace), length, dtype=torch.bool)
        for i, positions in enumerate(replace):
            if any(not 0 < p < length - 1 for p in positions):
                raise ValueError(
                    f"replace[{i}]: positions must lie in 1 .. {length - 2} (no <s> or </s>)"
                )
            mask[i, list(positions)] = True
        mask = mask.to(self.device)

        token_embeds = self.word_embeddings(token_ids.to(self.device))  # (L, H)
        # (H,), zeros for a text without content tokens, where nothing can be replaced anyway
        doc_mean = (
            token_embeds[1:-1].mean(dim=0)
            if length > 2
            else torch.zeros_like(token_embeds[0])
        )

        rows = []
        for start in range(0, len(replace), batch_size):
            batch_mask = mask[start : start + batch_size].unsqueeze(-1)  # (B, L, 1)
            inputs_embeds = torch.where(batch_mask, doc_mean, token_embeds)  # (B, L, H)
            rows.append(self._embed_from_embeds(inputs_embeds).cpu())
        return torch.cat(rows)

    @torch.no_grad()
    def embed_author(self, texts, batch_size=BATCH_SIZE):
        # all texts as one LUAR episode, one vector per author.
        # document_batch_size lets the episode be any length

        tokenized = self.tokenizer(
            texts,
            max_length=MAX_LENGTH,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokenized["input_ids"].unsqueeze(0).to(self.device)
        attention_mask = tokenized["attention_mask"].unsqueeze(0).to(self.device)
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            document_batch_size=batch_size,
        )[0].cpu()

    def _embed_from_embeds(self, inputs_embeds):
        # LUAR's get_episode_embeddings, but starting from word embeddings instead of ids
        attention_mask = torch.ones(
            inputs_embeds.shape[:2], dtype=torch.long, device=self.device
        )
        hidden = self.model.transformer(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
        )["last_hidden_state"]
        texts = self.model.mean_pooling(hidden, attention_mask).unsqueeze(1)
        episodes = self.model.attn_fn(texts, texts, texts).max(dim=1).values
        return self.model.linear(episodes)


MODELS = {LuarMud.name: LuarMud}


def load_model(name, device=None):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, known: {sorted(MODELS)}")
    return MODELS[name](device)
