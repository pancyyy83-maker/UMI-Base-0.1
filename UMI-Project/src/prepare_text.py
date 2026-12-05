"""Rebuild the frozen English chapters, byte-level tokenizer, and token streams offline."""

import argparse
import hashlib
import itertools
import json
import os
import re
import sys
import tempfile
from array import array
from pathlib import Path

import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


DATA = Path(__file__).resolve().parents[1] / "Data"
MIRROR = "https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg"
BOOKS = {
    11: ("Alice’s Adventures in Wonderland", "Lewis Carroll", 12, "2025-06-26",
         "a3a27f8edbf7fcd9b8ba8435494440e24952deaa3e2f2d65192d4cb7ca403754"),
    12: ("Through the Looking-Glass", "Lewis Carroll", 12, "2026-06-11",
         "4b4733954ef0679d22ee1b811ed6f5553a39bb53bd0da40cc8e6e7f95de15ea5"),
    55: ("The Wonderful Wizard of Oz", "L. Frank Baum", 24, "2024-12-29",
         "28f216c60a662e8e4464f8ecdfafaa41842ff5c197664807884caa0cc2e21a54"),
}
ROMAN = "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX XXI XXII XXIII XXIV".split()
HEADING = re.compile(r"^(?:CHAPTER|Chapter) ([IVXL]+)\.?\n([^\n]+)\n", re.MULTILINE)
CONTROL = {
    "control_full_train": ("train", "train_sha256"),
    "control_half_train": ("train_half", "half_sha256"),
    "control_val": ("validation", "validation_sha256"),
}
SPECIALS = ["<pad>", "<eos>"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_if_changed(path, content):
    if path.is_file() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + "-", delete=False) as output:
        temp_path = Path(output.name)
        try:
            output.write(content)
        except BaseException:
            output.close()
            temp_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def choose_half(chapters):
    # Same title and location coverage at each budget. Compare only training lengths.
    blocks = [chapters[i:i + 6] for i in range(0, len(chapters), 6)]
    alternatives = []
    target_bytes = 0
    for block in blocks:
        train = [c for c in block if c["split"] == "train"]
        if len(train) != 4:
            raise ValueError("Expected exactly four training chapters in each six-chapter block")
        target_bytes += sum(c["utf8_bytes"] for c in train)
        alternatives.append(list(itertools.combinations(train, 2)))

    def balance(group):
        selected = list(itertools.chain.from_iterable(group))
        difference = abs(2 * sum(c["utf8_bytes"] for c in selected) - target_bytes)
        return difference, tuple(c["chapter"] for c in selected)

    best = min(itertools.product(*alternatives), key=balance)
    return {c["id"] for c in itertools.chain.from_iterable(best)}


def prepare_books(data):
    all_chapters, sources = [], []
    for book, (title, author, count, catalog_update, expected) in BOOKS.items():
        raw_path = data / "raw" / f"pg{book}.txt"
        raw = raw_path.read_bytes()
        if sha(raw) != expected:
            raise ValueError(f"Unexpected edition of {raw_path}")
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
        start = f"*** START OF THE PROJECT GUTENBERG EBOOK {book} ***"
        end = f"*** END OF THE PROJECT GUTENBERG EBOOK {book} ***"
        if not text.startswith(start) or not text.rstrip().endswith(end):
            raise ValueError(f"Missing source boundary for PG {book}")
        body = text[:text.rindex(end)].rstrip("\n")
        body = body.removesuffix("\nTHE END").rstrip("\n") + "\n"
        headers = list(HEADING.finditer(body))
        letters = [h.group(1) for h in headers]
        if letters != ROMAN[:count]:
            raise ValueError(f"Chapter sequence in PG {book}: {letters}")
        chapters = []
        for index, header in enumerate(headers):
            number = index + 1
            stop = headers[number].start() if number < count else len(body)
            span = body[header.end():stop]
            prose = span.strip("\n")
            if not prose or "PROJECT GUTENBERG" in prose:
                raise ValueError(f"Invalid chapter body in PG {book}, {number}")
            split = {2: "val", 4: "test"}.get(index % 6, "train")
            first = header.end() + len(span) - len(span.lstrip("\n"))
            chapters.append({
                "id": f"pg{book}-ch{number:02d}", "book_id": book, "chapter": number,
                "title": header.group(2), "split": split,
                "first_source_line": body.count("\n", 0, first) + 1,
                "last_source_line": body.count("\n", 0, first + len(prose)) + 1,
                "utf8_bytes": len(prose.encode("utf-8")), "sha256": sha(prose.encode("utf-8")),
                "text": prose,
            })
        half_ids = choose_half(chapters)
        for chapter in chapters:
            chapter["half_train"] = chapter["id"] in half_ids
        all_chapters.extend(chapters)
        sources.append({
            "book_id": book, "title": title, "author": author, "language": "en",
            "copyright_catalog": "Public domain in the USA.",
            "catalog_url": f"https://www.gutenberg.org/ebooks/{book}",
            "catalog_last_update": catalog_update, "transport": "ibiblio collection via UK Mirror Service",
            "download_url": f"{MIRROR}/{str(book)[0]}/{book}/{book}-0.txt",
            "raw_path": f"raw/pg{book}.txt", "raw_bytes": len(raw), "raw_sha256": sha(raw),
            "chapters": count,
        })
    if len({c["sha256"] for c in all_chapters}) != len(all_chapters):
        raise ValueError("Identical chapter text in the frozen sources")
    serialized = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in all_chapters).encode("utf-8")
    write_if_changed(data / "books" / "chapters.jsonl", serialized)
    return all_chapters, sources, sha(serialized)


def control_docs(data):
    manifest_path = data / "control" / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    streams, sources = {}, {}
    for stream, (split, hash_key) in CONTROL.items():
        relative = f"control/{split}.jsonl"
        raw = (data / relative).read_bytes()
        if sha(raw) != manifest[hash_key]:
            raise ValueError(f"Control manifest mismatch for {relative}")
        texts = [json.loads(row)["text"] for row in raw.splitlines()]
        if len(texts) != manifest["splits"][split]["records"] or len(set(texts)) != len(texts):
            raise ValueError(f"Unexpected or duplicated records in {relative}")
        streams[stream] = [(None, s) for s in texts]
        sources[stream] = {"path": relative, "sha256": sha(raw), "raw_bytes": len(raw)}
    full, half, validation = (set(s for _, s in streams[k]) for k in CONTROL)
    if not half <= full or 2 * len(half) != len(full) or full & validation:
        raise ValueError("The frozen controlled splits must be nested and validation-disjoint")
    return streams, {
        "version": manifest["version"], "generator_seed": manifest["generation_seed"],
        "source_manifest": "control/manifest.json", "source_manifest_sha256": sha(manifest_path.read_bytes()),
        "files": sources,
    }


def fit_tokenizer(records):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    trainer = trainers.BpeTrainer(vocab_size=1024, min_frequency=2, initial_alphabet=alphabet,
                                  special_tokens=SPECIALS, show_progress=False)
    tokenizer.train_from_iterator((s for _, s in records), trainer=trainer, length=len(records))
    if tokenizer.get_vocab_size() != 1024 or [tokenizer.token_to_id(s) for s in SPECIALS] != [0, 1]:
        raise ValueError("Vocabulary size or special IDs changed")
    if len(alphabet) != 256 or any(tokenizer.token_to_id(c) is None for c in alphabet):
        raise ValueError("The tokenizer needs the full byte alphabet")
    sample = "ASCII \t 中éǹα🙂\n\r\n e\u0301\u0000"
    if tokenizer.decode(tokenizer.encode(sample).ids) != sample:
        raise ValueError("Byte-level Unicode round trip failed")
    digits = {}
    for digit in "0123456789":
        ids = tokenizer.encode(digit).ids
        if len(ids) != 1:
            raise ValueError(f"Non-atomic label {digit}")
        for prefix in ["=", "Answer=", "0 yes 1 no 2 unknown="]:
            if tokenizer.encode(prefix + digit).ids != tokenizer.encode(prefix).ids + ids:
                raise ValueError(f"Label boundary failed for {prefix + digit}")
        digits[digit] = ids[0]
    return tokenizer, digits


def make_stream(data, name, docs, tokenizer):
    stream = array("H")
    offsets = [0]
    utf8_bytes = 0
    for start in range(0, len(docs), 128):
        batch = [s for _, s in docs[start:start + 128]]
        encoded = tokenizer.encode_batch(batch, add_special_tokens=False)
        for text, encoded_row in zip(batch, encoded):
            ids = encoded_row.ids
            if not ids or min(ids) < 2 or max(ids) >= 1024:
                raise ValueError(f"Empty or reserved tokens in {name}")
            if tokenizer.decode(ids) != text:
                raise ValueError(f"Document round trip failed in {name}")
            stream.extend(ids)
            stream.append(1)
            offsets.append(len(stream))
            utf8_bytes += len(text.encode("utf-8"))
    if stream.itemsize != 2:
        raise RuntimeError("This build needs a two-byte unsigned short")
    if sys.byteorder == "big":
        stream.byteswap()
    content = stream.tobytes()
    relative = f"tokens/{name}.bin"
    write_if_changed(data / relative, content)
    info = {
        "path": relative, "dtype": "<u2", "tokens": len(stream), "bytes": len(content),
        "documents": len(docs), "unique_records": len({s for _, s in docs}),
        "utf8_content_bytes": utf8_bytes, "sha256": sha(content), "eos_count": len(docs),
        "document_offsets": offsets,
    }
    if name.startswith("natural_"):
        info["document_ids"] = [key for key, _ in docs]
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--books-only", action="store_true", help="Prepare chapters before the controls are frozen.")
    args = parser.parse_args()
    data = args.data_dir.resolve()
    chapters, sources, chapter_sha = prepare_books(data)
    if args.books_only:
        print(f"{len(chapters)} distinct chapters ready, SHA-256 {chapter_sha}")
        return
    streams = {
        f"natural_{out}": [(c["id"], c["text"]) for c in chapters if c["split"] == split]
        for out, split in [("full_train", "train"), ("val", "val"), ("test", "test")]
    }
    streams["natural_half_train"] = [(c["id"], c["text"]) for c in chapters if c["half_train"]]
    controls, control_info = control_docs(data)
    streams.update(controls)
    training = streams["natural_half_train"] + streams["control_half_train"]
    tokenizer, digits = fit_tokenizer(training)
    serialized = (tokenizer.to_str(pretty=True) + "\n").encode("utf-8")
    write_if_changed(data / "tokens" / "tokenizer.json", serialized)
    output = {key: make_stream(data, key, docs, tokenizer) for key, docs in streams.items()}
    manifest = {
        "version": "r1-text-v1", "sources": sources, "control": control_info,
        "chapter_file": {"path": "books/chapters.jsonl", "sha256": chapter_sha},
        "chapters": [{k: v for k, v in c.items() if k != "text"} for c in chapters],
        "chapter_splits": {
            "rule": "Per book, every six chapters in original order: third validation, fifth test, four train.",
            "half": "Two of each block's four train chapters; minimize distance to half of the book's train UTF-8 bytes, tie-break by chapter number.",
            "unit": "body of one source chapter, including the closing poem in PG 12; LF hard wraps preserved",
        },
        "tokenizer": {
            "path": "tokens/tokenizer.json", "sha256": sha(serialized), "vocab_size": 1024,
            "library": "tokenizers", "library_version": tokenizers.__version__, "model": "ByteLevel BPE",
            "byte_alphabet_size": 256, "add_prefix_space": False, "normalization": None,
            "training_streams": ["natural_half_train", "control_half_train"],
            "training_documents": len(training), "training_unique_texts": len({s for _, s in training}),
            "training_content_utf8_bytes": sum(len(s.encode("utf-8")) for _, s in training),
            "special_ids": {"<pad>": 0, "<eos>": 1}, "digit_ids": digits,
            "unicode_round_trip": True, "single_token_digits_after_equals": True,
        },
        "stream_format": "Little-endian uint16 with no header; <eos>=1 after each document. Offsets include zero and the exclusive end, in tokens.",
        "streams": output,
    }
    write_if_changed(data / "data_manifest.json", json_bytes(manifest))
    print(json.dumps({k: v["tokens"] for k, v in output.items()}))


if __name__ == "__main__":
    main()
