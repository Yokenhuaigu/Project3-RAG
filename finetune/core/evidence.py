"""把回答中的引用绑定到实际提供的文字和页图。"""

import re


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalized_positions(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Normalize whitespace while retaining offsets into the exact source string.

    Offsets are zero-based Unicode-codepoint positions, with an exclusive end.
    Collapsed whitespace is mapped to the entire source whitespace run. No case,
    punctuation or Unicode compatibility normalization is performed.
    """
    parts: list[str] = []
    positions: list[tuple[int, int]] = []
    whitespace = None
    for match in re.finditer(r"\s+|\S+", text):
        if match.group().isspace():
            if parts:
                whitespace = (match.start(), match.end())
            continue
        if whitespace is not None:
            parts.append(" ")
            positions.append(whitespace)
            whitespace = None
        parts.append(match.group())
        positions.extend((index, index + 1) for index in range(match.start(), match.end()))
    return "".join(parts), positions


def bind_evidence(items: list[dict], chunks: list[dict]) -> tuple[list[dict], list[str]]:
    by_id = {item["id"]: item for item in chunks}
    valid, errors, seen = [], [], set()
    normalized_chunks: dict[str, tuple[str, list[tuple[int, int]]]] = {}
    for item in items:
        chunk = by_id.get(item.get("chunk_id"))
        quote = item.get("quote", "")
        if not chunk:
            errors.append("引用片段不存在或不在本次提供的资料中")
            continue
        if not isinstance(quote, str) or len(quote.strip()) < 8:
            errors.append("引用文字不能在原文片段中定位")
            continue
        normalized_quote = normalize(quote)
        if len(normalized_quote) < 8:
            errors.append("引用文字不能在原文片段中定位")
            continue
        if chunk["id"] not in normalized_chunks:
            normalized_chunks[chunk["id"]] = _normalized_positions(chunk["text"])
        normalized_text, offsets = normalized_chunks[chunk["id"]]
        index = normalized_text.find(normalized_quote)
        if index < 0:
            errors.append("引用文字不能在原文片段中定位")
            continue
        start = offsets[index][0]
        end = offsets[index + len(normalized_quote) - 1][1]
        actual_quote = chunk["text"][start:end]
        match_count = 0
        offset = index
        while offset >= 0:
            match_count += 1
            offset = normalized_text.find(normalized_quote, offset + 1)
        key = (chunk["id"], normalized_quote)
        if key in seen:
            continue
        seen.add(key)
        valid.append(
            dict(
                document_id=chunk["document_id"],
                chunk_id=chunk["id"],
                quote=actual_quote,
                locator=chunk["locator"],
                chunk_span={
                    "start": start,
                    "end": end,
                    "offset_basis": "unicode_codepoints_0based_half_open",
                    "match_count": match_count,
                },
            )
        )
    return valid, errors


def bind_claims(output, sources, images):
    by_id = {source["source_id"]: source for source in sources}
    image_ids = {source_id for source_id, _ in images}
    accepted, text_citations, visual_references = [], {}, {}
    rejected = 0
    for claim in output.claims:
        bound, invalid = [], False
        for ref in claim.references:
            source = by_id.get(ref.source_id)
            if source is None:
                invalid = True
                break
            if source["kind"] == "page_image":
                if ref.source_id not in image_ids:
                    invalid = True
                    break
                citation = {
                    key: source[key]
                    for key in (
                        "source_id",
                        "document_id",
                        "page_number",
                        "title",
                        "locator",
                        "pdf_sha256",
                        "image_sha256",
                    )
                }
                bound.append(("visual", ref.source_id, citation))
            elif source["kind"] == "chunk":
                chunk = {
                    "id": source["chunk_id"],
                    "document_id": source["document_id"],
                    "locator": source["locator"],
                    "text": source["text"],
                }
                citations, errors = bind_evidence([{"chunk_id": chunk["id"], "quote": ref.quote}], [chunk])
                if errors or not citations:
                    invalid = True
                    break
                if offset := source.get("text_window_start"):
                    span = citations[0]["chunk_span"]
                    span["start"] += offset
                    span["end"] += offset
                bound.append(("text", ref.source_id, {**citations[0], "source_id": ref.source_id}))
            else:
                # Match within one supplied passage so a quote cannot cross excerpt boundaries.
                quote = normalize(ref.quote)
                passages = [
                    source["text"],
                    *(excerpt["quote"] for excerpt in source.get("text_evidence", ())),
                ]
                if len(quote) < 8 or not any(quote in normalize(passage) for passage in passages):
                    invalid = True
                    break
                citation = {
                    key: source[key] for key in ("source_id", "document_id", "page_number", "locator")
                }
                bound.append(("text", ref.source_id, {**citation, "quote": ref.quote}))
        if invalid or not bound:
            rejected += 1
            continue
        # The program appends references; do not trust model-invented page/source labels in the text.
        text = re.sub(r"\[(?:P|T)\d+(?:\s*[,，]\s*(?:P|T)\d+)*\]", "", claim.text).strip()
        if not text:
            rejected += 1
            continue
        ids = []
        for kind, sid, citation in bound:
            if sid not in ids:
                ids.append(sid)
            if kind == "visual":
                visual_references.setdefault(sid, citation)
            else:
                text_citations.setdefault((sid, citation["quote"]), citation)
        accepted.append({"text": text, "source_ids": ids})
    return accepted, list(text_citations.values()), list(visual_references.values()), rejected
