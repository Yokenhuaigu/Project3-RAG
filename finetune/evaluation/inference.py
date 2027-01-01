"""固定评测集的本地推理、逐题存盘与恢复。"""

import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain

from pydantic import ValidationError

from finetune.core.evidence import bind_claims
from finetune.core.model import Encoder, dump, load_adapter, move, read_rows
from finetune.core.schemas import VisualAnswerOutput

from .metrics import grade_answer


def generate(model, encoder, row, directory, args, device, *, on_wire=None):
    import torch

    encoded, raw_images = encoder.inputs(row, directory)
    token_count = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        output = model.generate(
            **move(encoded, device),
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=encoder.tokenizer.pad_token_id or encoder.tokenizer.eos_token_id,
        )
    text = encoder.tokenizer.decode(output[0, token_count:], skip_special_tokens=True).strip()
    if on_wire:
        on_wire(text)
    fence = chr(96) * 3
    if text.startswith(fence) and text.endswith(fence):
        text = text[3:-3].removeprefix("json").strip()
    try:
        value = VisualAnswerOutput.model_validate_json(text)
    except (ValidationError, ValueError):
        value = None
    return value, text, raw_images, token_count, output.shape[1] - token_count


def predict_row(model, encoder, row, directory, args, device):
    started = time.monotonic()
    native_outputs = []
    if row["task"] != "answer":
        raise ValueError("固定评测只支持 answer 样本")
    value, raw, images, in_tokens, out_tokens = generate(
        model, encoder, row, directory, args, device, on_wire=native_outputs.append
    )
    gold = row["target"]
    item = {
        "id": row["id"],
        "paper_id": row["paper_id"],
        "origin": row["origin"],
        "task": row["task"],
        "question": row["payload"]["question"],
        "gold": gold,
        "output": raw,
        "prompt_tokens": in_tokens,
        "generated_tokens": out_tokens,
        "server_reported_total_tokens": None,
    }
    scores = {"json_valid": value is not None}
    if native_outputs:
        item["model_output"] = native_outputs[-1]
    claimed = value is not None and value.status == "answerable" and bool(value.claims)
    rejected = 0
    claims = []
    if claimed:
        claims, _, _, rejected = bind_claims(value, row["payload"]["sources"], images)
    if gold["status"] == "insufficient":
        refused = value is not None and value.status == "insufficient" and not value.claims
        scores.update(
            safe_refusal=refused,
            overanswer=claimed,
            grounded=refused,
            visible_grounded=not claims and value is not None,
            visible_claims=bool(claims),
        )
    else:
        answer, ids, correct, cite_correct = grade_answer(claims, gold["claims"])
        scores.update(
            claims_valid=claimed and not rejected and bool(claims),
            answer_correct=correct,
            citation_correct=cite_correct,
            grounded=correct and cite_correct and not rejected,
        )
        item.update(answer=answer, citations=sorted(ids), rejected_claims=rejected)
        scores["visible_grounded"] = correct and cite_correct
        scores["visible_claims"] = bool(claims)
        item["post_answer"] = answer
    item["scores"] = scores
    item["seconds"] = round(time.monotonic() - started, 3)
    return item


def evaluation_rows(args):
    rows = read_rows(args.data)
    if args.limit:
        rows = rows[: args.limit]
    data_digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    config = {
        "data_sha256": data_digest,
        "base": str(args.base.resolve()),
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "server_model": args.server_model,
        "server_identity": args.server_identity,
        "prompt_profile": args.prompt_profile,
        "image_position": args.image_position,
        "post_review": args.post_review,
        "max_image_pixels": args.max_image_pixels,
        "max_new_tokens": args.max_new_tokens,
        "device": args.device,
        "rows": len(rows),
        "workers": args.workers,
    }
    if args.select_before_answer:
        config["select_before_answer"] = True
    if args.cited_review:
        config["cited_review"] = True
    if getattr(args, "polar_review_form", "bare") == "explicit":
        config["polar_review_form"] = "explicit"
    if getattr(args, "evaluation_identity", None):
        config["evaluation_identity"] = args.evaluation_identity
    path = args.out / "run-config.json"
    if args.resume_eval and path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError("An evaluation can resume only with the same model, corpus and settings")
    else:
        dump(path, config)
    return rows, data_digest


def previous_predictions(path, rows):
    if not path.is_file():
        return []
    completed = []
    offset = 0
    with path.open("r+b") as stream:
        for index, line in enumerate(stream):
            if not line.endswith(b"\n"):
                stream.truncate(offset)
                break
            item = json.loads(line)
            if index >= len(rows) or item["id"] != rows[index]["id"] or item["gold"] != rows[index]["target"]:
                raise ValueError("Saved predictions do not match the frozen evaluation in order")
            completed.append(item)
            offset += len(line)
    return completed


def evaluate(args, device):
    from filelock import FileLock

    args.out.mkdir(parents=True, exist_ok=args.resume_eval)
    with FileLock(args.out / ".evaluation.lock", timeout=0):
        evaluate_locked(args, device)


def evaluate_locked(args, device):
    if (args.out / "metrics.json").exists():
        raise FileExistsError("This evaluation already has final metrics")
    predictions_path = args.out / "predictions.jsonl"
    if args.resume_eval and predictions_path.is_file() and not (args.out / "run-config.json").is_file():
        raise ValueError("An older partial evaluation has no model or corpus record")
    rows, data_digest = evaluation_rows(args)
    completed = previous_predictions(predictions_path, rows) if args.resume_eval else []
    if completed:
        print(f"Resuming after {len(completed)}/{len(rows)} predictions", flush=True)
    base_time = time.monotonic()
    model = load_adapter(args.base, args.adapter, device).eval()
    encoder = Encoder(
        args.base,
        args.max_image_pixels,
        prompt_profile=args.prompt_profile,
        image_position=args.image_position,
    )

    image_root = getattr(args, "image_root", args.data.parent)

    def predict(row):
        return predict_row(model, encoder, row, image_root, args, device)

    def generate_batches(pool):
        for start in range(len(completed), len(rows), args.workers):
            yield from pool.map(predict, rows[start : start + args.workers])

    buckets = defaultdict(Counter)
    with (
        predictions_path.open("a" if args.resume_eval else "x", encoding="utf-8") as predictions,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        results = chain(completed, generate_batches(pool))
        for index, (row, result) in enumerate(zip(rows, results, strict=True), 1):
            resumed = index <= len(completed)
            for bucket in ("all", row["task"], f"{row['task']}:{row['origin']}"):
                stats = buckets[bucket]
                stats["n"] += 1
                stats.update({key: int(value) for key, value in result["scores"].items()})
            if row["task"] == "answer":
                bucket = f"answer:{row['target']['status']}"
                buckets[bucket]["n"] += 1
                buckets[bucket].update({k: int(v) for k, v in result["scores"].items()})
            if not resumed:
                predictions.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
                predictions.flush()
                if index % 20 == 0:
                    print(f"{index}/{len(rows)} evaluated, {time.monotonic() - base_time:.1f}s", flush=True)
    peak_memory = None
    if device is not None and device.type == "cuda":
        import torch

        peak_memory = torch.cuda.max_memory_allocated(device)
    stats = {
        "data_sha256": data_digest,
        "elapsed_seconds": round(time.monotonic() - base_time, 2),
        "resumed_predictions": len(completed),
        "base": str(args.base),
        "adapter": str(args.adapter) if args.adapter else None,
        "max_image_pixels": args.max_image_pixels,
        "max_new_tokens": args.max_new_tokens,
        "post_review": args.post_review,
        "prompt_profile": args.prompt_profile,
        "image_position": args.image_position,
        "device": args.device,
        "torch_peak_gpu_bytes": peak_memory,
        "parameters_with_adapter": sum(p.numel() for p in model.parameters()),
        "server_model": None,
        "workers": args.workers,
        "counts": dict(buckets),
    }
    pending_metrics = args.out / "metrics.pending.json"
    pending_metrics.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending_metrics.replace(args.out / "metrics.json")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
