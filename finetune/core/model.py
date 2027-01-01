"""Qwen3.5-2B 的本地加载、图文编码和 LoRA 注入。"""

import hashlib
import json
import re
from io import BytesIO

from PIL import Image

from .prompt import TASKS, pdf_page_prompt, prompt_payload, structured_prompt

LORA_LAYERS = {
    "qwen3_5": (
        r".*language_model\.layers\.{layer}\..*\."
        r"(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|"
        r"in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
    ),
}


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def dump(path, document):
    with path.open("x", encoding="utf-8") as file:
        json.dump(document, file, ensure_ascii=False, indent=2)
        file.write("\n")


def read_model_config(path):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if config.model_type not in LORA_LAYERS:
        raise ValueError(f"Unsupported vision-language backbone: {config.model_type}")
    return config


def model_load(path, device, *, nf4=False, bf16=False):
    import torch
    from transformers import AutoModelForImageTextToText

    config = read_model_config(path)
    dtype = torch.bfloat16 if bf16 or device.type == "cuda" else torch.float32
    options = dict(config=config, local_files_only=True, dtype=dtype, attn_implementation="sdpa")
    if nf4:
        if config.model_type != "qwen3_5":
            raise ValueError("The NF4 study is configured for Qwen3.5 only")
        from transformers import BitsAndBytesConfig

        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
        options.update(quantization_config=quantization, device_map={"": device.index or 0})
    model = AutoModelForImageTextToText.from_pretrained(path, **options)
    return model if nf4 else model.to(device)


def image_inputs(row, directory, *, decode=True):
    paths = row["images"]
    by_id = {source["source_id"]: source for source in row["payload"]["sources"]}
    images, raw_images = [], []
    for sid, relative in paths.items():
        path = (directory / relative).resolve(strict=True)
        if not path.is_relative_to(directory.resolve()):
            raise ValueError(f"{row['id']}: image is outside the frozen dataset")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != by_id[sid]["image_sha256"]:
            raise ValueError(f"{row['id']}: image hash mismatch")
        if decode:
            with Image.open(BytesIO(raw)) as image:
                images.append(image.convert("RGB"))
        raw_images.append((sid, raw))
    return images, raw_images


def move(inputs, device):
    return {key: value.to(device) for key, value in inputs.items()}


def load_adapter(base, adapter, device):
    model = model_load(base, device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    return model


def save_adapter(model, directory):
    directory.mkdir()
    model.save_pretrained(directory, safe_serialization=True)


class Encoder:
    def __init__(
        self,
        base,
        pixel_limit,
        *,
        prompt_profile="standard",
        image_position="last",
    ):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(base, local_files_only=True, trust_remote_code=False)
        self.model_type = read_model_config(base).model_type
        image_processor = self.processor.image_processor
        image_processor.size = {"shortest_edge": 65536, "longest_edge": pixel_limit}
        self.tokenizer = self.processor.tokenizer
        self.prompt_profile = prompt_profile
        self.image_first = image_position == "first"

    def inputs(self, row, directory):
        instruction, schema = TASKS[row["task"]]
        system, text = structured_prompt(
            instruction, prompt_payload(row), schema, profile=self.prompt_profile
        )
        images, raw = image_inputs(row, directory)
        user = [{"type": "text", "text": text}]
        cropped_ids = {
            source["source_id"] for source in row["payload"]["sources"] if source.get("visual_crop")
        }
        for sid in row["images"]:
            label = pdf_page_prompt(sid, crop=sid in cropped_ids)
            user.extend([{"type": "text", "text": label}, {"type": "image"}])
        if self.image_first:
            user = user[1:] + user[:1]
        template_options = {"enable_thinking": False} if self.model_type == "qwen3_5" else {}
        prompt = self.processor.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            **template_options,
        )
        encoded = self.processor(text=[prompt], images=images or None, return_tensors="pt")
        return encoded, raw

    def target(self, row):
        import torch

        text = json.dumps(row["target"], ensure_ascii=False, separators=(",", ":"))
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return torch.tensor([*ids, self.tokenizer.eos_token_id], dtype=torch.long)


def attach_lora(m):
    from peft import LoraConfig, get_peft_model

    n = sum(p.numel() for p in m.parameters())
    if not (m.config.model_type == "qwen3_5" and 1_000_000_000 < n <= 2_500_000_000):
        raise ValueError(n)
    modules = LORA_LAYERS["qwen3_5"].format(layer=r"\d+")
    m = get_peft_model(
        m,
        LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, target_modules=modules, bias="none", task_type="CAUSAL_LM"
        ),
    )
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.train()
    trainable = {name: p for name, p in m.named_parameters() if p.requires_grad}
    if not trainable or any(
        not re.fullmatch(rf"{modules}\.lora_[AB]\.[^.]+\.weight", name) for name in trainable
    ):
        raise RuntimeError("检测到语言模型 LoRA 以外的可训练参数")
    return m, list(trainable.values()), n
