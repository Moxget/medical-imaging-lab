"""Sharded BF16 zero-shot inference for the MMRDR test templates."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import torch
from PIL import Image
from accelerate import init_empty_weights

from download import ROOT, REVISIONS

OUT = ROOT.parents[2] / "outputs/mmrdr/baselines-v1/vlm"
VENDOR = ROOT.parents[3] / "inspiration/M3CoTBench/inference/models/medical_models/HuatuoGPT-Vision"
LAYERS = {"InternVL3-38B-hf": [5, 20, 20, 19],
          "InternVL3-78B-hf": [3, 11, 11, 11, 11, 11, 11, 11],
          "HuatuoGPT-Vision-34B": [15, 15, 15, 15]}
TASKS = ("oct_grade", "fp_grade", "fp_lesion", "uwf_grade", "uwf_lesion")


def device_map(name):
    groups = LAYERS[name]
    if name.startswith("Intern"):
        prefix = "model.language_model"
        mapping = {"model.vision_tower": 0, "model.multi_modal_projector": 0,
                   prefix + ".rotary_emb": 0}
    else:
        prefix = "model"
        mapping = {"model.vision_tower": 0, "model.mm_projector": 0}
    mapping.update({prefix + ".embed_tokens": 0, prefix + ".norm": len(groups)-1,
                    "lm_head": len(groups)-1})
    i = 0
    for gpu, n in enumerate(groups):
        for _ in range(n):
            mapping[f"{prefix}.layers.{i}"] = gpu
            i += 1
    return mapping


def huatuo_source(folder):
    # Work on a private copy. Initialize CLIP from the safetensors in the main
    # checkpoint and avoid an extra pickle load or a flash-attn extension.
    shutil.copytree(VENDOR / "llava", folder / "llava", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(VENDOR / "cli.py", folder / "cli.py")
    code = folder / "llava/model/language_model/llava_llama.py"
    text = code.read_text().replace('config._attn_implementation = "flash_attention_2"',
                                   'config._attn_implementation = "sdpa"')
    code.write_text(text.replace('config._flash_attn_2_enabled = True', 'config._flash_attn_2_enabled = False'))
    clip = folder / "llava/model/multimodal_encoder/clip_encoder.py"
    clip.write_text(clip.read_text().replace("CLIPVisionModel.from_pretrained(self.vision_tower_name)",
                                             "CLIPVisionModel(self.cfg_only)"))
    sys.path.insert(0, str(folder))
    from cli import HuatuoChatbot
    from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
    return HuatuoChatbot, LlavaLlamaForCausalLM


def build(path, folder, dry):
    from transformers import AutoConfig
    mapping = device_map(path.name)
    intern = path.name.startswith("Intern")
    kwargs = {}
    if intern:
        from transformers import InternVLForConditionalGeneration, AutoProcessor
        cls = InternVLForConditionalGeneration
        config = AutoConfig.from_pretrained(path)
        processor = AutoProcessor.from_pretrained(path)
    else:
        bot, cls = huatuo_source(folder)
        config = cls.config_class.from_pretrained(path)
        config._name_or_path = str(path)
        config._flash_attn_2_enabled = False
        kwargs["init_vision_encoder_from_ckpt"] = True
    if dry:
        with init_empty_weights():
            model = cls(config, **kwargs)
        size = Counter()
        for key, param in model.named_parameters():
            gpu, = [v for k, v in mapping.items() if key.startswith(k + ".")]
            size[gpu] += 2 * param.numel()
        index = json.loads((path / "model.safetensors.index.json").read_text())
        if sum(size.values()) != index["metadata"]["total_size"]:
            raise ValueError(("Parameter bytes differ from index", size, index["metadata"]))
        if max(size.values()) > 21 * 2**30:
            raise ValueError(size)
        print(path.name, "BF16 GiB by GPU", [round(size[i]/2**30, 2) for i in range(len(size))])
    else:
        model, info = cls.from_pretrained(path, config=config, torch_dtype=torch.bfloat16,
                                         device_map=mapping, output_loading_info=True, **kwargs)
        if any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(info)
        model.eval()
    if intern:
        def predict(query, image):
            message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": query}]}]
            prompt = processor.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
            with Image.open(image) as im:
                inputs = processor(text=prompt, images=im.convert("RGB"), return_tensors="pt")
            if dry:
                print("Input shapes", {k: list(v.shape) for k, v in inputs.items()})
                return
            inputs = inputs.to("cuda:0", torch.bfloat16)
            output = model.generate(**inputs, do_sample=False, max_new_tokens=512)
            return processor.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    else:
        class ShardedBot(bot):
            def init_components(self):
                self.model = model
                self.tokenizer = model.tokenizer
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                self.gen_kwargs.update(eos_token_id=self.tokenizer.eos_token_id,
                                       pad_token_id=self.tokenizer.eos_token_id)
                self.processor = model.get_vision_tower().image_processor
        engine = ShardedBot(str(path), device="cpu" if dry else "cuda:0")

        def predict(query, image):
            if dry:
                prompt = engine.get_conv_without_history(engine.insert_image_placeholder(query, 1))
                print("Input shapes", engine.preprocess(prompt, return_tensors="pt").shape,
                      engine.get_image_tensors([image])[0].shape)
                return
            answer, = engine.inference(query, [image])
            return answer
    return predict


def resume(file, rows):
    # Only discard the last partial line after a shutdown.
    if not file.exists():
        return 0
    with file.open("rb+") as f:
        count = 0
        while line := f.readline():
            if not line.endswith(b"\n"):
                f.truncate(f.tell() - len(line))
                break
            item = json.loads(line)
            if (item["image"] != rows[count]["images"][0]
                    or item["label"] != rows[count]["messages"][1]["content"]
                    or not isinstance(item["predict"], str)):
                raise ValueError(f"Invalid resume data in {file}")
            count += 1
        return count


@torch.inference_mode()
def run(name, dry):
    model = ROOT / name
    if not dry:
        rev, = [v for k, v in REVISIONS.items() if k.endswith("/" + name)]
        if (model / "VERIFIED").read_text().strip() != rev or torch.cuda.device_count() != len(LAYERS[name]):
            raise ValueError("Check model and GPU allocation")
    out = OUT / name
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        predict = build(model, Path(tmp), dry)
        for key in TASKS:
            rows = json.loads((OUT / "data_lf" / (key + "_test.json")).read_text())
            file = out / (key + ".jsonl")
            start = 0 if dry else resume(file, rows)
            print(name, key, start, "/", len(rows), flush=True)
            for i, row in enumerate(rows[start:], start):
                query = row["messages"][0]["content"].removeprefix("<image>").strip()
                torch.manual_seed(i)
                answer = predict(query, row["images"][0])
                if dry:
                    break
                with file.open("a") as f:
                    f.write(json.dumps(dict(image=row["images"][0], predict=answer,
                                            label=row["messages"][1]["content"])) + "\n")
                if (i+1) % 50 == 0:
                    print(key, i+1, "/", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=LAYERS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    run(args.model, args.dry_run)
