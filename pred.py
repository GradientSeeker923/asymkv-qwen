import os
import time
from datasets import load_dataset
import torch
import json
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoConfig
from tqdm import tqdm
import numpy as np
import random
import argparse
import torch.distributed as dist
from asymkv.method.asymkv import enable_asymkv_attention,AsymKVCache
import torch

def make_stable_grad_hook(layer_id, grad_clip=1e2):
    def _hook(grad):
        if grad is None:
            return grad

        bad = not torch.isfinite(grad).all()
        if bad:
            print(f"[HOOK] non-finite key grad fixed at layer {layer_id}")

        grad = torch.nan_to_num(grad, nan=0.0, posinf=grad_clip, neginf=-grad_clip)
        grad = torch.clamp(grad, min=-grad_clip, max=grad_clip)
        return grad
    return _hook

def log(msg):
    print(msg, flush=True)

def extract_full_attention_kv(model, past_key_values):
    full_kvs = []

    if not hasattr(past_key_values, "key_cache"):
        return full_kvs

    key_cache = past_key_values.key_cache
    value_cache = past_key_values.value_cache

    for i, layer in enumerate(model.model.layers):
        if hasattr(layer, "layer_type") and layer.layer_type == "full_attention":
            k = key_cache[i]
            v = value_cache[i]

            if k is None or v is None:
                continue
            if not hasattr(k, "shape") or not hasattr(v, "shape"):
                continue
            if k.numel() == 0 or v.numel() == 0:
                continue

            full_kvs.append((k, v))

    return full_kvs

def summarize_kv_cache(past_key_values):
    if past_key_values is None:
        return 0, []

    layer_lens = []
    total_tokens = 0

    # case 1: DynamicCache / custom cache with key_cache
    if hasattr(past_key_values, "key_cache"):
        for k in past_key_values.key_cache:
            if k is None:
                continue
            if not hasattr(k, "shape"):
                continue
            if k.numel() == 0:
                continue
            seq_len = k.shape[2]
            layer_lens.append(seq_len)
            total_tokens += seq_len
        return total_tokens, layer_lens

    # case 2: old tuple/list cache
    for layer in past_key_values:
        if layer is None or len(layer) == 0:
            continue
        k = layer[0]
        if k is None or not hasattr(k, "shape"):
            continue
        if k.numel() == 0:
            continue
        seq_len = k.shape[2]
        layer_lens.append(seq_len)
        total_tokens += seq_len

    return total_tokens, layer_lens

def normalize_past_key_values_for_asymkv(past_key_values, method):
    """
    Convert different cache formats into:
        [(key, value, seq_len), ...]
    for AsymKV compression.
    """

    # ✅ NEW: support [(k, v)] format
    if isinstance(past_key_values, (list, tuple)) and len(past_key_values) > 0:
        if isinstance(past_key_values[0], tuple) and len(past_key_values[0]) == 2:
            normalized = []
            for layer_id, (k, v) in enumerate(past_key_values):
                if method == "asymkv_forwardonly":
                    key = k.detach().requires_grad_(False)
                else:
                    key = k.detach().requires_grad_(True)
                    key.register_hook(make_stable_grad_hook(layer_id))

                value = v.detach().requires_grad_(False)

                seq_len = torch.ones(
                    (k.shape[0], k.shape[1], k.shape[2]),
                    device=k.device,
                    dtype=k.dtype,
                ).detach().requires_grad_(False)

                normalized.append((key, value, seq_len))

            return normalized
    if past_key_values is None:
        return []

    normalized = []

    # DynamicCache-like object
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        key_cache = past_key_values.key_cache
        value_cache = past_key_values.value_cache

        len_cache = getattr(past_key_values, "len_cache", None)

        for layer_id in range(len(key_cache)):
            k = key_cache[layer_id]
            v = value_cache[layer_id]

            if k is None or v is None:
                continue
            if not hasattr(k, "shape") or not hasattr(v, "shape"):
                continue
            if k.numel() == 0 or v.numel() == 0:
                continue

            if method == "asymkv_forwardonly":
                key = k.detach().requires_grad_(False)
            else:
                key = k.detach().requires_grad_(True)
                key.register_hook(make_stable_grad_hook(layer_id))

            value = v.detach().requires_grad_(False)

            if len_cache is not None and layer_id < len(len_cache) and len_cache[layer_id] is not None:
                seq_len = len_cache[layer_id].detach().requires_grad_(False)
            else:
                seq_len = torch.ones(
                    (k.shape[0], k.shape[1], k.shape[2]),
                    device=k.device,
                    dtype=k.dtype,
                ).detach().requires_grad_(False)

            normalized.append((key, value, seq_len))

        return normalized

    # old tuple/list cache
    for layer_id, layer in enumerate(past_key_values):
        if layer is None or len(layer) < 2:
            continue

        k = layer[0]
        v = layer[1]

        if k is None or v is None:
            continue
        if not hasattr(k, "shape") or not hasattr(v, "shape"):
            continue
        if k.numel() == 0 or v.numel() == 0:
            continue

        if method == "asymkv_forwardonly":
            key = k.detach().requires_grad_(False)
        else:
            key = k.detach().requires_grad_(True)
            key.register_hook(make_stable_grad_hook(layer_id))

        value = v.detach().requires_grad_(False)

        if len(layer) >= 3 and layer[2] is not None:
            seq_len = layer[2].detach().requires_grad_(False)
        else:
            seq_len = torch.ones(
                (k.shape[0], k.shape[1], k.shape[2]),
                device=k.device,
                dtype=k.dtype,
            ).detach().requires_grad_(False)

        normalized.append((key, value, seq_len))

    return normalized


def write_compressed_kv_back_to_cache(native_cache, compressed_kv, full_layer_indices):
    """
    Write compressed [(k, v, seq_len), ...] back into native DynamicCache.
    Only updates full-attention layers; leaves linear-attention states untouched.
    """
    if native_cache is None:
        return compressed_kv

    if not (hasattr(native_cache, "key_cache") and hasattr(native_cache, "value_cache")):
        return compressed_kv

    if not hasattr(native_cache, "len_cache"):
        native_cache.len_cache = [None for _ in range(len(native_cache.key_cache))]

    for local_idx, layer in enumerate(compressed_kv):
        if layer is None or len(layer) < 3:
            continue

        real_layer_id = full_layer_indices[local_idx]
        k, v, seq_len = layer

        native_cache.key_cache[real_layer_id] = k.detach()
        native_cache.value_cache[real_layer_id] = v.detach()
        native_cache.len_cache[real_layer_id] = seq_len.detach()

    return native_cache


def write_compressed_kv_back_to_cache(native_cache, compressed_kv, full_layer_indices):
    """
    Write compressed [(k, v, seq_len), ...] back into native DynamicCache.
    Only updates full-attention layers; leaves linear-attention states untouched.
    """
    if native_cache is None:
        return compressed_kv

    if not (hasattr(native_cache, "key_cache") and hasattr(native_cache, "value_cache")):
        return compressed_kv

    if not hasattr(native_cache, "len_cache"):
        native_cache.len_cache = [None for _ in range(len(native_cache.key_cache))]

    for local_idx, layer in enumerate(compressed_kv):
        if layer is None or len(layer) < 3:
            continue

        real_layer_id = full_layer_indices[local_idx]
        k, v, seq_len = layer

        native_cache.key_cache[real_layer_id] = k.detach()
        native_cache.value_cache[real_layer_id] = v.detach()
        native_cache.len_cache[real_layer_id] = seq_len.detach()

    return native_cache

def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        choices=[
            "gemma-1.1-2b",
            "gemma-1.1-7b",
            "Mistral-7B-Instruct-v0.3",
            "Llama-3.1-8B-Instruct",
            "Qwen2-7B-Instruct",
            "Qwen2.5-7B-Instruct",
            "Qwen3.5-0.8B",
        ],
    )
    parser.add_argument('--method', type=str, default="asymkv", choices=["llm","asymkv","asymkv_nohess","asymkv_forwardonly"])
    parser.add_argument('--e', action='store_true', help="Evaluate on LongBench-E")
    return parser.parse_args(args)

def build_chat(prompt, model_name,tokenizer):
    if "llama2" in model_name:
        prompt=f"[INST]{prompt}[/INST]"
    elif "Llama-3" in model_name:
        prompt=f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    elif "Qwen" in model_name or "Mistral" in model_name:
        chat = [{"role": "system", "content": "You are a helpful assistant."},{"role": "user", "content": prompt}]
        prompt = tokenizer.apply_chat_template(chat, tokenize=False,add_generation_prompt=True)
    elif "gemma" in model_name:
        chat = [{"role": "user", "content": prompt}]
        prompt = tokenizer.apply_chat_template(chat, tokenize=False,add_generation_prompt=True)
    return prompt

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

def load_model_and_tokenizer(path, model_name, device, method):
    log("LOAD A: start tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

    log("LOAD B: start config")
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    config._attn_implementation = "eager"

    log("LOAD C: start model.from_pretrained")
    model = AutoModelForCausalLM.from_pretrained(
        path,
        config=config,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )

    log("LOAD D: start model.to(device)")
    model = model.to(device)

    log("LOAD E: tokenizer/model basic setup")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        else:
            tokenizer.pad_token_id = 0

    model = model.eval()
    log("LOAD F: done")
    return model, tokenizer 

@torch.no_grad()
def greedy_generate(model, tokenizer, input_ids, past_key_values, max_gen_len, model_name = "llama"):
    generated_ids = [input_ids.item()]
    pred_token_idx=input_ids
    for _ in range(max_gen_len - 1):
        outputs = model(
            input_ids=pred_token_idx,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
        generated_ids.append(pred_token_idx.item())
        generated_text = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
            spaces_between_special_tokens=False
        ).strip()
        if "llama" in model_name.lower() and (pred_token_idx[0].item() == tokenizer.eos_token_id or pred_token_idx[0].item() == 128009):
            break
        if "qwen" in model_name.lower() and (pred_token_idx[0].item() == tokenizer.eos_token_id or tokenizer.decode(pred_token_idx[0]) == "<|im_end|>"):
            break
        if "mistral" in model_name.lower() and (pred_token_idx[0].item() == tokenizer.eos_token_id or tokenizer.decode(pred_token_idx[0]) == "[/INST]"):
            break
    return generated_text

def post_process(response, model_name):
    if "xgen" in model_name:
        response = response.strip().replace("Assistant:", "")
    elif "internlm" in model_name:
        response = response.split("<eoa>")[0]
    return response

def get_pred(model, tokenizer, rank, world_size, data_all, max_gen, prompt_format, dataset, device, model_name, out_path, method):
    data = data_all[rank::world_size]
    k_seq_dim = v_seq_dim = 2
    recent_size = 512

    if method in ["asymkv", "asymkv_nohess", "asymkv_forwardonly"]:
        enable_asymkv_attention(model_name,model)

    for json_obj in tqdm(data, desc=f"Processing dataset {dataset} on rank {rank}"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        sample_start_time = time.time()

        if method in ["asymkv", "asymkv_nohess", "asymkv_forwardonly"]:
            kv_cache=AsymKVCache(
                start_size=32,
                recent_size=recent_size,
                k_seq_dim=k_seq_dim,
                v_seq_dim=v_seq_dim,
            )
        else:
            kv_cache=None

        past_key_values = None

        if dataset in ["lsht", "trec", "triviaqa", "samsum"] or dataset in ["lcc", "repobench-p"]:
            prompt = prompt_format.format(**json_obj)
        else:
            prompt = build_chat(prompt_format.format(**json_obj), model_name, tokenizer)

        input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
        context_length = input.input_ids.shape[-1]

        input_window = 256
        outputs = None
        hessian_diagnoal = []
        attns_global = []
        delta_idx = 0
        alpha = 0

        for idx in range(0, context_length - 1, input_window):
            if idx + input_window < context_length:
                input_ids = input.input_ids[:, idx: idx + input_window].to(device)
            elif idx > context_length:
                input_ids = input.input_ids[:, idx - input_window:].to(device)
            else:
                input_ids = input.input_ids[:, idx:].to(device)

            if kv_cache is not None and past_key_values is not None:
                if method in ["asymkv", "asymkv_nohess", "asymkv_forwardonly"]:
                    text_cfg = getattr(model.config, "text_config", model.config)
                    layer_types = getattr(text_cfg, "layer_types", None)

                    if layer_types is not None:
                        full_attn_idx = next(i for i, t in enumerate(layer_types) if t == "full_attention")
                        attn_module = model.model.layers[full_attn_idx].self_attn
                    else:
                        attn_module = model.model.layers[0].self_attn

                    num_key_value_groups = attn_module.num_key_value_groups

                    for param in model.parameters():
                        param.requires_grad = False

                    native_past_key_values = past_key_values

                    key_value_list = normalize_past_key_values_for_asymkv(
                        native_past_key_values, method
                    )

                    compressed_input_kv = tuple(key_value_list)

                    if method == "asymkv_forwardonly":
                        with torch.no_grad():
                            outputs = model(
                                input_ids=input_ids,
                                past_key_values=native_past_key_values,
                                use_cache=True,
                                output_attentions=True,
                            )
                        attns = outputs.attentions
                        past_key_values = outputs.past_key_values
                        hessian_diagnoal_local = None
                    else:
                        outputs = model(
                            input_ids=input_ids,
                            past_key_values=native_past_key_values,
                            use_cache=True,
                            output_attentions=True,
                            labels=input_ids
                        )

                        loss = outputs.loss.float()
                        attns = outputs.attentions
                        past_key_values = outputs.past_key_values
                        hessian_diagnoal_local = None

                        if not torch.isfinite(loss):
                            print(f"[WARN] non-finite loss before backward at idx {idx}: {loss.item()}")
                        else:
                            loss.backward()

                            grad_bad = False
                            bad_layer = None

                            for layer_id, layer in enumerate(past_key_values):
                                k_grad = layer[0].grad
                                if k_grad is not None and (not torch.isfinite(k_grad).all()):
                                    grad_bad = True
                                    bad_layer = layer_id
                                    break

                            if grad_bad:
                                print(f"[WARN] non-finite key gradient after backward at idx {idx}, layer {bad_layer}")
                            else:
                                if method == "asymkv_nohess":
                                    hessian_diagnoal_local = None
                                    hessian_diagnoal = None
                                else:
                                    if (not hessian_diagnoal) or (hessian_diagnoal[0][0].shape[-2] < recent_size + input_window + 32):
                                        hessian_diagnoal = []
                                        for layer in past_key_values:
                                            layer_gradients = []

                                            key_grad = torch.nan_to_num(layer[0].grad, nan=0.0, posinf=1e2, neginf=-1e2)
                                            key_grad = torch.clamp(key_grad, min=-1e2, max=1e2)

                                            layer_gradients.append(key_grad)
                                            layer_gradients.append(None)

                                            hessian_diagnoal.append(tuple(layer_gradients))

                                        hessian_diagnoal_local = hessian_diagnoal
                                    else:
                                        hessian_diagnoal_local = []
                                        for i, layer in enumerate(past_key_values):
                                            layer_gradients = []

                                            prev_h = torch.nan_to_num(hessian_diagnoal[i][0], nan=0.0, posinf=1e4, neginf=-1e4)
                                            curr_g = torch.nan_to_num(layer[0].grad, nan=0.0, posinf=1e4, neginf=-1e4)

                                            hk_part1 = ((1 / delta_idx) + alpha) * curr_g[:, :, :prev_h.shape[2], :] + \
                                                    ((((delta_idx - 1) / delta_idx) - alpha) * prev_h)
                                            hk_part2 = curr_g[:, :, prev_h.shape[2]:, :]
                                            hk = torch.cat((hk_part1, hk_part2), dim=2)

                                            layer_gradients.append(hk)
                                            layer_gradients.append(None)
                                            hessian_diagnoal_local.append(tuple(layer_gradients))

                                        hessian_diagnoal = hessian_diagnoal_local

                    attn_mem_mb = 0.0
                    for attn in attns:
                        if attn is None:
                            continue
                        attn_mem_mb += attn.numel() * attn.element_size() / 1024 / 1024
                    log(f"[ATTN] total_attn_mem={attn_mem_mb:.2f}MB")

                    torch.cuda.empty_cache()

                    attns_global = [attn for attn in attns if attn is not None]

                    for idx in [3, 7, 11, 15, 19, 23]:
                        k = past_key_values.key_cache[idx]
                        print(
                            "DEBUG full layer", idx, "is None?", k is None,
                            None if k is None else tuple(k.shape)
                        )

                    full_kv = extract_full_attention_kv(model, past_key_values)

                    compressed_input_kv = normalize_past_key_values_for_asymkv(
                        full_kv,
                        method
                    )
                    pre_total_tokens, pre_layer_lens = summarize_kv_cache(compressed_input_kv)

                    if len(compressed_input_kv) == 0:
                        log("[KV] skip compression because no full-attention KV is available yet")
                        compressed_kv = compressed_input_kv
                    else:
                        compressed_kv, hessian_diagnoal_local = kv_cache(
                            compressed_input_kv,
                            attns_global,
                            num_key_value_groups,
                            hessian_diagnoal_local,
                            return_Cache=True
                        )

                    post_total_tokens, post_layer_lens = summarize_kv_cache(compressed_kv)
                    log(f"[KV] before total_tokens={pre_total_tokens}, after total_tokens={post_total_tokens}")

                    full_layer_indices = [
                        i for i, layer in enumerate(model.model.layers)
                        if hasattr(layer, "layer_type") and layer.layer_type == "full_attention"
                    ]
                    past_key_values = write_compressed_kv_back_to_cache(
                        native_past_key_values,
                        compressed_kv,
                        full_layer_indices
                    )

                    if hessian_diagnoal_local == []:
                        hessian_diagnoal = None
                    else:
                        hessian_diagnoal = hessian_diagnoal_local

            with torch.no_grad():
                outputs = model(
                    input_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                past_key_values = outputs.past_key_values

            delta_idx += 1

        pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)

        pred = greedy_generate(
            model, tokenizer, pred_token_idx, past_key_values, max_gen_len=max_gen, model_name=model_name
        )
        pred = post_process(pred, model_name)

        with open(out_path, "a", encoding="utf-8") as f:
            json.dump(
                {
                    "pred": pred,
                    "answers": json_obj["answers"],
                    "all_classes": json_obj["all_classes"],
                    "length": json_obj["length"]
                },
                f,
                ensure_ascii=False
            )
            f.write('\n')

        sample_elapsed = time.time() - sample_start_time
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / 1024 / 1024
        print(
            f"[STAT] method={method} dataset={dataset} length={context_length} "
            f"time={sample_elapsed:.2f}s peak_mem={peak_mem_mb:.2f}MB",
            flush=True
        )

    if world_size > 1:
        dist.barrier()

if __name__ == '__main__':
    log("STEP 0: script started")
    seed_everything(42)
    args = parse_args()
    log(f"STEP 1: args parsed -> model={args.model}, method={args.method}, e={args.e}")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    log(f"STEP 2: local_rank={local_rank}, world_size={world_size}")

    if world_size > 1:
        dist.init_process_group(backend='nccl')
        log("STEP 3: distributed initialized")

    log("STEP 4: loading config files")
    model2path = json.load(open("config/model2path.json", "r"))
    model2maxlen = json.load(open("config/model2maxlen.json", "r"))

    log(f"STEP 5: model path -> {model2path[args.model]}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = args.model

    if args.e:
        datasets = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "gov_report", "multi_news",
            "trec", "triviaqa", "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
    else:
        datasets = ["2wikimqa"]

    log(f"STEP 6: datasets -> {datasets}")

    dataset2prompt = json.load(open("config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("config/dataset2maxlen.json", "r"))

    if local_rank == 0:
        if not os.path.exists("pred"):
            os.makedirs("pred")
        if not os.path.exists("pred_e"):
            os.makedirs("pred_e")
    log("STEP 7: output dirs ready")

    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    log(f"STEP 8: loading model on {device}")

    model, tokenizer = load_model_and_tokenizer(model2path[model_name], model_name, device, args.method)
    log("STEP 9: model loaded successfully")

    for dataset in datasets:
        log(f"STEP 10: loading dataset -> {dataset}")
        if args.e:
            data = load_dataset('THUDM/LongBench', f"{dataset}_e", split='test')
            if not os.path.exists(f"pred_e/{model_name}"):
                os.makedirs(f"pred_e/{model_name}")
            out_path = f"pred_e/{model_name}/{dataset}.jsonl"
        else:
            data = load_dataset(
                'THUDM/LongBench',
                dataset,
                split='test',
                trust_remote_code=True
            ).select(range(3))
            if not os.path.exists(f"pred/{args.method}/{model_name}"):
                os.makedirs(f"pred/{args.method}/{model_name}")
            out_path = f"pred/{args.method}/{model_name}/{dataset}.jsonl"

        log(f"STEP 11: dataset size -> {len(data)}")
        log(f"STEP 12: out_path -> {out_path}")

        if local_rank == 0 and os.path.exists(out_path):
            os.remove(out_path)

        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
        data_all = [data_sample for data_sample in data]

        log("STEP 13: entering get_pred()")
        get_pred(model, tokenizer, local_rank, world_size, data_all, max_gen, prompt_format, dataset, device, model_name, out_path, args.method)
        log("STEP 14: finished get_pred()")

    if world_size > 1:
        dist.destroy_process_group()

    log("STEP 15: script finished")