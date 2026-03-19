# AsymKV on Qwen

## Environment
- PyTorch 2.7.1
- Transformers 4.44.2
- GPU: RTX 5060 Laptop (8GB)

## How to Run

### Qwen2.5
python pred.py --model Qwen2.5-7B-Instruct --method asymkv_forwardonly

### Qwen3.5
python pred.py --model Qwen3.5-xxx --method asymkv_forwardonly

## Key Modifications
- Patch attention forward
- Add backward-based importance scoring
- KV cache compression + write-back
- NaN fix (gradient stabilization)

## Notes
- Only full-attention layers are patched in Qwen3.5