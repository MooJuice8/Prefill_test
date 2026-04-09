# `enable_gqa` Switch: Where It Is and How It Expands

## Where `enable_gqa` Is Located

### 1. PyTorch API Definition

**Location**: `torch/nn/functional.py` (line 5808)

```python
scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0,
    is_causal=False, scale=None, enable_gqa=False) -> Tensor:
```

This is the main API entry point. The `enable_gqa` parameter is passed through to the underlying implementation.

### 2. Reference Implementation (Python Fallback)

**Location**: `torch/nn/functional.py` (lines 5833-5835)

```python
if enable_gqa:
    key = key.repeat_interleave(query.size(-3)//key.size(-3), -3)
    value = value.repeat_interleave(query.size(-3)//value.size(-3), -3)
```

**How it expands:**
- `query.size(-3)` = number of query heads (e.g., 32)
- `key.size(-3)` = number of KV heads (e.g., 4)
- `query.size(-3)//key.size(-3)` = repeat factor (e.g., 32//4 = 8)
- `repeat_interleave(..., -3)` = repeats along the head dimension (dimension -3)

**Example:**
```python
# Input shapes:
# query: [batch, 32, seq_len, head_dim]
# key:   [batch, 4, seq_len, head_dim]
# value: [batch, 4, seq_len, head_dim]

# After expansion (enable_gqa=True):
# key:   [batch, 32, seq_len, head_dim]  # Each of 4 heads repeated 8 times
# value: [batch, 32, seq_len, head_dim]  # Each of 4 heads repeated 8 times
```

### 3. Flex Attention Implementation

**Location**: `torch/nn/attention/flex_attention.py` (lines 1330-1343)

```python
if (not enable_gqa) and query.size(-3) != key.size(-3):
    raise ValueError(
        f"Expect query and key/value to have the same number of heads "
        f"but got Hq={query.size(-3)} and Hkv={key.size(-3)}. "
        f"Try setting enable_gqa=True for GQA."
    )
if enable_gqa:
    Hq = query.size(1)
    Hkv = key.size(1)
    if Hq % Hkv != 0:
        raise ValueError(
            f"Expect number of query heads to be a multiple of kv heads for GQA "
            f"but got Hq={Hq} and Hkv={Hkv}."
        )
```

**Note**: Flex attention validates GQA but doesn't expand - it relies on the kernels to handle GQA natively.

### 4. Causal Bias Implementation

**Location**: `torch/nn/attention/bias.py` (lines 230-231, 281)

```python
sdpa_params = SDPAParams(
    query, key, value, None, dropout_p, is_causal, enable_gqa
)
# ...
return F.scaled_dot_product_attention(
    query, key, value,
    attn_mask=attn_mask._materialize(query.device),
    dropout_p=dropout_p,
    is_causal=False,
    scale=scale,
    enable_gqa=enable_gqa,  # Passed through
)
```

The `enable_gqa` flag is passed to `SDPAParams` and then to the actual SDPA call.

## How Expansion Works

### The `repeat_interleave` Operation

**Syntax**: `tensor.repeat_interleave(repeats, dim)`

**What it does:**
- Repeats each element along the specified dimension
- `repeats` can be an integer (same for all) or a tensor (per-element)

**For GQA expansion:**
```python
key = key.repeat_interleave(query.size(-3)//key.size(-3), -3)
```

**Step-by-step:**
1. Calculate repeat factor: `32 // 4 = 8`
2. For each KV head, repeat it 8 times along dimension -3 (head dimension)
3. Result: 4 heads → 32 heads (each original head appears 8 times)

**Visual Example:**
```
Original key shape: [1, 4, 8192, 112]
After repeat_interleave(8, -3):
  Head 0 → [Head 0, Head 0, Head 0, Head 0, Head 0, Head 0, Head 0, Head 0]
  Head 1 → [Head 1, Head 1, Head 1, Head 1, Head 1, Head 1, Head 1, Head 1]
  Head 2 → [Head 2, Head 2, Head 2, Head 2, Head 2, Head 2, Head 2, Head 2]
  Head 3 → [Head 3, Head 3, Head 3, Head 3, Head 3, Head 3, Head 3, Head 3]
Result: [1, 32, 8192, 112]
```

## When Expansion Happens

### Path 1: Python Fallback (Reference Implementation)
- **When**: `enable_gqa=True` and no optimized kernel is available
- **Where**: `torch/nn/functional.py` lines 5833-5835
- **How**: Explicit `repeat_interleave` before attention computation

### Path 2: Optimized Kernels (Flash Attention, etc.)
- **When**: `enable_gqa=True` and optimized kernel is available
- **Where**: Inside the C++/CUDA kernels
- **How**: 
  - Flash Attention kernels handle GQA natively (no explicit expansion)
  - Uses pointer arithmetic and indexing to map query heads to KV heads
  - See `flash-attention/hopper/pack_gqa.h` for implementation

### Path 3: HuggingFace Transformers (Model Layer)
- **When**: Before calling SDPA
- **Where**: In the attention layer's forward pass
- **How**: Explicit expansion using `repeat_interleave` or similar
- **Why**: Ensures compatibility with all backends

## Key Code Locations Summary

| Location | File | Lines | Purpose |
|----------|------|-------|---------|
| API Definition | `torch/nn/functional.py` | 5808 | Function signature |
| Reference Implementation | `torch/nn/functional.py` | 5833-5835 | Python fallback expansion |
| Flex Attention | `torch/nn/attention/flex_attention.py` | 1330-1343 | Validation only |
| Causal Bias | `torch/nn/attention/bias.py` | 230-231, 281 | Pass-through to SDPA |
| Flash Attention Kernels | `flash-attention/hopper/pack_gqa.h` | Various | Native GQA support |

## Important Notes

1. **Expansion is Optional**: If `enable_gqa=False`, PyTorch expects Q, K, V to have the same number of heads.

2. **Kernel Support Varies**: 
   - Flash Attention: Supports native GQA (no expansion needed)
   - Memory-Efficient Attention: May require expansion
   - Python Fallback: Always expands

3. **HuggingFace Choice**: HuggingFace expands in the model layer for consistency, regardless of `enable_gqa` flag.

4. **Dimension -3**: The head dimension is typically dimension 1 (0-indexed) or -3 (from the end) in the shape `[batch, heads, seq_len, head_dim]`.

## Example Usage

```python
import torch
import torch.nn.functional as F

# GQA setup: 32 query heads, 4 KV heads
query = torch.randn(1, 32, 8192, 112)  # 32 heads
key = torch.randn(1, 4, 8192, 112)     # 4 heads
value = torch.randn(1, 4, 8192, 112)   # 4 heads

# With enable_gqa=True, PyTorch expands K and V internally
output = F.scaled_dot_product_attention(
    query, key, value,
    enable_gqa=True  # This triggers expansion
)

# Internally, this becomes:
# key_expanded = key.repeat_interleave(32//4, -3)   # [1, 32, 8192, 112]
# value_expanded = value.repeat_interleave(32//4, -3)  # [1, 32, 8192, 112]
# Then: attention(query, key_expanded, value_expanded)
```

## Summary

The `enable_gqa` switch:
- **Location**: `torch.nn.functional.scaled_dot_product_attention` parameter
- **Expansion method**: `repeat_interleave(repeat_factor, -3)` along head dimension
- **When**: In Python fallback path, or in model layer (HuggingFace)
- **Why**: To make GQA work with kernels that expect matching head counts
- **Result**: K and V tensors expanded from `[batch, num_kv_heads, seq_len, head_dim]` to `[batch, num_heads, seq_len, head_dim]`


