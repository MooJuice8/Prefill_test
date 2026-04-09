# Pipeline: Input Processing → Communication → Prefill End

## Overview
This document explains the complete flow from input tokens to prefill completion, specifically focusing on **why GQA expansion happens before collective communication calls**.

## Complete Pipeline Flow

### Step 1: Input Processing
```
Input IDs [batch, seq_len] 
  ↓
Embedding Layer
  ↓
Hidden States [batch, seq_len, hidden_dim]  (e.g., 3584 for Qwen2.5-7B)
```

### Step 2: Attention Layer Forward Pass (Per Layer)

#### 2.1: Hidden States → Q, K, V Projections
```python
# Inside HuggingFace Attention Layer (e.g., Qwen2Attention)
hidden_states → Linear_Q → query [batch, seq_len, num_heads * head_dim]
hidden_states → Linear_K → key   [batch, seq_len, num_kv_heads * head_dim]  # 4 heads for GQA
hidden_states → Linear_V → value [batch, seq_len, num_kv_heads * head_dim]  # 4 heads for GQA
```

**At this point:**
- Q: `[1, 8192, 3584]` = 29.4M elements (32 heads × 112)
- K: `[1, 8192, 448]` = 3.67M elements (4 heads × 112)  ← **NOT YET EXPANDED**
- V: `[1, 8192, 448]` = 3.67M elements (4 heads × 112)  ← **NOT YET EXPANDED**

#### 2.2: Reshape to Multi-Head Format
```python
# Reshape for attention computation
query = query.reshape(batch, seq_len, num_heads, head_dim)        # [1, 8192, 32, 112]
key = key.reshape(batch, seq_len, num_kv_heads, head_dim)         # [1, 8192, 4, 112]
value = value.reshape(batch, seq_len, num_kv_heads, head_dim)     # [1, 8192, 4, 112]
```

#### 2.3: **GQA EXPANSION HAPPENS HERE** ⚠️
```python
# Inside HuggingFace Attention Layer (before SDPA call)
# This is where K and V are expanded to match Q's head count
repeat_factor = num_heads // num_kv_heads  # 32 / 4 = 8

# Expansion happens via repeat_interleave or similar
key = key.repeat_interleave(repeat_factor, dim=2)    # [1, 8192, 32, 112]
value = value.repeat_interleave(repeat_factor, dim=2) # [1, 8192, 32, 112]
```

**After expansion:**
- Q: `[1, 8192, 32, 112]` = 29.4M elements
- K: `[1, 8192, 32, 112]` = 29.4M elements  ← **NOW EXPANDED**
- V: `[1, 8192, 32, 112]` = 29.4M elements  ← **NOW EXPANDED**

#### 2.4: Call SDPA (Scaled Dot Product Attention)
```python
# Inside HuggingFace Attention Layer
output = F.scaled_dot_product_attention(
    query,    # [1, 8192, 32, 112]
    key,      # [1, 8192, 32, 112]  ← Already expanded!
    value,    # [1, 8192, 32, 112]  ← Already expanded!
    ...
)
```

### Step 3: CP Dispatcher Intercepts SDPA Call

#### 3.1: DTensor Op Dispatcher
```python
# In _attention.py: _sdpa_handler()
# When F.scaled_dot_product_attention is called, the CP dispatcher intercepts it
# The dispatcher receives Q, K, V that are ALREADY EXPANDED
```

#### 3.2: Route to Ring Attention
```python
# _scaled_dot_product_ring_flash_attention()
# Receives: query, key, value (all already expanded to 32 heads)
# Calls: _templated_ring_attention()
```

### Step 4: Ring Attention Communication

#### 4.1: Prepare K+V Buffer for Communication
```python
# In _templated_ring_attention(), line 432
# key and value are already expanded to [1, 8192, 32, 112] each
next_kv = torch.cat([key.flatten(), value.flatten()])
# key.flatten() = 29.4M elements
# value.flatten() = 29.4M elements
# next_kv = 58.7M elements (2x hidden state size!)
```

#### 4.2: All-Gather Communication
```python
# In _AllGatherRotater.exchange_buffers()
# This is where the actual NCCL all-gather happens
rotater.exchange_buffers(next_kv)  # 58.7M elements per rank
```

**Why the buffer is 2x hidden state:**
- K and V are **already expanded** to match Q's head count (32 heads)
- Each of K and V has the same size as the hidden state (29.4M elements)
- K+V = 2 × hidden_state = 58.7M elements

### Step 5: Attention Computation (Per Rotation Step)
```python
# For each rotation step in ring attention:
# 1. Receive K+V from previous rank
# 2. Compute attention with local Q and received K+V
# 3. Send local K+V to next rank
```

### Step 6: Output Processing
```
Attention Output [batch, seq_len, hidden_dim]
  ↓
Feed-Forward Network
  ↓
Next Layer (repeat from Step 2)
  ↓
...
  ↓
Final Output
```

## Why GQA Expansion Happens Before Communication

### The Key Insight
**GQA expansion happens in the HuggingFace transformers attention layer, NOT in the CP code.**

### Timeline:
1. **Hidden states** → Q, K, V projections (in model)
2. **GQA expansion** → K, V expanded to match Q (in model) ← **HAPPENS HERE**
3. **SDPA call** → `F.scaled_dot_product_attention(Q, K, V)` (in model)
4. **CP dispatcher intercepts** → Receives already-expanded K, V
5. **Ring attention** → Communicates expanded K+V buffer

### Why This Design?

1. **Flash Attention Requirement**: Flash Attention kernels expect K and V to have the same number of heads as Q. The expansion must happen before the SDPA call.

2. **Model-Level Logic**: GQA expansion is part of the model's attention mechanism, not a communication optimization. It's implemented in the model code (HuggingFace transformers).

3. **CP is Transparent**: Context Parallelism is designed to be transparent to the model. It intercepts SDPA calls but doesn't modify the model's internal logic.

### The Trade-off

**Baseline (Current):**
- Communicates: Expanded K+V = 58.7M elements (2x hidden state)
- Benefit: Works with any model without modification
- Drawback: Can't exploit GQA's smaller K+V size

**Recomputation (Optimization):**
- Communicates: Hidden states = 29.4M elements (1x hidden state)
- Benefit: 50% communication reduction
- Drawback: Requires recomputing K/V on receiver side

## Summary

```
Input → Embedding → Hidden States
  ↓
Attention Layer:
  ├─ Q Projection → [32 heads]
  ├─ K Projection → [4 heads]  ← GQA
  ├─ V Projection → [4 heads]  ← GQA
  ├─ **GQA EXPANSION** → K,V → [32 heads each]  ← HAPPENS HERE
  └─ SDPA Call → F.scaled_dot_product_attention(Q, K, V)
       ↓
CP Dispatcher Intercepts:
  ├─ Receives: Q[32], K[32], V[32]  ← Already expanded!
  └─ Ring Attention:
       ├─ Prepare buffer: K[32] + V[32] = 58.7M elements
       ├─ All-Gather: 58.7M elements per rank
       └─ Compute attention per rotation step
```

**The answer to "why GQA expansion is done before collective calls":**
- Because it's part of the model's attention mechanism, not the communication layer
- Flash Attention requires K and V to match Q's head count
- CP intercepts SDPA calls but doesn't modify the model's internal logic
- The expansion happens in HuggingFace transformers code, before the SDPA call reaches CP



