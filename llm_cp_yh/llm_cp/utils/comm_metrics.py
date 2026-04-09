import time, torch, torch.distributed as dist
from contextlib import contextmanager

_COMM = {"kv_bytes": 0, "kv_ms": 0.0, "tot_bytes": 0, "tot_ms": 0.0}
_IN_KV = False
_PREFILL_START_TIME = None

def reset_comm():
    global _PREFILL_START_TIME
    for k in _COMM:
        _COMM[k] = 0
    _PREFILL_START_TIME = None

def get_comm_tensor(device):
    return torch.tensor(
        [_COMM["kv_bytes"], _COMM["kv_ms"], _COMM["tot_bytes"], _COMM["tot_ms"]],
        device=device, dtype=torch.float64
    )

def _acc(nbytes, ms):
    _COMM["tot_bytes"] += nbytes
    _COMM["tot_ms"] += ms
    if _IN_KV:
        _COMM["kv_bytes"] += nbytes
        _COMM["kv_ms"] += ms

def _tensor_bytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()

def _sum_bytes_from_args(args) -> int:
    total = 0
    for a in args:
        if torch.is_tensor(a):
            total += _tensor_bytes(a)
        elif isinstance(a, (list, tuple)) and len(a) and torch.is_tensor(a[0]):
            total += sum(_tensor_bytes(x) for x in a)
    return total

@contextmanager
def kv_phase():
    global _IN_KV
    _IN_KV = True
    try:
        yield
    finally:
        _IN_KV = False

def aggregate_run_metrics(local_comm: torch.Tensor, wall_ms: float, gpu_ms: float, device: torch.device):
    """
    local_comm: shape (4,) float64 tensor = [kv_bytes, kv_ms, tot_bytes, tot_ms]
    wall_ms, gpu_ms: local (float)
    return: dict with sums/max across ranks
    """
    # Bytes: SUM across ranks
    bytes_tensor = local_comm[[0, 2]].clone()  # [kv_bytes, tot_bytes]
    dist.all_reduce(bytes_tensor, op=dist.ReduceOp.SUM)
    kv_bytes_sum, comm_bytes_sum = bytes_tensor.tolist()

    # Time (comm): MAX across ranks
    time_tensor = local_comm[[1, 3]].clone()   # [kv_ms, tot_ms]
    dist.all_reduce(time_tensor, op=dist.ReduceOp.MAX)
    kv_time_max, comm_time_max = time_tensor.tolist()

    # Wall/GPU times: MAX across ranks
    t_wall = torch.tensor([wall_ms], device=device, dtype=torch.float64)
    t_gpu  = torch.tensor([gpu_ms],  device=device, dtype=torch.float64)
    dist.all_reduce(t_wall, op=dist.ReduceOp.MAX)
    dist.all_reduce(t_gpu,  op=dist.ReduceOp.MAX)
    wall_ms_max = float(t_wall.item())
    gpu_ms_max  = float(t_gpu.item())

    return {
        "kv_bytes_sum":   kv_bytes_sum,
        "comm_bytes_sum": comm_bytes_sum,
        "kv_time_max":    kv_time_max,
        "comm_time_max":  comm_time_max,
        "wall_ms_max":    wall_ms_max,
        "gpu_ms_max":     gpu_ms_max,
    }