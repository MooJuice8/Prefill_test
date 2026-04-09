from . import comm_metrics as cm

def _mk_nvtx_name(op: str, nbytes: int) -> str:
    mb = nbytes / 1e6
    return f"KV_COMM::{op}::{mb:.1f}MB" if cm._IN_KV else f"COMM::{op}::{mb:.1f}MB"