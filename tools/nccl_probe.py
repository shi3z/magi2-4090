"""Model-free 2-GPU collective probe: all_to_all / all_reduce / all_gather loops.

If this hangs, the problem is the NCCL/hardware path; if it passes, the hang is in model code.
"""
import os
import time

import torch
import torch.distributed as dist

dist.init_process_group("nccl")
rank = dist.get_rank()
world = dist.get_world_size()
torch.cuda.set_device(rank % torch.cuda.device_count())
dev = torch.device("cuda", torch.cuda.current_device())
iters = int(os.environ.get("PROBE_ITERS", "200"))

x = torch.randn(world * 4096, 3072, device=dev, dtype=torch.bfloat16)
y = torch.empty_like(x)
t0 = time.time()
for i in range(iters):
    dist.all_to_all_single(y, x)
    torch.cuda.synchronize()
    if rank == 0 and i % 50 == 0:
        print(f"all_to_all iter {i} ok {time.time() - t0:.1f}s", flush=True)

z = torch.ones(1024, device=dev)
for i in range(iters):
    dist.all_reduce(z)
    torch.cuda.synchronize()
if rank == 0:
    print(f"all_reduce x{iters} ok", flush=True)

g = [torch.empty_like(x) for _ in range(world)]
for i in range(20):
    dist.all_gather(g, x)
    torch.cuda.synchronize()
if rank == 0:
    print(f"all_gather x20 ok, total {time.time() - t0:.1f}s", flush=True)
dist.destroy_process_group()
