from dataclasses import dataclass

import torch

from torch import distributed as dist

import os

@dataclass
class DistributedContext:
    is_distributed: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0

def initialize_distributed() -> DistributedContext:
    
    is_distributed = all(
        variable in os.environ
        for variable in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    )
   
    if not is_distributed:

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        return DistributedContext(
            is_distributed=False,
            rank=0,
            local_rank=0,
            world_size=1,
            device=device,
        )
    
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(
        backend="nccl",
    )

    return DistributedContext(
        is_distributed=True,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
    )

def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()

def synchronize_training_metrics(
        total_loss: float,
        correct: int,
        total: int,
        context: DistributedContext,
) -> tuple[float, float]:
    metrics = torch.tensor(
        [
            total_loss,
            correct,
            total,
        ],
        dtype=torch.float64,
        device=context.device,
    )

    if context.is_distributed:
        dist.all_reduce(
            metrics,
            op=dist.ReduceOp.SUM,
        )
    
    global_total_loss = metrics[0].item()
    global_correct = metrics[1].item()
    global_total = metrics[2].item()

    average_loss = global_total_loss / global_total
    accuracy = global_correct / global_total

    return average_loss, accuracy


