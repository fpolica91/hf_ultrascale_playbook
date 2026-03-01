import os
import torch
import torch.distributed as dist



class ProcessGroupManager:
    def __init__(self, tensor_parallel_size: int, compute_parallel_size: int, pipeline_parallel_size: int, data_parallel_size: int):
        self.global_rank = dist.get_rank() # the rank of the current process
        self.world_size = dist.get_world_size()  # the total number of nodes
        self.local_rank = int(os.environ.get("LOCAL_RANK", self.global_rank % self.world_size))
        assert self.world_size == tensor_parallel_size * compute_parallel_size * pipeline_parallel_size * data_parallel_size, f"World size ({self.world_size}) != TP ({tensor_parallel_size}) * CP ({compute_parallel_size}) * PP ({pipeline_parallel_size}) * DP ({data_parallel_size})"

        self.grid = torch.arange(
            self.world_size
        ).view(
            data_parallel_size,
            pipeline_parallel_size,
            compute_parallel_size,
            tensor_parallel_size
        )
        self.dp_rank, self.pp_rank, self.cp_rank, self.tp_rank = (self.grid == self.global_rank).nonzero().flatten().tolist()
        
        self.tp_group = dist.new_subgroups_by_enumeration(
            ranks_per_subgroup_list=[
                self.grid[d,p,c,:].tolist() 
                for d in range(data_parallel_size) 
                for p in range(pipeline_parallel_size) 
                for c in range(compute_parallel_size)
            ]
        )[0]

        self.cp_group = dist.new_subgroups_by_enumeration(
            ranks_per_subgroup_list=[
                self.grid[d,p,:,t].tolist() 
                for d in range(data_parallel_size) 
                for p in range(pipeline_parallel_size) 
                for t in range(tensor_parallel_size)
            ]
        )[0]

        self.pp_group = dist.new_subgroups_by_enumeration(
            ranks_per_subgroup_list=[
                self.grid[d,:,c,t].tolist() 
                for d in range(data_parallel_size) 
                for c in range(compute_parallel_size) 
                for t in range(tensor_parallel_size)
            ]
        )[0]

        self.dp_group = dist.new_subgroups_by_enumeration(
            ranks_per_subgroup_list=[
                self.grid[:,p,c,t].tolist() 
                for p in range(pipeline_parallel_size) 
                for c in range(compute_parallel_size) 
                for t in range(tensor_parallel_size)
            ]
        )[0]

        self.cp_dp_group = dist.new_subgroups_by_enumeration(
            ranks_per_subgroup_list=[
                self.grid[:, p, :, t].flatten().tolist() 
                for p in range(pipeline_parallel_size) 
                for t in range(tensor_parallel_size)
            ]
        )[0]
        self.pp_dp_group = dist.new_subgroups_by_enumeration(
            ranks_per_subgroup_list=[self.grid[:, :, c, t].flatten().tolist() 
                for c in range(compute_parallel_size) 
                for t in range(tensor_parallel_size)
            ]
        )[0]


        self.world_group = dist.group.WORLD

        self.tp_group_ids = self.grid[self.dp_rank, self.pp_rank, self.cp_rank, :].tolist()
        self.cp_group_ids = self.grid[self.dp_rank, self.pp_rank, :, self.tp_rank].tolist()
        self.pp_group_ids = self.grid[self.dp_rank, :, self.cp_rank, self.tp_rank].tolist()
        self.dp_group_ids = self.grid[:, self.pp_rank, self.cp_rank, self.tp_rank].tolist()


        # tensor parallelism
        self.tp_world_size = dist.get_world_size(group=self.tp_group)
        self.tp_first_rank = self.tp_group_ids[0]
        self.tp_last_rank = self.tp_group_ids[-1]

        # context parallelism
        self.cp_world_size = dist.get_world_size(group=self.cp_group)
        self.cp_first_rank = self.cp_group_ids[0]
        self.cp_last_rank = self.cp_group_ids[-1]
        self.cp_send_rank = self.cp_group_ids[(self.cp_rank + 1) % self.cp_world_size]
        self.cp_recv_rank = self.cp_group_ids[(self.cp_rank - 1) % self.cp_world_size]

        # pipeline parallelism
        self.pp_world_size = dist.get_world_size(group=self.pp_group)
        self.pp_first_rank = self.pp_group_ids[0]
        self.pp_last_rank = self.pp_group_ids[-1]
        self.pp_is_first_stage = self.pp_rank == 0
        self.pp_is_last_stage = self.pp_rank == self.pp_world_size - 1
        self.pp_next_rank = None if self.pp_rank == self.pp_world_size -1 \
            else int(self.grid[self.dp_rank, self.pp_rank + 1, self.cp_rank, self.tp_rank].item())
        
        self.pp_prev_rank = None if self.pp_rank == 0 \
            else int(self.grid[self.dp_rank, self.pp_rank - 1, self.cp_rank, self.tp_rank].item())

      

        # Data parallelism
        self.dp_world_size = dist.get_world_size(group=self.dp_group)
        self.dp_first_rank = self.dp_group_ids[0]
        self.dp_last_rank = self.dp_group_ids[-1]
        
        # Context + Data paralellism
        self.cp_dp_world_size = dist.get_world_size(group=self.cp_dp_group)


if __name__ == "__main__":
    dist.init_process_group(backend="nccl")
    manager = ProcessGroupManager(tensor_parallel_size=2,
                                  compute_parallel_size=1,
                                  pipeline_parallel_size=2,
                                  data_parallel_size=2)
    


    # print(manager.grid)
    print("global_rank: ", manager.global_rank)
    print("dp_rank: ", manager.dp_rank, end=" ")
    print("pp_rank: ", manager.pp_rank, end=" ")
    print("cp_rank: ", manager.cp_rank, end=" ")
    print("tp_rank: ", manager.tp_rank, end=" ")
    print("tp_group_ranks:", manager.grid[manager.dp_rank, manager.pp_rank, manager.cp_rank, :].tolist())
    print("="*100, "\n")
    print("cp_group_ranks:", manager.grid[manager.dp_rank, manager.pp_rank, :, manager.tp_rank].tolist())
    print("="*100, "\n")
    print("pp_group_ranks:", manager.grid[manager.dp_rank, :, manager.cp_rank, manager.tp_rank].tolist())
    print("="*100, "\n")
    print("dp_group_ranks:", manager.grid[:, manager.pp_rank, manager.cp_rank, manager.tp_rank].tolist())
    print("="*100, "\n")
    print("cp_dp_group_ranks:", manager.grid[:, manager.pp_rank, :, manager.tp_rank].flatten().tolist())
    print("="*100, "\n")
    print("pp_dp_group_ranks:", manager.grid[:, :, manager.cp_rank, manager.tp_rank].flatten().tolist())
    print("="*100, "\n")
    print("tp_world_size: ", manager.tp_world_size)
    print("tp_first_rank: ", manager.tp_first_rank)
    print("tp_last_rank: ", manager.tp_last_rank)
    print("cp_world_size: ", manager.cp_world_size)
    print("cp_first_rank: ", manager.cp_first_rank)
    print("cp_last_rank: ", manager.cp_last_rank)
    print("cp_send_rank: ", manager.cp_send_rank)
    print("cp_recv_rank: ", manager.cp_recv_rank)
    print("pp_world_size: ", manager.pp_world_size)
    dist.destroy_process_group()