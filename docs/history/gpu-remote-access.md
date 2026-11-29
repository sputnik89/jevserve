Use the following commands for accessing remote GPUs:
```
ssh kwzheng26@gw.cse.cuhk.edu.hk
ssh linux1
export SLURM_CONF=/opt1/slurm/gpu-slurm.conf
srun --account gpu --qos csci5540 -p csci5540 --gres=gpu:1 --pty /bin/bash
```