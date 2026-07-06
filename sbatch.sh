#!/bin/bash

#sbatch -w gn12 -n 1 -o sbatch_log/job%j+${time}_sbatch_log.out torch_dist_3090.sh
sbatch -p 3090 -n 1 -o job%j+sbatch_log.out bashrun_mcgd.sh
# sbatch -p 3090 -n 1 -o job%j+sbatch_log.out bashrun-aba.sh
# sbatch -p 3090 -n 1 -o job%j+sbatch_log.out bashrun_largegradient.sh