#!/bin/bash

echo "Started at $(date)";
echo "Running job $SLURM_JOB_NAME using $SLURM_JOB_CPUS_PER_NODE cpus per node with given JID $SLURM_JOB_ID on queue $SLURM_JOB_PARTITION";

start=`date +%s`

python robust_train.py --mode robust_train --attack pgd --model deeplabv3_resnet101 --dataset citys --crop_size 713 --data_root ./../datasets/citys --batch_size 2



end=`date +%s`
runtime=$((end-start))

echo Runtime: $runtime