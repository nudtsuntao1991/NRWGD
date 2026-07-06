#!/bin/bash


#   VGG11BN or  HybridViTCIFARSmall
MODEL='HybridViTCIFARSmall'
# CIFAR10   or TinyImageNet
DATASET='CIFAR10'

##################### regular setting
# INIT_LR=0.01
# NUM_WORKERS=16
# BATCH_SIZE=128
# EPOCH=800    # real epoch = EPOCH /(NUM_WORKERS)
# MOMENTUM=0.99
# MOMENTUM1=0.9
# MOMENTUM2=0.99

# ##################### vision transformer
INIT_LR=0.01
NUM_WORKERS=16
BATCH_SIZE=128
EPOCH=800    # real epoch = EPOCH /(NUM_WORKERS)
MOMENTUM=0.9
MOMENTUM1=0.9
MOMENTUM2=0.9

##################### very poorly connected graph
# INIT_LR=0.01
# NUM_WORKERS=64
# BATCH_SIZE=32
# EPOCH=800    # real epoch = EPOCH /(NUM_WORKERS)
# MOMENTUM=0.99
# MOMENTUM1=0.9
# MOMENTUM2=0.99


LOGDIR='./log4/'
WEIGHT_DECAY=0.0001
BETA=0.999
EPS=1e-8
MAX_GRAD_NORM=1.0

SEEDS=(0 1 2 3 4)

if [ ! -d "$LOGDIR" ]; then
  mkdir -p "$LOGDIR"
fi

for SEED in "${SEEDS[@]}"
do
  echo "=================================================="
  echo "Running seed = ${SEED}"
  echo "=================================================="

##################################################
# GPU 0
################################################## 
TOPO='ring'   # all / ring /  meshgrid / exponential 
OPT='NMCGD'   # MCGD / NMCGD / VRNRWGD / AdaFormRW / RWGClip

JOB_NAME=${MODEL}_${DATASET}_topo-${TOPO}_worker-${NUM_WORKERS}_bs-${BATCH_SIZE}_lr-${INIT_LR}-lrscheduler
echo $JOB_NAME

if [ "$OPT" = "MCGD" ]; then
  echo "Using MCGD"
  CUDA_VISIBLE_DEVICES=0 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --mcgd true \
    --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_MCGD_seed-${SEED}.out 2>&1 &
elif [ "$OPT" = "NMCGD" ]; then
  echo "Using NMCGD"
  CUDA_VISIBLE_DEVICES=0 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --nmcgd true \
    --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_NMCGD_seed-${SEED}.out 2>&1 &
elif [ "$OPT" = "AdaFormRW" ]; then
  echo "Using AdaFormRW"
  CUDA_VISIBLE_DEVICES=0 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --adaform_rw true \
    --momentum $MOMENTUM1 --weight_decay $WEIGHT_DECAY \
    --beta $BETA --eps $EPS \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_AdaFormRW_seed-${SEED}.out 2>&1 &
elif [ "$OPT" = "RWGClip" ]; then
  echo "Using RWGClip"
  CUDA_VISIBLE_DEVICES=0 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --rwgclip true \
    --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY \
    --max_grad_norm $MAX_GRAD_NORM --eps $EPS \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_RWGClip_seed-${SEED}.out 2>&1 &
else
  echo "Using VRNRWGD"
  CUDA_VISIBLE_DEVICES=0 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO \
    --momentum $MOMENTUM2 --weight_decay $WEIGHT_DECAY \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_VRNRWGD_seed-${SEED}.out 2>&1 &
fi

##################################################
# GPU 1
##################################################
TOPO='ring'   # all / ring /  meshgrid / exponential 
OPT='MCGD'   # MCGD / NMCGD / VRNRWGD / AdaFormRW / RWGClip

JOB_NAME=${MODEL}_${DATASET}_topo-${TOPO}_worker-${NUM_WORKERS}_bs-${BATCH_SIZE}_lr-${INIT_LR}-lrscheduler
echo $JOB_NAME

if [ "$OPT" = "MCGD" ]; then
  echo "Using MCGD"
  CUDA_VISIBLE_DEVICES=1 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --mcgd true \
    --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_MCGD_seed-${SEED}.out 2>&1 &
elif [ "$OPT" = "NMCGD" ]; then
  echo "Using NMCGD"
  CUDA_VISIBLE_DEVICES=1 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --nmcgd true \
    --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_NMCGD_seed-${SEED}.out 2>&1 &
elif [ "$OPT" = "AdaFormRW" ]; then
  echo "Using AdaFormRW"
  CUDA_VISIBLE_DEVICES=1 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --adaform_rw true \
    --momentum $MOMENTUM1 --weight_decay $WEIGHT_DECAY \
    --beta $BETA --eps $EPS \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_AdaFormRW_seed-${SEED}.out 2>&1 &
elif [ "$OPT" = "RWGClip" ]; then
  echo "Using RWGClip"
  CUDA_VISIBLE_DEVICES=1 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --rwgclip true \
    --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY \
    --max_grad_norm $MAX_GRAD_NORM --eps $EPS \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_RWGClip_seed-${SEED}.out 2>&1 &
else
  echo "Using VRNRWGD"
  CUDA_VISIBLE_DEVICES=1 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO \
    --momentum $MOMENTUM2 --weight_decay $WEIGHT_DECAY \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_VRNRWGD_seed-${SEED}.out 2>&1 &
fi

##################################################
# GPU 2
##################################################
TOPO='ring'   # all / ring /  meshgrid / exponential 
OPT='AdaFormRW'   # MCGD / NMCGD / VRNRWGD / AdaFormRW / RWGClip

JOB_NAME=${MODEL}_${DATASET}_topo-${TOPO}_worker-${NUM_WORKERS}_bs-${BATCH_SIZE}_lr-${INIT_LR}-lrscheduler
echo $JOB_NAME

if [ "$OPT" = "MCGD" ]; then
  echo "Using MCGD"
  CUDA_VISIBLE_DEVICES=2 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --mcgd true \
    --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_MCGD_seed-${SEED}.out 2>&1 &
elif [ "$OPT" = "NMCGD" ]; then
  echo "Using NMCGD"
  CUDA_VISIBLE_DEVICES=2 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --nmcgd true \
    --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_NMCGD_seed-${SEED}.out 2>&1 &
elif [ "$OPT" = "AdaFormRW" ]; then
  echo "Using AdaFormRW"
  CUDA_VISIBLE_DEVICES=2 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --adaform_rw true \
    --momentum $MOMENTUM1 --weight_decay $WEIGHT_DECAY \
    --beta $BETA --eps $EPS \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_AdaFormRW_seed-${SEED}.out 2>&1 &
elif [ "$OPT" = "RWGClip" ]; then
  echo "Using RWGClip"
  CUDA_VISIBLE_DEVICES=2 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --rwgclip true \
    --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY \
    --max_grad_norm $MAX_GRAD_NORM --eps $EPS \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_RWGClip_seed-${SEED}.out 2>&1 &
else
  echo "Using VRNRWGD"
  CUDA_VISIBLE_DEVICES=2 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO \
    --momentum $MOMENTUM2 --weight_decay $WEIGHT_DECAY \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_VRNRWGD_seed-${SEED}.out 2>&1 &
fi

##################################################
# GPU 3
##################################################
TOPO='ring'   # all / ring /  meshgrid / exponential 
OPT='RWGClip'   # MCGD / NMCGD / VRNRWGD / AdaFormRW / RWGClip

JOB_NAME=${MODEL}_${DATASET}_topo-${TOPO}_worker-${NUM_WORKERS}_bs-${BATCH_SIZE}_lr-${INIT_LR}-lrscheduler
echo $JOB_NAME

if [ "$OPT" = "MCGD" ]; then
  echo "Using MCGD"
  CUDA_VISIBLE_DEVICES=3 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --mcgd true \
    --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_MCGD_seed-${SEED}.out 2>&1 &
elif [ "$OPT" = "NMCGD" ]; then
  echo "Using NMCGD"
  CUDA_VISIBLE_DEVICES=3 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --nmcgd true \
    --momentum $MOMENTUM --weight_decay $WEIGHT_DECAY \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_NMCGD_seed-${SEED}.out 2>&1 &
elif [ "$OPT" = "AdaFormRW" ]; then
  echo "Using AdaFormRW"
  CUDA_VISIBLE_DEVICES=3 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --adaform_rw true \
    --momentum $MOMENTUM1 --weight_decay $WEIGHT_DECAY \
    --beta $BETA --eps $EPS \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_AdaFormRW_seed-${SEED}.out 2>&1 &
elif [ "$OPT" = "RWGClip" ]; then
  echo "Using RWGClip"
  CUDA_VISIBLE_DEVICES=3 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO --rwgclip true \
    --momentum $MOMENTUM  --weight_decay $WEIGHT_DECAY \
    --max_grad_norm $MAX_GRAD_NORM --eps $EPS \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_RWGClip_seed-${SEED}.out 2>&1 &
else
  echo "Using VRNRWGD"
  CUDA_VISIBLE_DEVICES=3 python -u gpu_work.py \
    --model_name $MODEL --batch_size $BATCH_SIZE --num_epoch $EPOCH \
    --dataset_name $DATASET --size $NUM_WORKERS \
    --lr $INIT_LR --mode $TOPO \
    --momentum $MOMENTUM2 --weight_decay $WEIGHT_DECAY \
    --seed $SEED \
    > ${LOGDIR}/${JOB_NAME}_VRNRWGD_seed-${SEED}.out 2>&1 &
fi

wait

done

echo "Finish."