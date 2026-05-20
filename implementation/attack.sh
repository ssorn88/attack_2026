#!/bin/bash

echo "Started at $(date)";
echo "Running job $SLURM_JOB_NAME using $SLURM_JOB_CPUS_PER_NODE cpus per node with given JID $SLURM_JOB_ID on queue $SLURM_JOB_PARTITION";

start=`date +%s`

python attack.py --mode adv_attack --attack fspgd  --source_model deeplabv3_resnet50_pascal_aug\
 --pretrained_data pascal_aug --dataset pascal_voc\
  --crop_size 513 --source_layer layer3_2 --lamda t_1_t --iterations 20 --feature_vis False

#python attack.py --mode adv_attack --attack pgd  --source_model deeplabv3_resnet101_voc\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer3_10 --lamda t_1_t --iterations 20 --feature_vis False
#
#python attack.py --mode adv_attack --attack segpgd  --source_model deeplabv3_resnet101_voc\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer3_10 --lamda t_1_t --iterations 20 --feature_vis False
#
#python attack.py --mode adv_attack --attack cospgd  --source_model deeplabv3_resnet101_voc\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer3_10 --lamda t_1_t --iterations 20 --feature_vis False
#
#python attack.py --mode adv_attack --attack rppgd  --source_model deeplabv3_resnet101_voc\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer4 --lamda t_1_t --iterations 20 --feature_vis False
#
##--------------------------------------------------------------------------------
#python attack.py --mode adv_attack --attack fspgd  --source_model psp_resnet101_voc\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer3_10 --lamda t_1_t --iterations 20 --feature_vis False
#
#python attack.py --mode adv_attack --attack pgd  --source_model psp_resnet101_voc\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer3_10 --lamda t_1_t --iterations 20 --feature_vis False
#
#python attack.py --mode adv_attack --attack segpgd  --source_model psp_resnet101_voc\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer3_10 --lamda t_1_t --iterations 20 --feature_vis False
#
#python attack.py --mode adv_attack --attack cospgd  --source_model psp_resnet101_voc\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer3_10 --lamda t_1_t --iterations 20 --feature_vis False
#
#python attack.py --mode adv_attack --attack rppgd  --source_model psp_resnet101_voc\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer4 --lamda t_1_t --iterations 20 --feature_vis False


#python attack.py --mode adv_attack --attack rppgd  --source_model pspnet_resnet101_voc_sat --defense_model sat\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer3_2 --lamda t_1_t --iterations 100 --feature_vis False




#python attack.py --mode adv_attack --attack rppgd  --source_model psp_resnet50_voc\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer4 --lamda t_1_t --iterations 20 --feature_vis False
#python attack.py --mode adv_attack --attack rppgd  --source_model psp_resnet101_voc\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer4 --lamda t_1_t --iterations 20 --feature_vis False
#python attack.py --mode adv_attack --attack rppgd  --source_model deeplabv3_resnet101_voc\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer4 --lamda t_1_t --iterations 20 --feature_vis False
#
#python attack.py --mode adv_attack --attack rppgd  --source_model deeplabv3_resnet101_voc_sat --defense_model sat\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer3_2 --lamda t_1_t --iterations 100 --feature_vis False
#python attack.py --mode adv_attack --attack rppgd  --source_model pspnet_resnet50_voc_ddcat --defense_model ddcat\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer3_2 --lamda t_1_t --iterations 100 --feature_vis False
#python attack.py --mode adv_attack --attack rppgd  --source_model pspnet_resnet101_voc_sat --defense_model sat\
# --pretrained_data pascal_aug --dataset pascal_voc\
#  --crop_size 513 --source_layer layer3_2 --lamda t_1_t --iterations 100 --feature_vis False
end=`date +%s`
runtime=$((end-start))

echo Runtime: $runtime