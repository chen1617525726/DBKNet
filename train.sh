CUDA_VISIBLE_DEVICES=0 nohup ./tools/dist_train.sh ./my_config/deeplabv3plus.py 1 >> exp1.log &
CUDA_VISIBLE_DEVICES=1 nohup ./tools/dist_train.sh ./my_config/pidnet.py 1 >> exp2.log &
CUDA_VISIBLE_DEVICES=2 nohup ./tools/dist_train.sh ./my_config/pspnet.py 1 >> exp3.log &
CUDA_VISIBLE_DEVICES=3 nohup ./tools/dist_train.sh ./my_config/segformer.py 1 >> exp4.log &
CUDA_VISIBLE_DEVICES=1 nohup ./tools/dist_train.sh ./my_config/unet.py 1 >> exp5.log &
CUDA_VISIBLE_DEVICES=0 nohup ./tools/dist_train.sh ./my_config/base_da.py 1 >> exp6.log &
CUDA_VISIBLE_DEVICES=1 nohup ./tools/dist_train.sh ./my_config/base_merge.py 1 >> exp7.log &
CUDA_VISIBLE_DEVICES=2 nohup ./tools/dist_train.sh ./my_config/base_tr.py 1 >> exp8.log &
CUDA_VISIBLE_DEVICES=2 nohup ./tools/dist_train.sh ./my_config/base_all.py 1 >> exp9.log &
CUDA_VISIBLE_DEVICES=3 nohup ./tools/dist_train.sh ./my_config/base.py 1 >> exp10.log &


CUDA_VISIBLE_DEVICES=2 ./tools/dist_train.sh ./my_config/r3smamba.py 1


CUDA_VISIBLE_DEVICES=0 ./tools/dist_train.sh ./my_config/base.py 1
CUDA_VISIBLE_DEVICES=0 ./tools/dist_train.sh ./my_config/base.py 1
CUDA_VISIBLE_DEVICES=0 ./tools/dist_train.sh ./my_config/base.py 1
CUDA_VISIBLE_DEVICES=0 ./tools/dist_train.sh ./my_config/base.py 1