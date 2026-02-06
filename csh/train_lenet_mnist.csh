#!/bin/csh
 
python tools/train_cnn.py  --dataset mnist \
							--model LeNet \
							--checkpoint ./results/lenet_mnist_float \
							--batch-size 128 \
							--epochs 2 \


python tools/inference_cnn.py  --dataset mnist \
								--model LeNet \
								--checkpoint ./results/lenet_mnist_float \
								--batch-size 128 \


#python tools/train_cnn.py  --dataset mnist \
#							--model LeNet \
#							--e2cnn 2 \
#							--checkpoint ./results/lenet_mnist_float_e2cnnA \
#							--batch-size 128 \
#							--epochs 100 \

#python tools/train_cnn.py  --dataset mnist \
#							--model LeNet \
#							--e2cnn 2 \
#							--checkpoint ./results/lenet_mnist_float_e2cnnB \
#							--batch-size 128 \
#							--epochs 100 \
