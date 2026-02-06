import os 
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import argparse as ap
import torch
from torch.backends import cudnn

parser = ap.ArgumentParser()
parser.add_argument('-m', '--model', type=str, required=True)
args = parser.parse_args()

if torch.cuda.is_available():
    map_location = None
    cudnn.benchmark = True
else:
    map_location = lambda storage, loc: storage

model_info = torch.load(args.model, map_location=map_location)




print(model_info['train_accuracy'], model_info['valid_accuracy'], model_info['test_accuracy'])
