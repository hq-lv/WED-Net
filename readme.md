# WAST-Net

This repo contains open-source code of WAST-Net.

## Dependencies

* python=3.9.12
* pytorch=1.13.0 
* dgl=1.1.3 
* numpy=1.26.4
* pandas=1.4.2
* scipy=1.13.1

## Usage 

We have uploaded some demo of the NYC dataset in `data/NYC`.  

### Example runs
Here are some example runs for WAST-Net:

#### Train WAST-Net 
```shell
cd WAST-Net
python main.py # medel will save at models/wednet/model.pth
``` 
#### Train WAST-Net with causal augmentation

```shell 
# get attention maps
python process_att.py --model_pth models/wednet/model.pth # attention maps will save at models/wednet/att/att.npy

# train with causal augmentation
python main.py --augment caau --aug_att_pth models/wednet/att/att.npz
``` 
