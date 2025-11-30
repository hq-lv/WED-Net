 
import os
import argparse
import math
import random 
import numpy as np  
import torch
import torch.nn as nn
import torch.nn.functional as F  
import dgl
import time 
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
import yaml
import copy
from functools import partial 


from wastnet import WASTNet 
from dataload import *
import util

def todevice(datas, device):
    return [data.to(device) for data in datas]
def get_att(model, test_loader, device,):
    model.eval()
    with torch.no_grad():
        x_flow_list=[]
        y_flow_list=[]
        x_weat_list=[]
        y_weat_list=[]
        x_day_week_list=[]
        y_day_week_list=[]
        y_pred_list=[] 
        attn_intrinsic_s_list,attn_intrinsic_t_list,attn_withweat_s_list,attn_withweat_t_list = [],[],[],[]
        for i, ((x_flow, y_flow,x_weat,y_weat,x_day_week,y_day_week,_)) in enumerate( test_loader  ):

            x_flow, y_flow,x_weat,y_weat,x_day_week,y_day_week= todevice((x_flow, y_flow,x_weat,y_weat,x_day_week,y_day_week),device)

            adj_batch = adj_csr.unsqueeze(0).expand(x_flow.shape[0], adj_csr.shape[0],adj_csr.shape[1]).float().to(device)

            y_pred,_,attn_intrinsic_s,attn_intrinsic_t,attn_withweat_s,attn_withweat_t= model(x_flow,x_weat,x_day_week, reverse_alpha=None,adj = adj_batch,rtnatt=True)

            trg_l = [-1]
            attn_intrinsic_t = torch.stack([attn_intrinsic_t[l] for l in trg_l], dim=1).detach().cpu() 
            attn_withweat_t = torch.stack([attn_withweat_t[l] for l in trg_l], dim=1).detach().cpu()
            attn_intrinsic_s = torch.stack([attn_intrinsic_s[l] for l in trg_l], dim=1).detach().cpu()
            attn_withweat_s = torch.stack([attn_withweat_s[l] for l in trg_l], dim=1).detach().cpu()
            
            num_head = attn_intrinsic_t.shape[0]//x_flow.shape[0]
            attn_intrinsic_t = attn_intrinsic_t.view(x_flow.shape[0], num_head, *attn_intrinsic_t.shape[1:]) 
            attn_intrinsic_s = attn_intrinsic_s.view(x_flow.shape[0], num_head, *attn_intrinsic_s.shape[1:]) 
            attn_withweat_t = attn_withweat_t.view(x_flow.shape[0], num_head, *attn_withweat_t.shape[1:])
            attn_withweat_s = attn_withweat_s.view(x_flow.shape[0], num_head, *attn_withweat_s.shape[1:])

            attn_intrinsic_t = attn_intrinsic_t.mean(dim=(1,2,3))
            attn_intrinsic_s = attn_intrinsic_s.mean(dim=(1,2,3))
            attn_withweat_s = attn_withweat_s.mean(dim=(1,2,3))
            attn_withweat_t = attn_withweat_t.mean(dim=(1,2,3))

            y_pred_list.append(y_pred.detach().cpu())
            attn_intrinsic_s_list.append(attn_intrinsic_s)
            attn_intrinsic_t_list.append(attn_intrinsic_t)
            attn_withweat_s_list.append(attn_withweat_s)
            attn_withweat_t_list.append(attn_withweat_t)


        y_pred_list = torch.cat(y_pred_list, dim=0) 
        attn_intrinsic_s_list = torch.cat(attn_intrinsic_s_list, dim=0)
        attn_intrinsic_t_list = torch.cat(attn_intrinsic_t_list, dim=0)
        attn_withweat_s_list = torch.cat(attn_withweat_s_list, dim=0)
        attn_withweat_t_list = torch.cat(attn_withweat_t_list, dim=0)


        return (x_flow_list, y_flow_list, x_weat_list, y_weat_list, x_day_week_list, y_day_week_list,y_pred_list, 
                attn_intrinsic_s_list,attn_intrinsic_t_list,attn_withweat_s_list,attn_withweat_t_list
                )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='wastnet')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--model_pth', type=str, default='',  )
    parser.add_argument("--data_path", type=str, default=f'data/NYC/')
    args = parser.parse_args()
    
    device = torch.device(args.device)
   
    batch_size = 128
    num_workers=8
    augment=''
    augment_args = {}
    shuffle_train = False
    (g,adj_csr,adj,train_loader,
        val_big_loader,val_sml_loader,
        test_big_loader,test_sml_loader,) = load_flow_weat_data(
                                            args.data_path,
                                            batch_size, num_workers,
                                            augment,
                                            0,
                                            shuffle_train,
                                            **augment_args,
                                            )
    adj_csr = torch.from_numpy(adj_csr).to(device)


    n_vertex=train_loader.dataset.x_flow.shape[-2] 
    model = WASTNet( 
                in_steps=12,
                out_steps=12,
                steps_per_day=24,
                days_per_week=7,
                input_dim=2,
                output_dim=2,
                input_embedding_dim=12,
                tod_embedding_dim=12,
                dow_embedding_dim=12,
                spatial_embedding_dim=18,
                adaptive_embedding_dim=18,
                feed_forward_dim=128,
                num_heads=4,
                num_layers=4,
                dropout=0.1, 
                input_dim_weat=2,  
                domain_numnodes = [n_vertex], 
                banknodes = n_vertex, 
                memsize_intrinsic=30,
                memsize_withweat=30, 
            ).to(device)
    model.load_state_dict(torch.load(args.model_pth, map_location=device))

    

    x_flow, y_flow, x_weat, y_weat, x_day_week, y_day_week,y_pred,att_intr_s,att_intr_t,att_weat_s,att_weat_t = get_att(model, train_loader, device) 

    att_pth =  f'{os.path.dirname(args.model_pth)}/att/'
    if not os.path.exists(att_pth):
        os.makedirs(att_pth)

 
    np.savez( f'{att_pth}/att.npz', 
            att_intr_s=att_intr_s.numpy(), 
            att_intr_t =att_intr_t.numpy(),
            att_weat_s = att_weat_s.numpy(),
            att_weat_t = att_weat_t.numpy(),
            )
    print(f'saving attention map to {att_pth}/att.npz')