import os
import ssl

import dgl 

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import networkx as nx
import scipy.sparse as sp
 


def minmax_per_channel(data_all):
 
    data_all = np.array(data_all).astype(np.float32)  
    reshaped = data_all.reshape(-1, data_all.shape[-1])  # shape (B*T*N, D)
    mean_vals = reshaped.mean(axis=0)  # shape (D,)
    std_vals = reshaped.std(axis=0)    # shape (D,)
    return mean_vals, std_vals

def minmax_normalize(data, mean_vals, std_vals):
    data = np.array(data)   
    # data shape: (B, T, N, D)
    std_vals = np.where(std_vals == 0, 1.0, std_vals)  
    return (data - mean_vals) / std_vals


 
def get_precip_mean(x_precipitation,y_precipitation): 
    x_precipitation_mean = x_precipitation.mean(axis=(1,2))  # (B,)
    y_precipitation_mean = y_precipitation.mean(axis=(1,2))  # (B,)
    precipitation_all = np.unique(np.concatenate([x_precipitation_mean,y_precipitation_mean],axis=0)) 
    return x_precipitation_mean,y_precipitation_mean,precipitation_all
def get_precip_max(x_precipitation,y_precipitation): 
    x_precipitation_mean = x_precipitation.max(axis=(1,2))  # (B,)
    y_precipitation_mean = y_precipitation.max(axis=(1,2))  # (B,)
    precipitation_all = np.unique(np.concatenate([x_precipitation_mean,y_precipitation_mean],axis=0)) 
    return x_precipitation_mean,y_precipitation_mean,precipitation_all


def get_neighbors_att_cols(att, trg_node,att_percentile,target_num):
    col = att[:,trg_node]
    mask = np.ones(len(col), dtype=bool)
    mask[trg_node] = False
    thresh = np.percentile(col[mask], att_percentile)
    high_att_indices = np.where((col > thresh) & mask)[0]
    if (target_num is not None) and (len(high_att_indices) > target_num):
        nodes = np.random.choice(high_att_indices, size=target_num, replace=False)
    else:nodes=high_att_indices
    return nodes

def swap_local_subgraph(x1, x2,  times1, times2,nodes=None, verbose=False):
 
    if nodes is None:
        nodes = np.arange(x1.shape[1])
    if verbose:
        print("Before swap:")
        print(f"x1[{times1}, {nodes}] =\n", x1[np.ix_(times1, nodes)])
        print(f"x2[{times2}, {nodes}] =\n", x2[np.ix_(times2, nodes)])
    tmp = x1[np.ix_(times1, nodes)].copy()
    x1[np.ix_(times1, nodes)] = x2[np.ix_(times2, nodes)]
    x2[np.ix_(times2, nodes)] = tmp
    if verbose:
        print("After swap:")
        print(f"x1[{times1}, {nodes}] =\n", x1[np.ix_(times1, nodes)])
        print(f"x2[{times2}, {nodes}] =\n", x2[np.ix_(times2, nodes)])
        print("="*50)
    return x1, x2 
def causal_augment(x_flow,x_weat,x_day_week, 
                   y_flow,y_weat,y_day_week,
                    adj,  adj_percentile, r_B, weat_percentile=90,weat_thre=None, 
                    seed = 42,
                    att_intr_s = None,
                    att_intr_t = None,
                    att_weat_s = None,
                    att_weat_t = None,
                    att_n = 2,
                    att_percentile = 70, 
                    refnode_num = 1,
                    timespan = 2,
                    att_percentile_time = 85, 
                    st_type = 's',#['s','t','st']
                        ):
   

    if seed is not None:
        np.random.seed(seed) 
    
    x_precip = x_weat[:,:,:,0]
    y_precip = y_weat[:,:,:,0]
    B, T, N = x_precip.shape
     
    x_precip_mean,y_precip_mean,precip_all = get_precip_max(x_precip,y_precip)
    
    
    if weat_thre is None:
        weth_thre = np.percentile(precip_all, weat_percentile)
    else:
        weth_thre = weat_thre
  
    
    x_valid_idxs = np.where(x_precip_mean > weth_thre)[0]
    y_valid_idxs = np.where(y_precip_mean > weth_thre)[0]
    valid_idxs  = np.union1d(x_valid_idxs, y_valid_idxs)
    if len(valid_idxs) == 0:
        raise ValueError("no big precip")

 
    x_flow_list = [x_flow]
    y_flow_list = [y_flow]
    x_weat_list = [x_weat]
    y_weat_list = [y_weat]
    x_day_week_list = [x_day_week]
    y_day_week_list = [y_day_week]

    for _ in range(int(r_B*B)):
        idx1 = np.random.choice(valid_idxs)  
         
        time_in_day,day_in_week = x_day_week[idx1,0,:] 
        
 
        if day_in_week <= 4:  #workday
            sametime_idxs = np.where((x_day_week[:, 0,0] == time_in_day) & (x_day_week[:, 0,1] <= 4))[0]
        else:  # weekend
            sametime_idxs = np.where((x_day_week[:, 0,0] == time_in_day) & (x_day_week[:, 0,1] > 4))[0]

         
            
        
        idx2 = np.random.choice(sametime_idxs)
        while idx2 == idx1:
            idx2 = np.random.choice(sametime_idxs) 

        if 's' in st_type:
             
            ref_nodes =  np.random.choice(range(N),refnode_num)  
            nodes = ref_nodes
            for ref_node in ref_nodes: 
                 
                neighbor_nodes,intr_att_nodes,weat_att_nodes =  np.array([]).astype(int),np.array([]).astype(int),np.array([]).astype(int), 
                # neighbor_nodes = get_neighbors_att_cols(adj, ref_node,att_percentile=adj_percentile,target_num=n) 
                 
                intr_att_nodes = get_neighbors_att_cols(att_intr_s[idx1], ref_node,att_percentile=att_percentile,target_num=att_n)
                weat_att_nodes = get_neighbors_att_cols(att_weat_s[idx1], ref_node,att_percentile=att_percentile,target_num=att_n)
                
                att_nodes = np.union1d(intr_att_nodes,weat_att_nodes)
                nodes_ofanode = np.union1d(att_nodes,neighbor_nodes)

                nodes = np.union1d(nodes,nodes_ofanode)
            
            nodes = np.sort(nodes) 

        else:
            nodes = np.arange(adj.shape[0])



        if 't' in st_type:
          
            ref_time= np.random.randint(0,T)
            neighbor_times = np.arange(ref_time-timespan, ref_time+timespan+1)

            intr_att_times = get_neighbors_att_cols(att_intr_t[idx1], ref_time,att_percentile=att_percentile_time,target_num=None)
            weat_att_times = get_neighbors_att_cols(att_weat_t[idx1], ref_time,att_percentile=att_percentile_time,target_num=None)
            att_times = np.union1d(intr_att_times,weat_att_times)
            times1 = np.union1d(att_times,neighbor_times)
            times1 = times1[(0 <= times1) & (times1 < T)]
            times1 = np.sort(times1)
            times2 = times1 
        else:
            times1 =times2=np.arange(T)


      
        x_flow1, x_flow2 = x_flow[idx1].copy(), x_flow[idx2].copy()
        y_flow1, y_flow2 = y_flow[idx1].copy(), y_flow[idx2].copy()
        x_weat1, x_weat2 = x_weat[idx1].copy(), x_weat[idx2].copy()
        y_weat1, y_weat2 = y_weat[idx1].copy(), y_weat[idx2].copy()
        x_day_week1,x_day_week2 = x_day_week[idx1].copy(), x_day_week[idx2].copy()
        y_day_week1,y_day_week2 = y_day_week[idx1].copy(), y_day_week[idx2].copy()

         
        verbose_detial = False
        x_flow1, x_flow2 = swap_local_subgraph(x_flow1, x_flow2,  times1, times2,nodes, verbose=verbose_detial)
        y_flow1, y_flow2 = swap_local_subgraph(y_flow1, y_flow2,  times1, times2,nodes, verbose=verbose_detial)
        x_weat1, x_weat2 = swap_local_subgraph(x_weat1, x_weat2,  times1, times2,nodes, verbose=verbose_detial)
        y_weat1, y_weat2 = swap_local_subgraph(y_weat1, y_weat2,  times1, times2,nodes, verbose=verbose_detial)
        x_day_week1,x_day_week2 = swap_local_subgraph(x_day_week1, x_day_week2, times1, times2,None, verbose=verbose_detial)
        y_day_week1,y_day_week2 = swap_local_subgraph(y_day_week1, y_day_week2, times1, times2,None, verbose=verbose_detial)
       
         
        x_flow_list.extend([x_flow1[None], x_flow2[None]])
        y_flow_list.extend([y_flow1[None], y_flow2[None]])
        x_weat_list.extend([x_weat1[None], x_weat2[None]])
        y_weat_list.extend([y_weat1[None], y_weat2[None]])
        x_day_week_list.extend([x_day_week1[None], x_day_week2[None]])
        y_day_week_list.extend([y_day_week1[None], y_day_week2[None]])

     
    x_flow_aug = np.concatenate(x_flow_list, axis=0)
    y_flow_aug = np.concatenate(y_flow_list, axis=0)
    x_weat_aug = np.concatenate(x_weat_list, axis=0)
    y_weat_aug = np.concatenate(y_weat_list, axis=0)
    x_day_week_aug = np.concatenate(x_day_week_list, axis=0)
    y_day_week_aug = np.concatenate(y_day_week_list, axis=0)


 
    x_precip_aug = x_weat_aug[:,:,:,0]
    y_precip_aug = y_weat_aug[:,:,:,0]   
    x_precip_mean_aug,y_precip_mean_aug,precip_all_aug = get_precip_mean(x_precip_aug,y_precip_aug)
    x_valid_idxs_aug = np.where(x_precip_mean_aug > weth_thre)[0]
    y_valid_idxs_aug = np.where(y_precip_mean_aug > weth_thre)[0]
    valid_idxs_aug  = np.union1d(x_valid_idxs_aug, y_valid_idxs_aug)


    return x_flow_aug,x_weat_aug,x_day_week_aug,y_flow_aug,y_weat_aug,y_day_week_aug,valid_idxs_aug

class FlowWeatDataset(Dataset):
    def __init__(self, path, npz_file, augment=None,norm=True, adj_percentile=60,r_B=1.5,weat_percentile=80,weat_thre=None,
                    seed=0, aug_att_pth = '', att_percentile=70, att_n=5, timespan = 3, att_percentile_time = 85,  refnode_num = 1,fewTimes=None
                 ): 

        self.augment = augment 
        zipfile = np.load(f'{path}/{npz_file}.npz',allow_pickle=True)
        x_flow = zipfile["x_flow"]
        y_flow = zipfile["y_flow"]
        x_weat = zipfile['x_weat']
        y_weat = zipfile["y_weat"]
        x_day_week = zipfile["x_day_week"]
        y_day_week = zipfile["y_day_week"]
         
  
        if norm:
            flow_all = np.concatenate([x_flow,  y_flow], axis=0)
            weat_all = np.concatenate([x_weat,  y_weat], axis=0)
            self.flow_min,self.flow_max = minmax_per_channel(flow_all)
            self.weat_min, self.weat_max = minmax_per_channel(weat_all)
      
            x_flow = minmax_normalize(x_flow, self.flow_min, self.flow_max)
            y_flow = minmax_normalize(y_flow, self.flow_min, self.flow_max)
            x_weat = minmax_normalize(x_weat, self.weat_min, self.weat_max)
            y_weat = minmax_normalize(y_weat, self.weat_min, self.weat_max)
        
        if fewTimes is None:
            fewTimes = x_flow.shape[0] 
        x_flow=x_flow[-fewTimes:,...]
        y_flow=y_flow[-fewTimes:,...]
        x_weat=x_weat[-fewTimes:,...]
        y_weat=y_weat[-fewTimes:,...]
        x_day_week=x_day_week[-fewTimes:,...]
        y_day_week=y_day_week[-fewTimes:,...]

        
        if augment:
            adj = NYK_GraphDataset_adj_csr(f'{path}/adj.npz')
            if augment =='caau':

                aug_att = np.load(aug_att_pth)
                att_intr_s,att_intr_t,att_weat_s,att_weat_t  = aug_att['att_intr_s'],aug_att['att_intr_t'],aug_att['att_weat_s'],aug_att['att_weat_t']
                att_intr_s = att_intr_s[-fewTimes:,...]
                att_intr_t = att_intr_t[-fewTimes:,...]
                att_weat_s = att_weat_s[-fewTimes:,...]
                att_weat_t = att_weat_t[-fewTimes:,...]

 
               
                x_flow, x_weat, x_day_week,y_flow,y_weat,y_day_week,heavy_weat_idxs = causal_augment(x_flow, x_weat, x_day_week, y_flow,y_weat,y_day_week,
                                                                                       adj, adj_percentile, r_B, weat_percentile, weat_thre=weat_thre, 
                                                                                       seed = seed,
                                                                                       att_intr_s = att_intr_s,
                                                                                        att_intr_t = att_intr_t,
                                                                                        att_weat_s = att_weat_s,
                                                                                        att_weat_t = att_weat_t,
                                                                                        att_n = att_n,
                                                                                        att_percentile=att_percentile,
                                                                                        att_percentile_time = att_percentile_time, 
                                                                                        refnode_num=refnode_num, 
                                                                                        timespan = timespan, 
                                                                                        st_type = 'st',
                                                                                     
                                                                                       )
            
        
        else:
            
            x_precip = x_weat[:,:,:,0]
            y_precip = y_weat[:,:,:,0]   
            x_precip_mean,y_precip_mean,precip_all = get_precip_max(x_precip,y_precip)
            if weat_thre is None:
                weth_thre = np.percentile(precip_all, weat_percentile)
            else:
                weth_thre = weat_thre
            x_valid_idxs = np.where(x_precip_mean > weth_thre)[0]
            y_valid_idxs = np.where(y_precip_mean > weth_thre)[0]
            heavy_weat_idxs  = np.union1d(x_valid_idxs, y_valid_idxs)
        


        x_day_week = np.repeat(x_day_week[:, :, np.newaxis, :]  , x_flow.shape[2], axis=2)
        y_day_week = np.repeat(y_day_week[:, :, np.newaxis, :]  , x_flow.shape[2], axis=2)
 
        
    
        self.big_mask = heavy_weat_idxs 

        self.x_flow=x_flow
        self.y_flow=y_flow
        self.x_weat=x_weat
        self.y_weat=y_weat
        self.x_day_week=x_day_week
        self.y_day_week=y_day_week
    def __len__(self):
        return len(self.x_flow)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist() 

        x_flow_i = torch.from_numpy(self.x_flow[idx].astype(np.float32))
        y_flow_i = torch.from_numpy(self.y_flow[idx].astype(np.float32))
        x_weat_i = torch.from_numpy(self.x_weat[idx].astype(np.float32))
        y_weat_i = torch.from_numpy(self.y_weat[idx].astype(np.float32))
        x_day_week_i = torch.from_numpy(self.x_day_week[idx].astype(np.float32))
        y_day_week_i = torch.from_numpy(self.y_day_week[idx].astype(np.float32))
        
        big_mask_i = idx in self.big_mask
        return (
                x_flow_i,
                y_flow_i,
                x_weat_i,
                y_weat_i,
                x_day_week_i,
                y_day_week_i,
                big_mask_i,
                )

        

def NYK_GraphDataset(pth):
    adj = sp.load_npz(pth)
    adj_csr = adj.tocsr()
    weights = torch.tensor(adj_csr.data, dtype=torch.float32)
    # G_nx = nx.from_scipy_sparse_matrix(adj_csr) 
    G_nx = nx.from_scipy_sparse_array(adj_csr) 
    g = dgl.from_networkx(G_nx)
    g.edata['weight'] = weights
    return g,adj_csr.toarray(),adj



def NYK_GraphDataset_adj_csr(pth):
    adj = sp.load_npz(pth)
    adj_csr = adj.tocsr() 
    return adj_csr.toarray()

def load_flow_weat_data(path,batch_size=128,num_workers=8,augment=False,seed=42,shuffle_train=True,**kwargs):
    g,_,adj = NYK_GraphDataset(f'{path}/adj.npz')
    adj_csr = NYK_GraphDataset_adj_csr(f'{path}/adj.npz')
    adj_csr = (adj_csr - adj_csr.min()) / (adj_csr.max() - adj_csr.min() + 1e-10)
    adj_csr = adj_mask_eye(adj_csr)
    train_data = FlowWeatDataset(path,'train',augment=augment,seed=seed,**kwargs)
    val_big_data = FlowWeatDataset(path,'val_big',seed=seed)
    val_sml_data = FlowWeatDataset(path,'val_sml')
    test_big_data = FlowWeatDataset(path,'test_big')
    test_sml_data = FlowWeatDataset(path,'test_sml')

    train_loader = DataLoader(train_data, batch_size= batch_size, num_workers= num_workers, shuffle=shuffle_train, )
    val_big_loader = DataLoader(val_big_data, batch_size= batch_size, num_workers= num_workers, shuffle=False, )
    val_sml_loader = DataLoader(val_sml_data, batch_size= batch_size, num_workers= num_workers, shuffle=False, )
    test_big_loader = DataLoader(test_big_data, batch_size= batch_size, num_workers= num_workers, shuffle=False, )
    test_sml_loader = DataLoader(test_sml_data, batch_size= batch_size, num_workers= num_workers, shuffle=False, )

    return (g,adj_csr,adj,train_loader,
            val_big_loader,val_sml_loader,
            test_big_loader,test_sml_loader,)

def adj_mask_eye(adj_norm):
    N = adj_norm.shape[0]

    off_diag_mask = ~np.eye(N, dtype=bool)
    off_diag_elements = adj_norm[off_diag_mask]

    max_off_diag = np.max(off_diag_elements)

    adj_modified = adj_norm.copy()
    np.fill_diagonal(adj_modified, max_off_diag*1.0001)
    return adj_modified



