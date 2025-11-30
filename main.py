 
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


from wednet import WEDNet 
from dataload import *
import util



os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

def set_env(seed):
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
 

def todevice(datas, device):
    return [data.to(device) for data in datas]


def train(
    model,
    graph,
    dataloaderr,
    optimizer,
    scheduler,
    loss_fn,
    device,
    args, 
    ep,
    adj, 

):
    total_loss,total_mape,total_rmse = [],[],[]
    total_domain_loss = []
    # graph = graph.to(device)
    model.train()
    len_dataloader = len(dataloaderr)
    batch_size = args.batch_size 


    for i, datai in enumerate( dataloaderr):
        
         
        (x_flow, y_flow,x_weat,y_weat,x_day_week,y_day_week,big_mask)=datai
        x_flow, y_flow,x_weat,y_weat,x_day_week,y_day_week,big_mask = todevice((x_flow, y_flow,x_weat,y_weat,x_day_week,y_day_week,big_mask),device)
        adj_batch = adj.unsqueeze(0).expand(x_flow.shape[0], adj.shape[0],adj.shape[1]).float().to(device)
        
        optimizer.zero_grad()

        reverse_p = float(i +   ep * len_dataloader) /  args.epochs / len_dataloader
        reverse_alpha = 2. / (1. + np.exp(-10 * reverse_p)) - 1
        y_pred,caus_env_pred = model(x_flow,x_weat,x_day_week,reverse_alpha,adj_batch)
         
        task_loss = loss_fn(y_pred, y_flow)
        
        mae, mape, rmse = util.metric(y_pred, y_flow)
        domain_loss = domain_loss_fn(caus_env_pred, big_mask.float())
        loss = task_loss+domain_loss*args.domain_loss_w


        loss.backward()
        # nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        total_loss.append(mae)
        total_mape.append(mape)
        total_rmse.append(rmse)
        

    return np.mean(total_loss),np.mean(total_mape),np.mean(total_rmse),np.mean(total_domain_loss)

def eval(model, graph, dataloaderr, device, args,adj ):
    total_loss,total_mape,total_rmse = [],[],[]
    valid_loss_ts = [[], [], [], []] 
    valid_mape_ts = [[], [], [], []]
    valid_rmse_ts = [[], [], [], []]
    # graph = graph.to(device)
    model.eval()
    batch_size = args.batch_size
    for i, ((x_flow, y_flow,x_weat,y_weat,x_day_week,y_day_week,_)) in enumerate( dataloaderr  ):

        x_flow, y_flow,x_weat,y_weat,x_day_week,y_day_week= todevice((x_flow, y_flow,x_weat,y_weat,x_day_week,y_day_week),device)
        adj_batch = adj.unsqueeze(0).expand(x_flow.shape[0], adj.shape[0],adj.shape[1]).float().to(device)
         

         
        y_pred,caus_env_pred = model(x_flow,x_weat,x_day_week,adj_batch)
        
        mae, mape, rmse, mae_ts, mape_ts, rmse_ts= util.metric_test_step(y_pred, y_flow)
        total_loss.append(mae)
        total_mape.append(mape)
        total_rmse.append(rmse)

        for tt in range(len(valid_loss_ts)):
            valid_loss_ts[tt] += [mae_ts[tt]]
            valid_mape_ts[tt] += [mape_ts[tt]]
            valid_rmse_ts[tt] += [rmse_ts[tt]]
            
    mvalid_loss_ts, mvalid_mape_ts, mvalid_rmse_ts = [], [], []
    for tt in range(len(valid_loss_ts)):
        mvalid_loss_ts += [np.mean(valid_loss_ts[tt])]
        mvalid_mape_ts += [np.mean(valid_mape_ts[tt])]
        mvalid_rmse_ts += [np.mean(valid_rmse_ts[tt])]

    return np.mean(total_loss),np.mean(total_mape),np.mean(total_rmse),mvalid_loss_ts, mvalid_mape_ts, mvalid_rmse_ts


def choose_opt_sched(model,args,btchNum):
     
    if args.opt == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, amsgrad=False)
    elif args.opt == "AdamW":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, amsgrad=False)
    else:
        raise NotImplementedError(f'ERROR: The optimizer {args.opt} is not implemented.')

    if args.sched == "StepLR":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    if args.sched == "OneCycleLR":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, total_steps=args.epochs*btchNum, max_lr=args.lr)

    return optimizer,scheduler

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='wednet')
    parser.add_argument("--num_layers", type=int, default=4, help="number of attention layers") 
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=0,  )
    parser.add_argument('--n_his', type=int, default=12)
    parser.add_argument('--n_pred', type=int, default=12,  )
    parser.add_argument('--droprate', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=0.001 )
    parser.add_argument('--weight_decay', type=float, default=0.0005 )
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=150 )

    parser.add_argument("--opt", type=str, default='AdamW', choices=['RMSprop', 'Adam', 'AdamW'])
    parser.add_argument("--sched", type=str, default='OneCycleLR', choices=['StepLR', 'OneCycleLR'])
    parser.add_argument('--step_size', type=int, default=20)
    parser.add_argument('--gamma', type=float, default=0.99) 
    
    parser.add_argument("--in_feats", type=int, default=2)
    parser.add_argument("--data_path", type=str, default=f'data/NYC/')
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--in_feats_weather", type=int, default=2)
    parser.add_argument('--add_time_day', default=True)  
 
    parser.add_argument("--model_name", type=str, default='wednet' )
    parser.add_argument("--input_embedding_dim", type=int, default=12)
    parser.add_argument("--tod_embedding_dim", type=int, default=12)
    parser.add_argument("--dow_embedding_dim", type=int, default=12)
    parser.add_argument("--spatial_embedding_dim", type=int, default=18)
    parser.add_argument("--adaptive_embedding_dim", type=int, default=18)
    parser.add_argument("--feed_forward_dim", type=int, default=128)
    parser.add_argument("--steps_per_day", type=int, default=24)
    parser.add_argument("--memsize_intrinsic",type=int,default=30)
    parser.add_argument("--memsize_withweat",type=int,default=30) 
    parser.add_argument("--pretrained_pth", type=str )

    # for  augmentation
    parser.add_argument("--augment",type=str,default='',choices = ['caau',''])
    parser.add_argument("--weat_percentile",type=int,default=80)
    parser.add_argument("--weat_thre",type=float,default=0.01) 
    parser.add_argument("--aug_att_pth",type = str,default='data/NYC/att.npz')
    parser.add_argument("--att_percentile",type = int,default=90)
    parser.add_argument("--att_n",type = int,default=5)
    parser.add_argument("--att_percentile_time",type = int,default=90)
    parser.add_argument("--loss_fn", type=str, default='masked_mae' ) 
    parser.add_argument('--domain_loss_w',type=float,default=0.1)
    

    args = parser.parse_args()

    set_env(args.seed)

    ckpt_path = f'models/{args.model_name}'
    if not os.path.exists(ckpt_path):
        os.makedirs(ckpt_path)
    device = torch.device(args.device)

    print('Training configs: {}'.format(args))
    train_tag = time.strftime("%m-%d-%H:%M:%S", time.localtime())
    if 'nyc' in args.data_path.lower(): boardname=f'log/NYC'
    if 'chi' in args.data_path.lower(): boardname = f'log/CHI'
    if 'dc' in args.data_path.lower(): boardname = f'log/DC'
    if not os.path.exists(boardname):
        os.makedirs(boardname)
  
    runid = datetime.now().strftime("%m-%d_%H-%M") 
    log_dir =  f"{args.model_name}-{runid}" 


    log_dir = os.path.join(boardname,log_dir) 
    writer = SummaryWriter(log_dir=log_dir)

    args_dict = vars(args)  
    args_text = yaml.dump(args_dict, default_flow_style=False)
    writer.add_text("config/args", f"```\n{args_text}\n```", global_step=0)


    if args.augment:
        augment_args = { 
            'weat_percentile': args.weat_percentile,
            'weat_thre': args.weat_thre,
            'aug_att_pth': args.aug_att_pth,
            'att_percentile': args.att_percentile,
            'att_n': args.att_n,
            'att_percentile_time':args.att_percentile_time,
        }
    else:
        augment_args = {}
 
    (g,adj_csr,adj,train_loader, 
    val_big_loader,val_sml_loader,
    test_big_loader,test_sml_loader,) = load_flow_weat_data(
                                        args.data_path,  
                                        args.batch_size, args.num_workers,
                                        args.augment,
                                        seed = args.seed,
                                        **augment_args,
                                        )
    adj_csr = torch.from_numpy(adj_csr).to(device)
    
         
     
    test_big_num = test_big_loader.dataset.x_flow.shape[0]
    test_sml_num = test_sml_loader.dataset.x_flow.shape[0]
    n_vertex=train_loader.dataset.x_flow.shape[-2] 
 
    
 
        
    model = WEDNet( 
        in_steps=args.n_his,
        out_steps=args.n_pred,
        steps_per_day=24,
        days_per_week=7,
        input_dim=args.in_feats,
        output_dim=args.in_feats,
        input_embedding_dim=args.input_embedding_dim,
        tod_embedding_dim=args.tod_embedding_dim if args.add_time_day else 0,
        dow_embedding_dim=args.dow_embedding_dim if args.add_time_day else 0,
        spatial_embedding_dim=args.spatial_embedding_dim,
        adaptive_embedding_dim=args.adaptive_embedding_dim,
        feed_forward_dim=args.feed_forward_dim,
        num_heads=4,
        num_layers= args.num_layers ,
        dropout=args.droprate, 
        input_dim_weat=args.in_feats_weather,  
        domain_numnodes = [n_vertex], 
        banknodes = n_vertex, 
        memsize_intrinsic=args.memsize_intrinsic,
        memsize_withweat=args.memsize_withweat,
        ).to(device)
    
    


    if args.pretrained_pth is not None:
        model.load_state_dict(torch.load(args.pretrained_pth, map_location=args.device))

    optimizer, scheduler = choose_opt_sched(model, args, len(train_loader))

    if args.loss_fn == 'masked_mae':
        loss_fn = util.masked_mae
    elif args.loss_fn == 'masked_mse':
        loss_fn = util.masked_mse
    domain_loss_fn = nn.BCEWithLogitsLoss()

    train_losses, train_mapes, train_rmses = [], [], [] 
    best_valid_loss = float('inf')
     
    # print(train_tag)
    print('log_dir',log_dir)

    for e in range(args.epochs):
        # print('epoch',e)
        # print('train')
        train_loss, train_mape, train_rmse, train_domain_loss = train(model, g, train_loader, optimizer, scheduler,
                                                   loss_fn, device, args,e  ,adj_csr
                                                   )

        if e % 5 == 0 or e ==args.epochs-1:
            val_loss_big, val_mape_big, val_rmse_big, mvalid_loss_ts_big, mvalid_mape_ts_big, mvalid_rmse_ts_big = eval(
                model, g, val_big_loader, device, args, adj_csr)
            val_loss_sml, val_mape_sml, val_rmse_sml, mvalid_loss_ts_sml, mvalid_mape_ts_sml, mvalid_rmse_ts_sml = eval(
                model, g, val_sml_loader,device, args, adj_csr)
 
            log = ('Epoch: {:03d}, {}, Train MAE:{:.6f}, MAPE:{:.6f}, RMSE:{:.6f} || '
                   'bigVal MAE:{:.6f}, MAPE:{:.6f}, RMSE:{:.6f} || '
                   'smlVal MAE:{:.6f}, MAPE:{:.6f}, RMSE:{:.6f} || ')

            print(log.format(e, time.strftime("%Y%m%d %H:%M:%S", time.localtime()),
                             train_loss, train_mape, train_rmse,
                             val_loss_big, val_mape_big, val_rmse_big, val_loss_sml, val_mape_sml, val_rmse_sml,
                             ), flush=True)

            
            weight_val_loss = (val_loss_big*test_big_num+val_loss_sml*test_sml_num)/(test_big_num+test_sml_num)
            if best_valid_loss > weight_val_loss:
                best_valid_loss = weight_val_loss 
                torch.save(model.state_dict(), f'{ckpt_path}/model.pth')
        
            model_copy = copy.deepcopy(model)     
            model_copy.load_state_dict(torch.load(f'{ckpt_path}/model.pth', map_location=device)) 

            test_loss_big, test_mape_big, test_rmse_big, mtest_loss_ts_big, mtest_mape_ts_big, mtest_rmse_ts_big = eval(
                model_copy, g, test_big_loader, device, args, adj_csr) 
            test_loss_sml, test_mape_sml, test_rmse_sml, mtest_loss_ts_sml, mtest_mape_ts_sml, mtest_rmse_ts_sml = eval(
                model_copy, g, test_sml_loader,device, args, adj_csr)

            log = ('Epoch: {:03d}, {} '
                   'bigtest MAE:{:.6f}, RMSE:{:.6f} || '
                   'smltest MAE:{:.6f}, RMSE:{:.6f} ')

            print(log.format(e, time.strftime("%Y%m%d %H:%M:%S", time.localtime()),
                             test_loss_big,  test_rmse_big, 
                             test_loss_sml,  test_rmse_sml 
                             ), flush=True)
        else:
            val_loss_big, val_loss_sml=None,None 
            test_loss_big, test_loss_sml=None,None
            test_rmse_big, test_rmse_sml=None,None
        

        log_item = {
                "train_loss": train_loss,

                'val_loss_big': val_loss_big,
                'val_loss_sml': val_loss_sml,

                "test_loss_big": test_loss_big,
                "test_loss_sml": test_loss_sml,
                "test_rmse_big": test_rmse_big,
                "test_rmse_sml": test_rmse_sml,

                "train_domain_loss": train_domain_loss,

                "lr": optimizer.param_groups[0]['lr']
            }
        
        
        for key, value in log_item.items():
            if value is not None:
                writer.add_scalar(key, value, e)
 
    writer.close()