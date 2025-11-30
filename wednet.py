import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class ReverseLayerF(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None


class Discriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super(Discriminator, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.LayerNorm(hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x, reverse_alpha=None):
      
        if reverse_alpha is not None:
            x = ReverseLayerF.apply(x, reverse_alpha)
        
        
        x = x.mean(dim=1)  
 
        x = self.fc1(x)      # [b, n, hidden_dim]
        x = self.bn1(x)
        x = self.relu(x)
        x = self.fc2(x)      # [b, n, 1]
        x = x.squeeze(-1)    # [b, n]
 
        x = x.mean(dim=1)    # [b]
        return x   


class LinearDIY(nn.Module):
    def __init__(self,c_in,c_out):
        super(LinearDIY,self).__init__()
        
        self.linear_w = torch.nn.init.kaiming_normal_(nn.Parameter(torch.ones([c_out, c_in])))
        self.linear_b = nn.Parameter(torch.zeros(c_out))

    def forward(self,x,linear_w=None, linear_b=None):
        if linear_w==None:linear_w=self.linear_w
        if linear_b==None:linear_b=self.linear_b
        x= F.linear(x, linear_w, linear_b,)
        return x


class AttentionLayer(nn.Module):
    """Perform attention across the -2 dim (the -1 dim is `model_dim`).

    Make sure the tensor is permuted to correct shape before attention.

    E.g.
    - Input shape (batch_size, in_steps, num_nodes, model_dim).
    - Then the attention will be performed across the nodes.

    Also, it supports different src and tgt length.

    But must `src length == K length == V length`.

    """

    def __init__(self, model_dim, num_heads=8, mask=False,adj_proj = False,numnodes =66):
        super().__init__()

        self.model_dim = model_dim
        self.num_heads = num_heads
        self.mask = mask

        self.head_dim = model_dim // num_heads

        self.FC_Q = LinearDIY(model_dim, model_dim)
        self.FC_K = LinearDIY(model_dim, model_dim)
        self.FC_V = LinearDIY(model_dim, model_dim)

        self.out_proj = LinearDIY(model_dim, model_dim)

        if adj_proj:
            self.adj_proj = nn.Sequential(
                nn.Linear(numnodes, numnodes),
                nn.Tanh(), 
            )
            self.gate_linear = nn.Sequential(
                nn.Linear(2, 2),  
                nn.LeakyReLU(),
                nn.Linear(2, 1),
                nn.Sigmoid()
            )
    

    def forward(self, query, key, value, adj=None ):
        # Q    (batch_size, ..., tgt_length, model_dim)
        # K, V (batch_size, ..., src_length, model_dim)
        batch_size = query.shape[0]
        tgt_length = query.shape[-2]
        src_length = key.shape[-2]

        
        query = self.FC_Q(query)
        key = self.FC_K(key)
        value = self.FC_V(value)

        # Qhead, Khead, Vhead (num_heads * batch_size, ..., length, head_dim)
        query = torch.cat(torch.split(query, self.head_dim, dim=-1), dim=0) 
        key = torch.cat(torch.split(key, self.head_dim, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.head_dim, dim=-1), dim=0)

        key = key.transpose( -1, -2 )  # (num_heads * batch_size, ..., head_dim, src_length)
        attn_score = ( query @ key ) / self.head_dim**0.5  # (num_heads * batch_size, ..., tgt_length, src_length)

        
        if adj is not None: 
            d_t,d_n = attn_score.shape[1],attn_score.shape[2]  
            adj_proj = self.adj_proj(adj)  # Shape: (B, N, N) -> (B, N, N)
            adj_proj = adj_proj.unsqueeze(1).repeat(self.num_heads, d_t, 1, 1)
            # attn_score = attn_score + adj_proj  
            attn_mean = attn_score.mean(dim=(0, 1))    
            adj_mean = adj_proj.mean(dim=(0,1))             
            gate_input = torch.stack([attn_mean, adj_mean], dim=-1).view(-1, 2)  
            gate = self.gate_linear(gate_input)      
            gate = gate.view(d_n, d_n)                 
  
            gate = gate.unsqueeze(0).unsqueeze(0)    
            attn_score = attn_score +   gate * adj_proj
        

        if self.mask:
            mask = torch.ones( tgt_length, src_length, dtype=torch.bool, device=query.device).tril()  # lower triangular part of the matrix
            attn_score.masked_fill_(~mask, -torch.inf)  # fill in-place

        attn_score = torch.softmax(attn_score, dim=-1)
        out = attn_score @ value  # (num_heads * batch_size, ..., tgt_length, head_dim)
        out = torch.cat( torch.split(out, batch_size, dim=0), dim=-1 )  # (batch_size, ..., tgt_length, head_dim * num_heads = model_dim)

        out = self.out_proj(out)

        return out,attn_score

class feed_forward_DIY(nn.Module):
    def __init__(self,model_dim,feed_forward_dim):
        super(feed_forward_DIY, self).__init__()
        self.l1=LinearDIY(model_dim, feed_forward_dim)
        self.relu=nn.ReLU(inplace=True)
        self.l2=LinearDIY(feed_forward_dim, model_dim)
    def forward(self, x,vars=None):
        if vars is not None:
            pass
        else:
            x = self.l1(x)
            x = self.relu(x)
            x = self.l2(x)
        return x

class SelfCrossAttentionLayer(nn.Module):
    def __init__( self, model_dim, feed_forward_dim=256, num_heads=8, dropout=0, mask=False,other_layer=True,adj_proj = False,numnodes=None ):
        super().__init__()

        self.other_layer=other_layer 
        self.attn = AttentionLayer(model_dim, num_heads, mask=mask,adj_proj =adj_proj,numnodes=numnodes)

        if other_layer:
            self.ln1 = nn.LayerNorm(model_dim)
            self.feed_forward = feed_forward_DIY(model_dim,feed_forward_dim)
            self.ln2 = nn.LayerNorm(model_dim)
            self.dropout1 = nn.Dropout(dropout)
            self.dropout2 = nn.Dropout(dropout)


    def reset_parameters(self):
        self.attn.reset_parameters()
        if self.other_layer:
            self.ln1.reset_parameters()
            self.ln2.reset_parameters()
            self.feed_forward.reset_parameters()


    def forward(self, x_q,x_kv, dim=-2,adj=None, ):
        x_q = x_q.transpose(dim, -2)
        x_kv = x_kv.transpose(dim, -2)
        residual = x_kv

 
        out,attnx = self.attn(x_q, x_kv, x_kv,adj)  # (batch_size, ..., length, model_dim)

        if self.other_layer:
            out = self.dropout1(out)
            out = self.ln1(residual + out)
            residual = out
            out = self.feed_forward(out)
            out = self.dropout2(out)
            out = self.ln2(residual + out)

        out = out.transpose(dim, -2)

         
        return out,attnx
     


class NodesnumAdapter(nn.Module):
    def __init__(self, domain_numnodes, banknodes=32, hidden_dim=128):
        """
        domain_numnodes: dict, e.g. [66]
        banknodes: int, unified number of output nodes 
        """
        super(NodesnumAdapter, self).__init__()
        self.adapters = nn.ModuleList()

        for n_nodes in domain_numnodes:
            self.adapters.append(  
                nn.Sequential(
                    nn.Linear(n_nodes, hidden_dim),      # project node axis
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, banknodes),
            ))
        
        self.banknodes =banknodes
    

    def forward(self, x, city_id):
        """
        x: [B, T, N_i, D] 
        return: [B, T, n, D]
        """
        B, T, N, D = x.shape 
        # reshape to [B*T, D, N]
        x_perm = x.permute(0, 1, 3, 2).reshape(-1, D, N)  # [B*T, D, N]
        x_proj = self.adapters[city_id](x_perm)         # [B*T, D, n]
        x_out = x_proj.reshape(B, T, D, self.banknodes).permute(0, 1, 3, 2)  # [B, T, n, D]
        return x_out


class NodesnumAdapterReverse(nn.Module):
    def __init__(self, domain_numnodes, banknodes=32, hidden_dim=128):
        """
        domain_numnodes: dict, e.g. [66]
        banknodes: int, unified number of output nodes 
        """
        super(NodesnumAdapterReverse, self).__init__()
        self.adapters = nn.ModuleList()

        for n_nodes in domain_numnodes:
            self.adapters.append(  
                nn.Sequential(
                    nn.Linear(banknodes, hidden_dim),      # project node axis
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, n_nodes),
            ))
        
        self.domain_numnodes = domain_numnodes
    

    def forward(self, x, domainid=0):
        """
        x: [B, T, N_i, D]  
        return: [B, T, n, D]
        """
        B, T, N, D = x.shape 
        # reshape to [B*T, D, N]
        x_perm = x.permute(0, 1, 3, 2).reshape(-1, D, N)  # [B*T, D, N]
        x_proj = self.adapters[domainid](x_perm)         # [B*T, D, n]
        x_out = x_proj.reshape(B, T, D, self.domain_numnodes[domainid]).permute(0, 1, 3, 2)  # [B, T, n, D]
        return x_out


class WEDNet(nn.Module):
    def __init__(
        self,
        in_steps=12,
        out_steps=12,
        steps_per_day=24,
        days_per_week=7,
        input_dim=2,
        output_dim=2,
        input_embedding_dim=12,
        tod_embedding_dim=12,
        dow_embedding_dim=12,
        spatial_embedding_dim=0,
        adaptive_embedding_dim=36,
        feed_forward_dim=256,
        num_heads=4,
        num_layers=3,  
        dropout=0.1,
        input_dim_weat=2, 
        banknodes=32,
        domain_numnodes = [66],
        domainid = 0,
       
        memsize_intrinsic=30,  
        memsize_withweat=30,  
        use_mixed_proj=True, 
        adj_proj = True,
        proj_numnodes= True,  
        

    
    ):
        super().__init__()

        self.in_steps = in_steps
        self.out_steps = out_steps
        self.steps_per_day = steps_per_day
        self.days_per_week = days_per_week
        self.input_dim = input_dim
        self.input_dim_weat = input_dim_weat
        self.output_dim = output_dim
        self.input_embedding_dim = input_embedding_dim
        self.tod_embedding_dim = tod_embedding_dim
        self.dow_embedding_dim = dow_embedding_dim
        self.spatial_embedding_dim = spatial_embedding_dim
        self.adaptive_embedding_dim = adaptive_embedding_dim
        self.model_dim = (
            input_embedding_dim
            + tod_embedding_dim
            + dow_embedding_dim
            + spatial_embedding_dim
            + adaptive_embedding_dim
        )
        self.num_heads = num_heads
        self.num_layers = num_layers 
        self.use_mixed_proj = use_mixed_proj  
    


        self.input_proj = nn.Linear(input_dim, input_embedding_dim)
        self.input_proj_w = nn.Linear(input_dim_weat, input_embedding_dim)

        if tod_embedding_dim > 0:
            self.tod_embedding = nn.Embedding(steps_per_day, tod_embedding_dim) 
        if dow_embedding_dim > 0:
            self.dow_embedding = nn.Embedding(7, dow_embedding_dim)

        if spatial_embedding_dim > 0:
            self.node_emb_list = nn.ParameterList()  
            for num_nodes in domain_numnodes:
                node_emb = nn.Parameter(torch.empty(num_nodes, spatial_embedding_dim))
                nn.init.xavier_uniform_(node_emb)
                self.node_emb_list.append(node_emb)
        if adaptive_embedding_dim > 0:
            self.adaptive_embedding_list = nn.ParameterList()  
            for num_nodes in domain_numnodes:
                adaptive_embedding = nn.Parameter(torch.empty(in_steps, num_nodes, adaptive_embedding_dim))
                nn.init.xavier_uniform_(adaptive_embedding)
                self.adaptive_embedding_list.append(adaptive_embedding)

        self.proj_numnodes=proj_numnodes
        if proj_numnodes:
            self.nodesnum_adapter=NodesnumAdapter(domain_numnodes,banknodes=banknodes)
            self.nodesnum_adapter_w=NodesnumAdapter(domain_numnodes,banknodes=banknodes)
         
        self.att_model_dim = self.model_dim//2
        self.proj_model_dim = nn.Linear(self.model_dim,self.att_model_dim)
        self.proj_model_dim_w = nn.Linear(self.model_dim,self.att_model_dim)
         

        # Flow modeling attention layers
        self.attn_layers_t = nn.ModuleList( [ SelfCrossAttentionLayer(self.att_model_dim, feed_forward_dim, num_heads, dropout) for _ in range(self.num_layers) ] )
        self.attn_layers_s = nn.ModuleList( [ SelfCrossAttentionLayer(
                                                self.att_model_dim, feed_forward_dim, num_heads, dropout,adj_proj = adj_proj,numnodes=domain_numnodes[domainid]) 
                                             for _ in range(self.num_layers) ] )
         
        
        # Cross-attention for integrating weather into flow
        self.attn_layers_t_cross =  nn.ModuleList([SelfCrossAttentionLayer(self.att_model_dim, feed_forward_dim, num_heads, dropout) for _ in range(self.num_layers) ] )
        self.attn_layers_s_cross =  nn.ModuleList([SelfCrossAttentionLayer(
                                                    self.att_model_dim, feed_forward_dim, num_heads, dropout,adj_proj = adj_proj,numnodes=domain_numnodes[domainid]) 
                                                   for _ in range(self.num_layers) ] )
       
        self.weather_gate = nn.Sequential(
            nn.Linear(self.att_model_dim * 2, self.att_model_dim),
            nn.ReLU(),
            nn.Linear(self.att_model_dim, 1),
            nn.Sigmoid()
        )
        
        # Initialize Memory Banks
       
        self.memory_bank_intrinsic = MemoryBank(memsize_intrinsic, self.att_model_dim, num_heads)
        self.memory_bank_withweat = MemoryBank(memsize_withweat, self.att_model_dim, num_heads)


 
         
        self.discriminator = Discriminator(input_dim=self.att_model_dim) # input_dim is doubled due to concatenation
        self.predictor = Predictor(
            in_steps=in_steps,
            model_dim=self.att_model_dim , 
            out_steps=out_steps,
            output_dim=output_dim,
            use_mixed_proj=use_mixed_proj,
            domain_numnodes=domain_numnodes,
            banknodes=banknodes,
            proj_numnodes=proj_numnodes,
            
        )


    def forward(self, x, x_weat=None, day_week=None , reverse_alpha=None,adj = None ,rtnatt=False):
        domain_id=0
        batch_size = x.shape[0]

        if self.tod_embedding_dim > 0:
            tod = day_week[..., 0] 
            dow = day_week[..., 1] 

        x = self.input_proj(x)
        x_weat = self.input_proj_w(x_weat)
        features = [x]
        features_w=[x_weat]
        if self.tod_embedding_dim > 0:
            tod_emb = self.tod_embedding(tod.long() )
            features.append(tod_emb)
            features_w.append(tod_emb)
        if self.dow_embedding_dim > 0:
            dow_emb = self.dow_embedding( dow.long() )  
            features.append(dow_emb)
            features_w.append(dow_emb)

        if self.spatial_embedding_dim > 0:
            spatial_emb = self.node_emb_list[domain_id].expand( batch_size, self.in_steps, *self.node_emb_list[domain_id].shape)
            features.append(spatial_emb)
            features_w.append(spatial_emb)
        if self.adaptive_embedding_dim > 0:
            adp_emb = self.adaptive_embedding_list[domain_id].expand( size=(batch_size, *self.adaptive_embedding_list[domain_id].shape))
            features.append(adp_emb)
            features_w.append(adp_emb) 
        
        x = torch.cat(features, dim=-1)  
        x_weat = torch.cat(features_w,dim=-1)

        if self.proj_numnodes:
            x = self.nodesnum_adapter(x,domain_id)
            x_weat = self.nodesnum_adapter_w(x_weat,domain_id)
        
 
        x = self.proj_model_dim(x)
        x_weat = self.proj_model_dim_w(x_weat)
        
         
        x_flow_intrinsic = x # Store flow intrinsic for predictor
        attn_intrinsic_s,attn_intrinsic_t = [],[]
        for attn in self.attn_layers_t:  # Flow temporal attention
            x_flow_intrinsic,att = attn(x_flow_intrinsic, x_flow_intrinsic, dim=1 ) 
            attn_intrinsic_t.append(att)
        for attn in self.attn_layers_s:
            x_flow_intrinsic,att = attn(x_flow_intrinsic, x_flow_intrinsic, dim=2,adj = adj ) 
            attn_intrinsic_s.append(att)

        x_flow_withweat = x
        attn_withweat_s,attn_withweat_t = [],[]
        for attn in self.attn_layers_t_cross:
            x_flow_withweat,att = attn(x_flow_withweat,x_weat,  dim=1 )
            attn_withweat_t.append(att)
        for attn in self.attn_layers_s_cross:
            x_flow_withweat,att = attn(x_flow_withweat,x_weat,  dim=2,adj = adj )
            attn_withweat_s.append(att)

         
        x_flow_intrinsic = self.memory_bank_intrinsic(x_flow_intrinsic)
        x_flow_withweat = self.memory_bank_withweat(x_flow_withweat)

     
        domain_output = self.discriminator(x_flow_intrinsic, reverse_alpha)  
    

        thre = self.weather_gate(torch.cat([x_flow_intrinsic, x_flow_withweat], dim=-1))
         
        x_combined = thre * x_flow_intrinsic + (1-thre) * x_flow_withweat

        prediction_output = self.predictor(x_combined)
        
 
        if rtnatt:
            return prediction_output, domain_output,attn_intrinsic_s,attn_intrinsic_t,attn_withweat_s,attn_withweat_t
        else:
            return prediction_output, domain_output


class MemoryBank(nn.Module):
    def __init__(self, memory_size, model_dim, num_heads=4):
        super().__init__()
        self.memory_size = memory_size
        self.model_dim = model_dim
        
        # Learnable memory bank as a set of key-value pairs
        self.memory_keys = nn.Parameter(torch.empty(memory_size, model_dim))
        self.memory_values = nn.Parameter(torch.empty(memory_size, model_dim))
        nn.init.xavier_uniform_(self.memory_keys)
        nn.init.xavier_uniform_(self.memory_values)

        # Attention mechanism to query the memory bank
        self.memory_attention = AttentionLayer(model_dim, num_heads=num_heads)
        self.output_proj = nn.Linear(model_dim * 2, model_dim) # For combining original and retrieved features

    def forward(self, x):
        # x: [B, T, N, D] (query for the memory bank)
        B, T, N, D = x.shape 
        query_flattened = x.view(-1, D)

         
        memory_keys_expanded = self.memory_keys.unsqueeze(0).expand(B * T * N, -1, -1)
        memory_values_expanded = self.memory_values.unsqueeze(0).expand(B * T * N, -1, -1)
 
        retrieved_features, _ = self.memory_attention(
            query_flattened.unsqueeze(1), # [B*T*N, 1, D]
            memory_keys_expanded,         # [B*T*N, memory_size, D]
            memory_values_expanded,        # [B*T*N, memory_size, D],.

        ) 
        retrieved_features = retrieved_features.squeeze(1).view(B, T, N, D)
 
        combined_features = torch.cat([x, retrieved_features], dim=-1)
        updated_x = self.output_proj(combined_features)

        return updated_x


class Predictor(nn.Module):
    def __init__(
        self,
        in_steps,
        model_dim, 
        out_steps,
        output_dim,
        use_mixed_proj,
        domain_numnodes,
        banknodes,

        proj_numnodes,

    ):
        super().__init__()
        self.in_steps = in_steps
        self.model_dim = model_dim
        self.out_steps = out_steps
        self.output_dim = output_dim
        self.use_mixed_proj = use_mixed_proj
        
        self.proj_numnodes= proj_numnodes
        if proj_numnodes: 
            self.nodesnum_adapter_reverse = NodesnumAdapterReverse(domain_numnodes,banknodes)
 
        if use_mixed_proj:
            self.output_proj = LinearDIY( in_steps * model_dim, out_steps * output_dim ,)
        else:
            self.temporal_proj = LinearDIY(in_steps, out_steps)
            self.output_proj = LinearDIY(model_dim, output_dim)
       
    
    def forward(self,x):
        # x will be [B, T, N, model_dim * 2] due to concatenation  
        if self.proj_numnodes:
            x = self.nodesnum_adapter_reverse(x)

        batch_size,_,num_nodes,_ = x.shape

        if self.use_mixed_proj:
            out = x.transpose(1, 2)  # (batch_size, num_nodes, in_steps, model_dim)
            out = out.reshape( batch_size, num_nodes, self.in_steps * self.model_dim)
            
            out = self.output_proj(out).view( batch_size, num_nodes, self.out_steps, self.output_dim)
            out = out.transpose(1, 2)  # (batch_size, out_steps, num_nodes, output_dim)
        else:
            out = x.transpose(1, 3)  # (batch_size, model_dim, num_nodes, in_steps)
            out = self.temporal_proj(out)  # (batch_size, model_dim, num_nodes, out_steps)
            out = self.output_proj( out.transpose(1, 3) )  # (batch_size, out_steps, num_nodes, output_dim)
 
        return out