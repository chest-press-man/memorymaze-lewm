"""Project adaptation of spatial pooling and V-JEPA 2.1 image dense learning.

The four-region fusion and small predictor are project designs, not V-JEPA
architecture reproduction. Mask recipe: official train_2_1 vitl16 img_mask.
"""
import copy
import math

import torch
from torch import nn

from .vendor.lewm import LeWM


def pool_regions(tokens):
    b,n,d=tokens.shape;side=math.isqrt(n)
    if side*side!=n or side%2:raise ValueError('Expected an even square patch grid')
    x=tokens.reshape(b,side,side,d);half=side//2
    return torch.stack([x[:,:half,:half].mean((1,2)),x[:,:half,half:].mean((1,2)),
                        x[:,half:,:half].mean((1,2)),x[:,half:,half:].mean((1,2))],dim=1)


def block_masks(batch,side,generator):
    # Official image recipe: ten overlapping blocks, each area .15; batch
    # truncation keeps equal context/target lengths, full_complement=False.
    torch.rand(1,generator=generator);torch.rand(1,generator=generator)
    aspect=.75+.75*torch.rand(1,generator=generator).item();area=int(side*side*.15)
    h=min(side,round(math.sqrt(area*aspect)));w=min(side,round(math.sqrt(area/aspect)))
    contexts=[];targets=[]
    for _ in range(batch):
        for attempt in range(1000):
            visible=torch.ones(side,side,dtype=torch.bool)
            for _ in range(10):
                y=int(torch.randint(side-h+1,(1,),generator=generator))
                x=int(torch.randint(side-w+1,(1,),generator=generator))
                visible[y:y+h,x:x+w]=False
            context=visible.flatten().nonzero().flatten()
            target=(~visible).flatten().nonzero().flatten()
            if len(context) and len(target):break
        else:raise RuntimeError('Unable to sample nonempty context')
        contexts.append(context);targets.append(target)
    nc=min(map(len,contexts));nt=min(map(len,targets))
    return torch.stack([x[:nc] for x in contexts]),torch.stack([x[:nt] for x in targets])


def gather_tokens(x,index):
    return x.gather(1,index.unsqueeze(-1).expand(-1,-1,x.shape[-1]))


class SpatialDenseLeWM(LeWM):
    def __init__(self,base,options):
        super().__init__(base.encoder,base.predictor,base.action_encoder,base.projector,base.pred_proj)
        self.options=dict(options);self.has_pooling=options.get('pooling',False)
        self.has_dense=options.get('dense',False)
        width=self.encoder.config.hidden_size
        if self.has_pooling:
            self.spatial_fusion=nn.Linear(5*width,width)
            with torch.no_grad():
                self.spatial_fusion.weight.zero_();self.spatial_fusion.bias.zero_()
                self.spatial_fusion.weight[:,:width].copy_(torch.eye(width))
        if self.has_dense:
            self.teacher=copy.deepcopy(self.encoder).requires_grad_(False).eval()
            layer=nn.TransformerEncoderLayer(width,3,dim_feedforward=768,dropout=0.,batch_first=True,activation='gelu')
            self.patch_predictor=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
            # TransformerEncoder clones layers; initialize each independently.
            for module in self.patch_predictor.modules():
                if isinstance(module,nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:nn.init.zeros_(module.bias)
            self.patch_norm=nn.LayerNorm(width)
            self.patch_output=nn.Linear(width,width)
            self.mask_token=nn.Parameter(torch.zeros(1,1,width))
            generator=torch.Generator().manual_seed(1042)
            self.register_buffer('aux_rng_state',generator.get_state())

    def train(self,mode=True):
        super().train(mode)
        if self.has_dense:self.teacher.eval()
        return self

    def encode(self,info):
        if not self.has_pooling:return super().encode(info)
        pixels=info['pixels'];b,t=pixels.shape[:2]
        pixels=pixels.flatten(0,1).to(next(self.encoder.parameters()).dtype)
        tokens=self.encoder(pixels,interpolate_pos_encoding=True).last_hidden_state
        feature=torch.cat([tokens[:,0],pool_regions(tokens[:,1:]).flatten(1)],dim=1)
        info['emb']=self.projector(self.spatial_fusion(feature)).reshape(b,t,-1)
        if 'action' in info:info['act_emb']=self.action_encoder(info['action'])
        return info

    @torch.no_grad()
    def sync_teacher_from_student(self):
        if self.has_dense:self.teacher.load_state_dict(self.encoder.state_dict(),strict=True)

    @torch.no_grad()
    def after_optimizer_step(self):
        if self.has_dense:
            for teacher,student in zip(self.teacher.parameters(),self.encoder.parameters()):
                teacher.mul_(.996).add_(student,alpha=.004)
            for teacher,student in zip(self.teacher.buffers(),self.encoder.buffers()):teacher.copy_(student)

    def auxiliary_loss(self,pixels,update):
        if not self.has_dense:return pixels.new_zeros(()),{}
        # Dedicated saved CPU mask RNG plus forked torch RNG prevent auxiliary
        # calls changing subsequent main dropout/SIGReg streams, including resume.
        devices=[pixels.device.index or 0] if pixels.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            return self._auxiliary_loss(pixels[:,2],update)

    def _auxiliary_loss(self,images,update):
        images=images.to(next(self.encoder.parameters()).dtype)
        b=images.shape[0];side=images.shape[-1]//self.encoder.config.patch_size
        generator=torch.Generator();generator.set_state(self.aux_rng_state.cpu())
        context,target=block_masks(b,side,generator)
        self.aux_rng_state.copy_(generator.get_state().to(self.aux_rng_state.device))
        context=context.to(images.device);target=target.to(images.device)
        embeddings=self.encoder.embeddings(images,interpolate_pos_encoding=True)
        # Retain CLS and original positional embeddings; hidden patch tokens
        # never enter the student ViT, so attention cannot read their pixels.
        visible=torch.cat([embeddings[:,:1],gather_tokens(embeddings[:,1:],context)],dim=1)
        student=self.encoder.encoder(visible,return_dict=True).last_hidden_state
        student=self.encoder.layernorm(student)[:,1:]
        positions=self.encoder.embeddings.position_embeddings[:,1:]
        all_tokens=self.mask_token.expand(b,side*side,-1)+positions
        all_tokens=all_tokens.scatter(1,context.unsqueeze(-1).expand(-1,-1,student.shape[-1]),
                                      student+gather_tokens(positions.expand(b,-1,-1),context))
        prediction=self.patch_output(self.patch_norm(self.patch_predictor(all_tokens)))
        with torch.no_grad():reference=self.teacher(images,interpolate_pos_encoding=True).last_hidden_state[:,1:]
        error=(prediction-reference).abs().mean(-1)
        masked=error.gather(1,target).mean()
        cpos=torch.stack([context//side,context%side],dim=-1).float()
        tpos=torch.stack([target//side,target%side],dim=-1).float()
        weights=torch.cdist(cpos,tpos).amin(-1).clamp_min(1.).rsqrt()
        context_loss=(error.gather(1,context)*weights).mean()
        beta=.5*min(1.,(update+1)/250)
        loss=.1*(masked+beta*context_loss)
        logs={'aux_masked_l1':float(masked.detach()),'aux_context_l1':float(context_loss.detach()),
              'aux_weighted_loss':float(loss.detach()),'aux_beta':beta,
              'aux_context_tokens':context.shape[1],'aux_target_tokens':target.shape[1],
              'teacher_patch_std':float(reference.std(dim=(0,1)).mean()),
              'student_patch_std':float(student.detach().std(dim=(0,1)).mean())}
        return loss,logs

    def inference_state(self,config):
        config=copy.deepcopy(config);config['spatial_dense']=dict(self.options,dense=False)
        # Factory must respect exported dense=False even if it originally built B/C.
        config['_model_factory']='memorymaze_lewm.spatial_dense:build_model'
        omitted=('teacher.','patch_predictor.','patch_norm.','patch_output.')
        state={k:v for k,v in self.state_dict().items() if not k.startswith(omitted) and k not in ('mask_token','aux_rng_state')}
        return state,config


def build_model(config):
    from .model import create_model
    config=copy.deepcopy(config);config.pop('_model_factory',None)
    options=config.pop('spatial_dense',{})
    return SpatialDenseLeWM(create_model(config),options)


def build_control(config):
    return build_model(dict(config,spatial_dense={'pooling':False,'dense':False}))


def build_a(config):
    return build_model(dict(config,spatial_dense={'pooling':True,'dense':False}))


def build_b(config):
    return build_model(dict(config,spatial_dense={'pooling':False,'dense':True}))


def build_c(config):
    return build_model(dict(config,spatial_dense={'pooling':True,'dense':True}))
