"""Run one independent encoder/dataset experiment."""
import argparse
import json
import math
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup
from .data import load_rows, SpanDataset, Collator
from .model import Model
from .metrics import evaluate_predictions


class Trainer:
    def __init__(self, model, args, device, run=None):
        self.model,self.args,self.device = model,args,device
        self.run = run
        self.batch_step = 0
        self.dtype = torch.bfloat16 if device.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float16
        self.amp = device.type=='cuda' and not args.fp32
        self.scaler = torch.amp.GradScaler('cuda',enabled=self.amp and self.dtype==torch.float16)
        self.loss = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.,args.positive_weight],device=device),ignore_index=-100)
    def forward(self, inputs):
        with torch.autocast(device_type=self.device.type,dtype=self.dtype,enabled=self.amp):
            return self.model(**{k:v.to(self.device) for k,v in inputs.items()}).logits
    def fit_epoch(self, loader, optimizer, scheduler):
        self.model.train(); optimizer.zero_grad(set_to_none=True); total=0.
        torch.cuda.reset_peak_memory_stats(self.device)
        bar = tqdm(loader,desc='Train')
        for i,(inputs,labels,_) in enumerate(bar):
            logits = self.forward(inputs)
            if logits.device != self.device:
                raise RuntimeError(f'Unexpected output device: {logits.device}')
            loss = self.loss(logits.float().reshape(-1,2),labels.to(self.device).reshape(-1))
            if not torch.isfinite(loss): raise RuntimeError('Non-finite loss. Try --fp32 or a lower learning rate.')
            group_size = min(self.args.accum,len(loader)-(i//self.args.accum)*self.args.accum)
            self.scaler.scale(loss/group_size).backward(); total+=loss.item()
            if i == 0:
                grads = [p.grad for p in self.model.parameters() if p.grad is not None]
                if not grads or any(g.device != self.device for g in grads):
                    raise RuntimeError('GPU gradient verification failed.')
                print(f'GPU verified: logits={logits.device}, gradients={grads[0].device}')
            if (i+1)%self.args.accum==0 or i+1==len(loader):
                self.scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
                prev_scale = self.scaler.get_scale(); self.scaler.step(optimizer); self.scaler.update()
                if self.scaler.get_scale()>=prev_scale: scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            self.batch_step += 1
            if self.run is not None and (self.batch_step % 20 == 0 or i+1 == len(loader)):
                self.run.log({'batch_step': self.batch_step, 'train/batch_loss': loss.item(),
                              'train/running_loss': total/(i+1),
                              'train/learning_rate': optimizer.param_groups[0]['lr']})
            bar.set_postfix(loss=f'{total/(i+1):.4f}', VRAM=f'{torch.cuda.memory_allocated(self.device)/1024**3:.2f}GiB')
        peak_alloc = torch.cuda.max_memory_allocated(self.device)/1024**3
        peak_reserved = torch.cuda.max_memory_reserved(self.device)/1024**3
        print(f'Epoch peak CUDA memory: allocated={peak_alloc:.2f} GiB, reserved={peak_reserved:.2f} GiB')
        if self.run is not None:
            self.run.log({'gpu/peak_allocated_gib':peak_alloc, 'gpu/peak_reserved_gib':peak_reserved})
        return total/len(loader)
    @torch.no_grad()
    def predict(self, loader):
        self.model.eval(); records=[]
        for inputs,_,rows in tqdm(loader,desc='Evaluate'):
            probs = self.forward(inputs).float().softmax(-1)[:,:,1].cpu().numpy()
            for i,row in enumerate(rows):
                start = row['answer_start']; end = start+len(row['answer_labels'])
                records.append((row,probs[i,start:end].copy()))
        return records


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=['modernbert','longformer'],default='modernbert')
    p.add_argument('--dataset',choices=['ragtruth','psiloqa'],default='ragtruth')
    p.add_argument('--max-length',type=int,default=2048); p.add_argument('--context-limit',type=int)
    p.add_argument('--epochs',type=int,default=3); p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--accum',type=int,default=16); p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--positive-weight',type=float,default=1.0); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--limit-train',type=int); p.add_argument('--limit-eval',type=int)
    p.add_argument('--audit-only',action='store_true'); p.add_argument('--fp32',action='store_true')
    p.add_argument('--skip-test',action='store_true',help='For smoke tests; do not access held-out test results.')
    p.add_argument('--out',default='runs/modernbert_ragtruth')
    p.add_argument('--wandb',action='store_true',help='Log metrics to Weights & Biases')
    p.add_argument('--wandb-project',default='cmpe460-rag-hallucination')
    p.add_argument('--wandb-entity',default=None)
    p.add_argument('--run-name',default=None)
    p.add_argument('--wandb-save-model',action='store_true',help='Upload best checkpoint as a W&B artifact')
    args=p.parse_args()
    if args.wandb_save_model and not args.wandb: p.error('--wandb-save-model requires --wandb')
    if args.max_length<64 or args.max_length>(8192 if args.model=='modernbert' else 4096) or args.max_length%8:
        p.error('max-length must be divisible by 8 and within model limits')
    if args.model=='longformer' and args.max_length%512: p.error('Longformer max-length must be divisible by 512')
    if min(args.epochs,args.batch_size,args.accum)<1 or args.positive_weight<=0 or (args.context_limit is not None and args.context_limit<1): p.error('Invalid training settings')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available() and not args.audit_only:
        raise RuntimeError('CUDA unavailable. GPU required for training. Check your PyTorch installation.')
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('Device:',device,torch.cuda.get_device_name(0) if device.type=='cuda' else '')
    if device.type == 'cuda':
        print(f'CUDA {torch.version.cuda}; dedicated VRAM: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.2f} GiB')
    from transformers import AutoTokenizer
    from .model import MODEL_IDS
    tokenizer=AutoTokenizer.from_pretrained(MODEL_IDS[args.model],use_fast=True)
    splits=load_rows(args.dataset,args.seed); datasets={}; stats={}
    for split in ('train','validation','test'):
        if split=='test' and (args.skip_test or args.audit_only): continue
        rows=splits[split]; limit=args.limit_train if split=='train' else args.limit_eval
        if limit is not None:
            rows=random.Random(args.seed).sample(rows,min(limit,len(rows)))
        print('\n',split)
        ds=SpanDataset(rows,tokenizer,args.max_length,args.context_limit,args.model); datasets[split]=ds
        stats[split]=dict(total=len(rows),retained=len(ds),skipped=dict(ds.skipped),context_truncated=ds.truncated_context,
                          positive=sum(bool(r['spans']) for r in ds.items))
    datasets['train'].audit(tokenizer)
    print(json.dumps(stats,indent=2))
    if args.audit_only: return
    out=Path(args.out)
    if (out/'best').exists(): raise FileExistsError(f'{out}/best exists; use a new --out directory')
    out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(args),indent=2)); (out/'data_stats.json').write_text(json.dumps(stats,indent=2))
    run=None
    if args.wandb:
        import wandb
        run=wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                       name=args.run_name or f'{args.model}-{args.dataset}-{args.max_length}',
                       config={**vars(args), 'device':str(device), 'pretrained_model':MODEL_IDS[args.model],
                               'effective_batch_size':args.batch_size*args.accum, 'data_stats':stats})
        run.define_metric('batch_step')
        run.define_metric('train/batch_loss',step_metric='batch_step')
        run.define_metric('train/running_loss',step_metric='batch_step')
        run.define_metric('train/learning_rate',step_metric='batch_step')
        run.define_metric('epoch')
        run.define_metric('val/*',step_metric='epoch')
        run.define_metric('train/epoch_loss',step_metric='epoch')
    model,_=Model.load(args.model); model.to(device); model.gradient_checkpointing_enable()
    if not all(p.device == device for p in model.parameters()):
        raise RuntimeError('Not all model parameters are on CUDA.')
    print('Model parameter device:', next(model.parameters()).device)
    collator=Collator(tokenizer,args.model=='longformer')
    loaders={k:DataLoader(v,batch_size=args.batch_size,shuffle=k=='train',collate_fn=collator) for k,v in datasets.items()}
    trainer=Trainer(model,args,device,run)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    steps=math.ceil(len(loaders['train'])/args.accum)*args.epochs
    scheduler=get_linear_schedule_with_warmup(optimizer,int(.1*steps),steps)
    best=-1.; history=[]; best_threshold=.5
    for epoch in range(1,args.epochs+1):
        loss=trainer.fit_epoch(loaders['train'],optimizer,scheduler)
        records=trainer.predict(loaders['validation'])
        # Choose threshold and checkpoint using validation only; prefer .5 on ties.
        results=[(th,evaluate_predictions(records,th)) for th in (.5,.3,.4,.6,.7,.8,.9)]
        th,metrics=max(results,key=lambda pair:pair[1]['example_f1'])
        entry=dict(epoch=epoch,loss=loss,threshold=th,**metrics); history.append(entry)
        print(json.dumps(entry,indent=2)); (out/'history.json').write_text(json.dumps(history,indent=2))
        if run is not None:
            run.log({'epoch':epoch,'train/epoch_loss':loss,'val/threshold':th,
                     **{f'val/{k}':v for k,v in metrics.items() if isinstance(v,(int,float))}})
        if metrics['example_f1']>best:
            best=metrics['example_f1']; best_threshold=th
            model.save_pretrained(out/'best'); tokenizer.save_pretrained(out/'best')
            (out/'best_validation.json').write_text(json.dumps(entry,indent=2))
            if run is not None:
                run.summary.update({f'best_val/{k}':v for k,v in entry.items()})
    if run is not None and args.wandb_save_model:
        artifact=wandb.Artifact(f'{args.model}-{args.dataset}-{run.id}',type='model',
                                metadata={'validation_f1':best,'threshold':best_threshold})
        artifact.add_dir(str(out/'best'),name='best')
        artifact.add_file(str(out/'best_validation.json'))
        artifact.add_file(str(out/'config.json'),name='training_config.json')
        run.log_artifact(artifact,aliases=['latest','best'])
    if args.skip_test:
        if run is not None: run.finish()
        return
    # Free optimizer and training model before loading the best checkpoint.
    del optimizer,scheduler,trainer,model
    if device.type=='cuda': torch.cuda.empty_cache()
    model,_=Model.load(args.model,str(out/'best')); model.to(device)
    test=Trainer(model,args,device).predict(loaders['test'])
    result=dict(threshold=best_threshold,**evaluate_predictions(test,best_threshold))
    (out/'test_metrics.json').write_text(json.dumps(result,indent=2)); print('TEST:',json.dumps(result,indent=2))
    if run is not None:
        run.log({f'test/{k}':v for k,v in result.items() if isinstance(v,(int,float))})
        run.summary.update({f'test/{k}':v for k,v in result.items()})
        run.finish()

if __name__=='__main__': main()
