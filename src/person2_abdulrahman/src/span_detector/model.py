"""Pretrained encoder with a new two-class token head."""
MODEL_IDS = {'modernbert':'answerdotai/ModernBERT-base',
             'longformer':'allenai/longformer-base-4096'}

class Model:
    @staticmethod
    def load(name, checkpoint=None):
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        path = checkpoint or MODEL_IDS[name]
        tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
        kwargs = {'num_labels':2, 'id2label':{0:'SUPPORTED',1:'HALLUCINATED'},
                  'label2id':{'SUPPORTED':0,'HALLUCINATED':1}}
        if name == 'modernbert': kwargs.update(attn_implementation='sdpa', reference_compile=False)
        model = AutoModelForTokenClassification.from_pretrained(path, **kwargs)
        return model, tokenizer
