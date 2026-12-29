"""Prepack fixed English candidates for repeated scoring on CPU or Apple Silicon."""
import numpy as np

if __package__:
    from .assistant_api import _texts
else:
    from assistant_api import _texts


class PackedMoGlossB:
    """Score every paraphrase from one encoder pass. Keep the model on its chosen device."""
    def __init__(self, model, tokenizer, variants, token_limit=768):
        import torch
        rows = [_texts(group) for group in variants]
        if len(rows)<2 or len(set(map(len,rows)))!=1:
            raise ValueError("Use two or more equal-length groups of wordings")
        if model.training or model.mu.dtype != torch.float32:
            raise ValueError("Use float32 weights in eval mode")
        device = model.mu.device
        labels = [tokenizer(phrase).input_ids for row in rows for phrase in row]
        self.lengths = np.array(list(map(len,labels))).reshape(len(rows),-1)
        if self.lengths.min()<1 or self.lengths.max()>token_limit or not 1<=token_limit<=2048:
            raise ValueError("Invalid pack size or wording too long")
        self.model = model
        self._packs = []
        start = 0
        # No token can attend to another phrase. T5 uses relative positions within a phrase.
        while start<len(labels):
            end = start
            target, decoder, ids = [], [], []
            while end<len(labels) and len(target)+len(labels[end])<=token_limit:
                tokens=labels[end]
                target.extend(tokens)
                decoder.extend([model.t5.config.decoder_start_token_id]+tokens[:-1])
                ids.extend([end-start]*len(tokens))
                end+=1
            group = torch.tensor(ids)
            allowed = torch.tril(group[:,None]==group[None,:])
            bias = torch.zeros(allowed.shape).masked_fill_(~allowed,torch.finfo(torch.float32).min)
            self._packs.append((torch.tensor(target,device=device),
                                torch.tensor(decoder,device=device)[None],
                                bias[None,None].to(device),group.to(device),end-start))
            start=end

    def __call__(self, frames):
        import torch
        m=self.model
        t5=m.t5
        device=m.mu.device
        with torch.inference_mode():
            x=torch.as_tensor(frames,dtype=torch.float32)
            if x.ndim!=2 or x.shape[1]!=207 or not 1<=len(x)<=m.enc.pos.num_embeddings:
                raise ValueError("Expected MoGloss features of shape [T,207]")
            if not torch.isfinite(x).all() or not x.any():
                raise ValueError("Missing pose signal")
            x=x.to(device)
            valid=torch.ones((1,len(x)),dtype=torch.bool,device=device)
            motion=m.enc(((x-m.mu)/m.sd)[None],valid)
            h=t5.encoder(inputs_embeds=m.proj(motion), attention_mask=valid.long()).last_hidden_state
            parts=[]
            for target,decoder,bias,group,n in self._packs:
                states=t5.decoder(input_ids=decoder,attention_mask=bias,encoder_hidden_states=h,
                                  encoder_attention_mask=valid.long(),use_cache=False).last_hidden_state[0]
                if t5.config.tie_word_embeddings:
                    states=states * t5.model_dim**-0.5
                logp=torch.log_softmax(t5.lm_head(states),dim=-1)
                terms=logp.gather(1,target[:,None]).squeeze(1)
                parts.append(torch.zeros(n,device=device).index_add_(0,group,terms))
            scores=torch.cat(parts).cpu().numpy().reshape(self.lengths.shape)
            if not np.isfinite(scores).all():
                raise ValueError("Invalid model scores")
            return scores
