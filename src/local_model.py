"""Optional local MoGloss B inference. Models, tokenizer and poses are supplied by the caller.

The compatible motion architecture follows Hong and Kosecka's MoGloss.
See THIRD_PARTY.md for the upstream notice. This module has no download step.
"""
from pathlib import Path
import hashlib
import os

import numpy as np

EXPECTED = {
    "all_data.pt": "18ab014c2a1074630d973d51a31299390879ce81b5190069e286905ce7319a18",
    "config.json": "46dd7cb62d29c81fb551e0ef1ea274c24a46ba441eeb948897706252933df033",
    "tokenizer.json": "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066",
    "spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
}


def load_local(directory):
    """Load the specific research checkpoint in a trusted local directory on CPU."""
    root = Path(directory).expanduser().resolve(strict=True)
    for name, expected in EXPECTED.items():
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected checkpoint or resource {name}")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from torch import nn
    from transformers import T5ForConditionalGeneration, T5Config, AutoTokenizer

    class MotionEncoder(nn.Module):
        def __init__(self, config):
            super().__init__()
            d = config["d"]
            self.inp = nn.Linear(207, d)
            self.pos = nn.Embedding(config["max_len"], d)
            block = nn.TransformerEncoderLayer(d,config["heads"],4*d,batch_first=True,norm_first=True)
            self.enc = nn.TransformerEncoder(block, config["layers"], enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)

        def forward(self, frames, mask):
            positions = torch.arange(frames.size(1), device=frames.device)
            states = self.inp(frames) + self.pos(positions)
            return self.norm(self.enc(states, src_key_padding_mask=~mask))

    ckpt = torch.load(root / "all_data.pt", weights_only=True, mmap=True, map_location="cpu")
    c = ckpt["config"]
    with torch.device("meta"):
        model = nn.Module()
        model.register_buffer("mu",torch.zeros(207))
        model.register_buffer("sd",torch.ones(207))
        model.enc = MotionEncoder(c)
        cfg = T5Config.from_json_file(str(root / "config.json"))
        model.proj = nn.Linear(c["d"], cfg.d_model)
        model.t5 = T5ForConditionalGeneration(cfg)
    model.load_state_dict(ckpt["model"], strict=True, assign=True)
    model.t5.tie_weights()
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False, use_fast=True)
    return model,tokenizer


def prepare_pose(xy, confidence):
    """One COCO-WholeBody signer, frame-relative (x, y) coordinates, no time cropping."""
    p, score = [np.asarray(a,dtype=np.float32).astype(np.float64) for a in (xy,confidence)]
    if p.ndim!=3 or p.shape[1:]!=(133,2) or score.shape!=p.shape[:2] or not 1<=len(p)<=1024:
        raise ValueError("Expected [T, 133, 2] coordinates and [T, 133] scores")
    if not np.isfinite(p).all() or not np.isfinite(score).all():
        raise ValueError("Non-finite pose")
    body = [0,3,4,5,6,7,8,9,10]
    face = [*range(23,40,2), *range(83,91), 53]
    visible = score > 0.3
    sample = p[:,body][visible[:,body]]
    if len(sample)<4:
        raise ValueError("Too few visible body coordinates")
    low,high = sample.min(axis=0),sample.max(axis=0)
    side = (high-low).max()
    if not side>0:
        raise ValueError("Degenerate pose")
    blocks = []
    for indices,root in [(body,None),(list(range(91,112)),91),(list(range(112,133)),112),(face,53)]:
        origin = .5*(low+high) if root is None else p[:,root:root+1]
        offset = (p[:,indices]-origin)*((2 if root is None else 1)/side)
        part = np.concatenate((offset.clip(-1,1),score[:,indices,None].clip(0,1)),axis=-1)
        part[~visible[:,indices]] = 0.
        blocks.append(part.reshape(len(p),-1))
    return np.concatenate(blocks,axis=-1).astype(np.float32)


def pose_file(path):
    with np.load(path,allow_pickle=False) as data:
        xy = data["keypoints" if "keypoints" in data else "xy"]
        scores = data["scores"]
        if xy.ndim==4 and xy.shape[1]==1:
            xy = xy[:,0]
        if scores.ndim==3 and scores.shape[1]==1:
            scores = scores[:,0]
        return prepare_pose(xy,scores)


def hidden_states(model, frames):
    """Return unpadded final encoder states. Treat the result as private."""
    import torch
    with torch.inference_mode():
        x = torch.as_tensor(frames, dtype=model.mu.dtype, device=model.mu.device)
        if x.ndim!=2 or x.shape[1]!=207 or not 1<=len(x)<=model.enc.pos.num_embeddings:
            raise ValueError("Expected [T,207] within the model frame limit")
        if not torch.isfinite(x).all() or not x.any():
            raise ValueError("Missing pose signal")
        mask = torch.ones((1,len(x)),dtype=torch.bool,device=x.device)
        motion = model.enc(((x-model.mu)/model.sd)[None], mask)
        encoded = model.t5.encoder(inputs_embeds=model.proj(motion), attention_mask=mask.long())
        return encoded.last_hidden_state[0].cpu().numpy()


def translate(model, tokenizer, frames):
    """Unprompted 4-beam English draft, always requiring user review."""
    import torch
    from transformers.modeling_outputs import BaseModelOutput
    with torch.inference_mode():
        h = torch.as_tensor(hidden_states(model, frames), device=model.mu.device)[None]
        out = model.t5.generate(encoder_outputs=BaseModelOutput(last_hidden_state=h),
                                 attention_mask=torch.ones(h.shape[:2],device=h.device,dtype=torch.long),
                                 num_beams=4, max_new_tokens=64, do_sample=False)
        return tokenizer.batch_decode(out,skip_special_tokens=True)[0].strip()
