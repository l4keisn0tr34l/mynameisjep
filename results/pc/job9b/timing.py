"""JOB_9b: synthetic-batch timing of the LeWM training step (repo's loss), no dataset. Model built exactly as ~/ext_repos/LeWorldModel/train.py does, except the encoder
is transformers ViTModel with the 'tiny' config written out (stable_pretraining not installed, so vit_hf('tiny') could not be read: hidden 192, 12 layers, 3 heads, mlp 768, qkv_bias True = DeiT-tiny)."""
import sys, json, time, numpy as np, torch
sys.path.insert(0, str(__import__("pathlib").Path.home() / "ext_repos/LeWorldModel"))
from transformers import ViTConfig, ViTModel
from jepa import JEPA
from module import ARPredictor, Embedder, MLP, SIGReg
dev = "cuda"; D = 192; HID = 192
enc = ViTModel(ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768, image_size=224, patch_size=14, num_channels=3, qkv_bias=True), add_pooling_layer=False)
pred = ARPredictor(num_frames=3, input_dim=D, hidden_dim=HID, output_dim=HID, depth=6, heads=16, mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0)
model = JEPA(encoder=enc, predictor=pred, action_encoder=Embedder(input_dim=10, emb_dim=D),
             projector=MLP(input_dim=HID, output_dim=D, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d), pred_proj=MLP(input_dim=HID, output_dim=D, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d)).to(dev)
sig = SIGReg(knots=17, num_proj=1024).to(dev); opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-3)
nparam = {"total": sum(p.numel() for p in model.parameters()), "encoder": sum(p.numel() for p in enc.parameters())}
def step(B):
    batch = {"pixels": torch.randn(B, 4, 3, 224, 224, device=dev), "action": torch.randn(B, 4, 10, device=dev)}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.encode(batch); emb, act = out["emb"], out["act_emb"]
        pe = model.predict(emb[:, :3], act[:, :3]); pl = (pe - emb[:, 1:]).pow(2).mean(); sl = sig(emb.transpose(0, 1)); loss = pl + 0.09 * sl
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); return float(loss)
res = {"params": nparam, "gpu": torch.cuda.get_device_name(0), "batches": {}}
for B in (128, 64, 32, 16):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        for _ in range(10): step(B)
        torch.cuda.synchronize(); ts = []
        for _ in range(50): torch.cuda.synchronize(); t = time.time(); step(B); torch.cuda.synchronize(); ts.append(time.time() - t)
        res["batches"][B] = {"median_s_per_step": float(np.median(ts)), "p10": float(np.quantile(ts, .1)), "p90": float(np.quantile(ts, .9)), "peak_alloc_GB": torch.cuda.max_memory_allocated() / 1e9, "peak_reserved_GB": torch.cuda.max_memory_reserved() / 1e9}
    except torch.OutOfMemoryError as e:
        res["batches"][B] = {"OOM": str(e)[:200]}; torch.cuda.empty_cache()
    print(B, res["batches"][B], flush=True)
json.dump(res, open("results/pc/job9b/timing.json", "w"), indent=1)
