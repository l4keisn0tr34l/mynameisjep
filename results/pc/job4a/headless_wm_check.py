# JOB_4a: headless DIAMOND pretrained rollout check (modelled on src/play.py prepare_play_mode). No sweep, no training.
import sys, time, json, os
from pathlib import Path
D = Path.home()/"ext_repos/diamond_job"
sys.path.insert(0, str(D/"diamond/src"))
import torch
from torch.utils.data import DataLoader
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from agent import Agent
from coroutines.collector import make_collector, NumToCollect
from coroutines.env_loop import make_env_loop
from data import BatchSampler, collate_segments_to_batch, Dataset
from envs import make_atari_env, WorldModelEnv
OmegaConf.register_new_resolver("eval", eval)
game = sys.argv[1] if len(sys.argv) > 1 else "Breakout"; n_wm = int(sys.argv[2]) if len(sys.argv) > 2 else 200
os.chdir(D/"work")
with initialize_config_dir(version_base="1.3", config_dir=str(D/"diamond/config")):
    cfg = compose(config_name="trainer")
cfg.agent = OmegaConf.load(D/"ckpt/atari_100k/config/agent/default.yaml")
cfg.env = OmegaConf.load(D/"ckpt/atari_100k/config/env/atari.yaml")
cfg.env.train.id = cfg.env.test.id = f"{game}NoFrameskip-v4"; cfg.world_model_env.horizon = 50
dev = torch.device("cuda:0")
test_env = make_atari_env(num_envs=1, device=dev, **cfg.env.test)
agent = Agent(instantiate(cfg.agent, num_actions=test_env.num_actions)).to(dev).eval()
agent.load(D/f"ckpt/atari_100k/models/{game}.pt")
npar = {k: sum(p.numel() for p in m.parameters()) for k, m in [("denoiser", agent.denoiser), ("rew_end", agent.rew_end_model), ("actor_critic", agent.actor_critic)]}
print("num_actions", test_env.num_actions, "params", npar, flush=True)
ds = Dataset(Path(f"dataset/{game}_1000")); ds.load_from_default_path()
t0 = time.time()
if len(ds) == 0:
    col = make_collector(test_env, agent.actor_critic, ds, epsilon=0, verbose=False); col.send(NumToCollect(steps=1000)); ds.save_to_default_path()
t_real = time.time() - t0
print("real env collect 1000 steps s:", round(t_real, 1), "episodes", len(ds), flush=True)
ep = ds.load_episode(0); print("episode0 len", len(ep), "obs", tuple(ep.obs.shape), ep.obs.dtype, "act", ep.act[:10].tolist(), "rew sum", ep.rew.sum().item(), flush=True)
bs = BatchSampler(ds, 0, 1, 1, cfg.agent.denoiser.inner_model.num_steps_conditioning, None, False)
dl = DataLoader(ds, batch_sampler=bs, collate_fn=collate_segments_to_batch)
wm = WorldModelEnv(agent.denoiser, agent.rew_end_model, dl, instantiate(cfg.world_model_env, num_batches_to_preload=1))
print("sampler cfg", cfg.world_model_env.diffusion_sampler, "num_steps_conditioning", cfg.agent.denoiser.inner_model.num_steps_conditioning, "img", cfg.env.train.size, flush=True)
loop = make_env_loop(wm, agent.actor_critic, 0.0)
torch.cuda.reset_peak_memory_stats(); 
with torch.no_grad():
    loop.send(1)  # warm-up (first step compiles/allocs)
    torch.cuda.synchronize(); t0 = time.time()
    got = 0
    while got < n_wm:
        loop.send(10); got += 10
    torch.cuda.synchronize(); dt = time.time() - t0
print(f"WM: {got} frames in {dt:.1f}s = {dt/got*1000:.1f} ms/frame (K={cfg.world_model_env.diffusion_sampler.num_steps_denoising}), peak VRAM MiB {torch.cuda.max_memory_allocated()/2**20:.0f}", flush=True)
