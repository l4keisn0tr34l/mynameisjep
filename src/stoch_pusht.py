"""Job 2 offline PushT collector and preregistered pilot gates (UNVERIFIED on PC)."""

import argparse
from io import BytesIO
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import logging
import os
from pathlib import Path
import random
import re
import resource
import shutil
import subprocess
import sys
import time

# Set these before importing Torch, Hugging Face or SDL.
os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
    SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pc/job2"
EXT = Path.home() / "ext_repos"
MIRROR_SLICE = EXT / "lewm_cache/gate21"
MIRROR_POOL = EXT / "lewm_cache/pool"
APPROVAL = ROOT / "docs/pc_jobs/JOB_2_PILOT_APPROVED"
SCRIPT = Path(__file__).resolve()
SWM_REV = "85d325cc77449c3889e52b03ee7e561cb2fc0383"
SWM_ARCHIVE = f"https://codeload.github.com/galilai-group/stable-worldmodel/tar.gz/{SWM_REV}"
PINNED = {
    "LeWorldModel/jepa.py": "41bad7fd21e0f14aea4c9c3d39a9c87037e787746d953ab62cdc0677e938ce96",
    "LeWorldModel/module.py": "0b258a9e8dc24c29fcb1e8c50a09ec78b8ea85aeb79e21dd8adf712396646620",
    "lewm_pusht_ckpt/config.json": "2564086e961e7b5c7c04dffc451091115b389a590645ff19653c64fd0bc16e09",
    "lewm_cache/gate21/action_scaler.json": "7bccf4919e9e84d4467c9ba3f36968738115e865df09d61d7844e32e9941c418",
    "lewm_cache/gate21/manifest.json": "c572abf42fb2201d8a999eb6089ff0d77898107ad982f66e19c9a58f73128165",
    "lewm_cache/pool/manifest.json": "45c6cb0b9ba0182e9c20a47c14fe02fe7f0fdd92bdac0add319a00135187914d",
}
REFERENCE_NPZ_SHA256 = """
f4d50017af11a6a3af8c61aad42c51de3bcdc0574e5bba35f0a21c4a863ad439 pool/chunk_000.npz
455ceb127f42131258ad62b64acef6b3b9c489c8493396954b19a2cc8f3c19ec pool/chunk_001.npz
c8225d29570aa874fb9991edbe235c6f2c739bf9addd563da52a5ef72477d6e8 pool/chunk_002.npz
5df1485503c50b10682781481d67a04f7f919651a4a188812bc4091efbf77ecf pool/chunk_003.npz
6de97eabf69b2283f4afc0281897dbd5ae2bef700f7be48e5f60fe199337663a pool/chunk_004.npz
ecd2dcb58001c9bd7eb77b8aadaa4369dc453dc239cfad0c007aed26fb5efc34 pool/chunk_005.npz
ca73119b400445fffd99cec552882616dcb2f755ab63639b2e391db0874412d5 pool/chunk_006.npz
0011f5c6f7a0ab4b2b57f9c0b7366362358eee0021483cac76f7443c0cd0389b pool/chunk_007.npz
a6d67e16d4d69115d1ab8eed56c01f5572f098928405e5696d3d0589ebdd7c02 pool/chunk_008.npz
877234953534d52158fa31412500a7e4a5aac5dc63f0c5aabf4456bc9be26b4f pool/chunk_009.npz
d8c7f6eeed34247074ccaa36020a910cbc89038453db313595dbe1c25f14de39 pool/chunk_010.npz
9d6b37a2db498019483b9ed69d77e346c39e82fa75294c7bd951b11ebc98180b pool/chunk_011.npz
196ead820a0d134d86ab1095b5afde56245938878af524f610e34b400ec4b91e pool/chunk_012.npz
cc11c2b00952e603a2161fd1193e98cbd1875eefec27b6f815083659f6f8bc30 pool/chunk_013.npz
67fe4b3feaa0646bb0214755e0bcf9d2d0f4000881ee40863b6d47be3b97ae2a pool/chunk_014.npz
b7711d66dd0651e83a7a19e281e06bc8c1a5a0bdbe38c63ed3e87aa0080bac2b pool/chunk_015.npz
6a6652fcca85a94caf89099995078dfbf6cda8e61124b44a953759323a9cf9a1 pool/chunk_016.npz
2ba114d716c7e7047da178736043eab4be12f516766ef28869dc981c35856e41 pool/chunk_017.npz
d36232dbae0cb6d610a0aebc4abf1c352da355ea22ce02d14ba3b020ae71ea4b pool/chunk_018.npz
46781563292a27178d835c0d3b3e6231a5fdba4c1d7534e847d7618a72f6d45a pool/chunk_019.npz
1db225d0c8a72b394f98000f4bc557ecaf0073b7793d0427fc990896e06ffc90 gate21/episodes/10299.npz
6113d2b228ecf3e6b807268fc3639841b8d69d139b74cea5442de080ed16e286 gate21/episodes/1036.npz
d962d91738d4b1061362c352976aeb1b604f6f49cede69b0f69401c4a8535704 gate21/episodes/11132.npz
830f962d7f725b29000003a74fc293d559c979a9aa5635ccac488905d7838aa2 gate21/episodes/1115.npz
5ac7b62cf9c6a956706a7c260ad0449a8eecfc4da9d317285683833e78104b85 gate21/episodes/1122.npz
c2d98d79301b9eb3e70402e068d26c85d0432cfeabafbb86679b70c53e2a4748 gate21/episodes/11542.npz
87df7b6491420879f22c5b811b5694c8f95a9f0b1384e02dc413ca6aa271317c gate21/episodes/1156.npz
427cb3500250e39033762a116758f8c948b6727c7ff4279192f9290df5718bc8 gate21/episodes/11595.npz
9b7631209411de95ab8182a095079d62b5092997d34b4480ae86c3d1fa12b500 gate21/episodes/11602.npz
ee30bdeae41fa78c5a23eae73c2e781222cd966f979dcf91e75c9945c7fafafe gate21/episodes/11750.npz
4cb85325017ae9703c38c383902d319e1bd5d4d90d4d664338c499108e0a9ed2 gate21/episodes/12181.npz
9385a304de2aa15d3b8902298a4f7e6543008e82ca2c89656906d55dd3ddf1a6 gate21/episodes/12284.npz
6abad5c873f3f58bbfd74c3f61717e069b9536bf188e63ef6eda43071c676c18 gate21/episodes/1245.npz
81b8765af34b301d2d95569c490a8d2ae9dc892feb6b2dc6a02e495d5acdfb0b gate21/episodes/12798.npz
e4f9281c42ccca785b8106e8ad102d56b4352bb5d2b4c7349bd18c0cf1aa40e1 gate21/episodes/13005.npz
b811ed0ca8de4829148b488b8c65c3155ad216cd1f1915e264e41c76e11547c0 gate21/episodes/13123.npz
a145d33e0f7cc07edabc07694d68567804b302eacb2e654bc6981d5585affbf9 gate21/episodes/13617.npz
c3277e56730267fe61e471bb8f9c9223c88c3b1ef722121dea58bf19cea1bcf6 gate21/episodes/13626.npz
679285497493102c440c672856d9570eb38c185600c54735cdc23952003dee38 gate21/episodes/13905.npz
59e2d36bdc60bbab05a73ec80471de185bf94d71ad432d3a20d0ed7c369f9284 gate21/episodes/14074.npz
7f87125c64a2b411f54fe62d211e1ebebe7a0345a183aaf2564a4ad8201e8bf9 gate21/episodes/14111.npz
11ce00bd99d45bb07039701758d744e9e25da4d560d6a137198143f95e1a1206 gate21/episodes/14140.npz
be1c5285cb4b919c0ca3551346c5beed4e71d3814b7ac1acf4f9937ff5bae1fb gate21/episodes/14452.npz
6e94aff14fb7b0eaca57bc1d93588b2524fc59f005044e2d670ac13a01c4b909 gate21/episodes/14527.npz
da4d3ddb0b4969c5aaada2ebb9d61e7d63741d5958ca743437b2f7542f63e54e gate21/episodes/14716.npz
a8477f079922553e1ef2dc812f4687885346947f310887123623a9c99e028570 gate21/episodes/14734.npz
f09a6e4248ae67d217aa43619cf987d1f074943c49bb6c2d755bd2c3a4b1d226 gate21/episodes/1504.npz
f9cbd3779e30045acc38852f070edf1eb80688b33f422f33b3b2730e62434e7b gate21/episodes/15095.npz
fc5f1f7064d3f5e7efd1751f3e5c29bc354e80e1a0886503d4f80872f7fc8f59 gate21/episodes/15737.npz
092f3b07dafb76a02d8c481e40856f88529c0637b797c177c25e90bff6db27d3 gate21/episodes/15922.npz
2633eaded7c56045de4e737f4f8fe4a5081b8b44281836705d8ffb96242a41a4 gate21/episodes/16384.npz
04fd41256d0381343e0c22e318283b87e705ea335f0f029940fa440726234bb9 gate21/episodes/16593.npz
bac1fd2e70abdd30485088953b4903573f29cec3628929ca4d03dc1ea2b54ed0 gate21/episodes/16719.npz
89c7004d93c7d2719db9902188d7f850e2ad1dcff2d72e2d2571f2dd19c655df gate21/episodes/17407.npz
82e787743a9adebd17d4bb551b087f76429843a8c39638da9e91870efa59c5e4 gate21/episodes/17430.npz
f70e5e80c9af8bc4efe5f766b5a95b96985cba207d28087ccc8355e89ea5fb6c gate21/episodes/17449.npz
b3822f2421f36f51501bc1190c3a2c28896a6365e5bbcba379396f4279dad6e9 gate21/episodes/17701.npz
35420fe4280e3ef531b95387a34b4cdcdeb4a6de061b9b4af0cf01a2838655d8 gate21/episodes/17756.npz
cbcd64f773ebd56031229ceea1e4cf270b68ab661c95a1d46e9e5e1a6a18496b gate21/episodes/17783.npz
4715949cd8d236f56bf0c3deff2e29fc7aef6564135fe845980bfc6d407be9bb gate21/episodes/17805.npz
5a0078f63e02b498bb978d5ac1eec7e16f5927a726b7986d12123074c83d049e gate21/episodes/17884.npz
58715b0a960f0b959d5092ae8e20811a916436ec39d5479c2269fe9f6c2e4218 gate21/episodes/17902.npz
e159d7048b908a84f324382843ddc06931a4098d1282852dc5896f72af0fae0b gate21/episodes/17916.npz
ddb4a01fd8157971d37c93da03eba65ac34af00133011520a5617cea15bd3474 gate21/episodes/17929.npz
5450c68dcf3ffff0343b8598db87c8f98195154b149cefd540766affd3ddbd99 gate21/episodes/1795.npz
9c8010c64be5081eed5e708e680445b6308cea6b56ac60694a80dc812b087b59 gate21/episodes/18273.npz
8f0c4ad244b737967cf2ac67acfa18b8531b01a5bb6eb48c318d883ca8bfbb77 gate21/episodes/18428.npz
d0d75d316ee1228a261da5fe5f185987ee4780c3ee112d1ca9ec0c8052c4ec6e gate21/episodes/2676.npz
9ff3bf1a2bdb254a8b089c9c8b4f00e00903067a1b4c39cf9e779befe26f3ed6 gate21/episodes/2679.npz
8fb8439e865e4dad67fd7ef086be2529a564d76a83a6609920245bc41f58b992 gate21/episodes/2907.npz
3c12f3bb89045c76b52b4ee7468ebec02ab614bb51d7ad8e03b8b90b9fc1207b gate21/episodes/3082.npz
bdee966379c20a7807420c89d62eb69c81de114b721a342a5c1c4a12e17ba143 gate21/episodes/3145.npz
cf2d66bd55db1ae04bfd6cadac73e93f96f91be1031fb875cb27a969bcbc93d7 gate21/episodes/3622.npz
cd5b6f526d56e712eb6f29bda257effa8a97cfab13c1de6e691a7067c00612e2 gate21/episodes/3663.npz
a39445a5879016e092bf9b4704c6177914adc0763cdd79447a82eca6b4ae4e6e gate21/episodes/4034.npz
b1273ee8ede5cdaab2a2791460e4fe144025fad2ef5d80522afb796f3c70678f gate21/episodes/4044.npz
9a2eae04b8cae2a15433c6591df57fbce5af7f90d1cd5de701cbf428321bd56a gate21/episodes/4483.npz
1f47745befd4810dde9d622c86d3992afd7747747c084d756a882e229200d468 gate21/episodes/45.npz
4bcfeea60224bea2f31f355e28c7380c784cc8dfbd68cd97a80e334825064d07 gate21/episodes/4671.npz
7c9f775d6d5fdee152d8dd8618408e077a956b3c9ca1ef5e334b64a0cd44496d gate21/episodes/4691.npz
088f1c9d2c73c39d447145dada908594349a4821099c321f9ce6b45970ce8b69 gate21/episodes/5277.npz
57206586bcec0cc1bbcbcdaae06f6004a721e813b93ad13d22c26c12ab0a16ca gate21/episodes/553.npz
eaadd064bac8cd7d3d8eda083119cd7499ce70f3cc492e636d95d5dae86d51b1 gate21/episodes/562.npz
48535e6fd6beaaf6d1e01a4f2e09ae519807d03c986575772f62768704b62ebc gate21/episodes/5760.npz
18dc910c46c645656baa5e504f3ddb9385021cbe278760725f4aae7fac544c89 gate21/episodes/585.npz
efafb650c04882e305a9045cd88ef8f96a4a2cba75892574246f06f8bf37d042 gate21/episodes/5928.npz
da5d919011ad67b7a808a7c6d0e1731b3200bb36396b51fc99e5c8850f309e04 gate21/episodes/5963.npz
10d2659b3b584f31c2ae038121e4c11fb44eeeb159ae67ee7d4e01dc9183039c gate21/episodes/621.npz
2200a7117d7f05b433f557d1852c6fd01a1eff59336e758f81d9c5c14bb462f7 gate21/episodes/6257.npz
a28f33436993e1a73e8c64353032b7f200b53cb09a66e6730683bb67140ff169 gate21/episodes/6259.npz
a9a6c4e81d929075fa4fe755797ae5485be2d4f032c3d55b39f166ac78e21a28 gate21/episodes/6271.npz
07a8ec4a320ed8139603d5ac17f977bf224a88ae3b090710bdbac77f4fb280a3 gate21/episodes/6338.npz
bde0f4a691278e50b4d267421e9c5597839adffbfe9ba4847efcd321db3aab12 gate21/episodes/6837.npz
334c4b3b3ab69ccbeafdc47d19f3c473c5a887e4e5c45d756bafcf8f5f12218d gate21/episodes/6845.npz
abb8bb1d9654e5a5e1d9074bfdede48ebef1a22cc7e73445e0074a06b2acd360 gate21/episodes/6899.npz
8634d9a38db6e2d56f6c2cf7b7107e1ea65ff8eab8a66e1bafedb2dd839a1496 gate21/episodes/7159.npz
98576579ca9bd80ddc6f7a3d1b23e456ce21034608dfc225d6b8cff1c4fcbc45 gate21/episodes/7254.npz
d2dce157b90854ae0ce0f65aa5dd4cd617739d70d8e51c480d2841ec6f758ac1 gate21/episodes/7296.npz
a4fcb09b4a539a7e08a1e37cf6e2e6a7a5b3253a08e1fbe12f663a52b42d887b gate21/episodes/7383.npz
32e4db7c830853278014f71805991b5ce5b286f2815ac90ae55aec8b4b066356 gate21/episodes/7505.npz
3b05ae596db46c940a5573871ec1b9d3dc3cbe5ec35312a95480b7eb7390e399 gate21/episodes/753.npz
f2df16f6e509c48b15e66fc26e1c4bda965bc81597d8288381d9de628a52689d gate21/episodes/7741.npz
4b87448e5f206b5eec8c37862d18ed48e2a31cff5eef8b968d0ea303bd0e2644 gate21/episodes/7892.npz
68cbd83a859fcdc294a18c5f84e61c7cd28aca9157ddd6dd4131c5db71fe8bc0 gate21/episodes/8102.npz
1c490b826917dd5e108665c287f6aba0ad495a3b15f141d98b99994915cc95ee gate21/episodes/8188.npz
de7f64c9039056de1636775c3d3b20fe95a86f6da0019792f565a4d9285ff0d5 gate21/episodes/8510.npz
28b0c51db8bfa12d09f0b2008b0f5f369535898b478d0b64342b6064753783e6 gate21/episodes/8539.npz
d8970d6ec55003dbf0a2742ba687721b7f432b2e58b54a45d5b253f34df0575f gate21/episodes/876.npz
48c038b6a6e34d68e818e6865e246a3c739d03524194dce1a5cc6760ac10c878 gate21/episodes/908.npz
b9cdce46c456331f94e41489beee13ed2efce0a767cc45c4f39dd80ea42da9bb gate21/episodes/9130.npz
43978284a112f049a7e57911d948542f5ff025797170672067ea97f9526f83a9 gate21/episodes/9154.npz
edb31a6e78a422d2e5365ba89fdc73d72f2f918fb42c5fd16166977d5423f3f6 gate21/episodes/9531.npz
b2dbab65143eb4de767f637b2ca94476e88ab8cd3c7dc52647617abbd950782e gate21/episodes/9643.npz
ea4b898a51d23f9feec7d481e4cafd85d263817fd5e93e1562a2499b94003279 gate21/episodes/9755.npz
c05eaa35adfa0c61f9273dd202aba5540190cb95ed15899c08654f78ca1f7c09 gate21/episodes/9816.npz
b1aa73957c3a5ee4e2c92aeca9ba5241d0f79c4c7c58a91d6aa6fc7ef654a4b6 gate21/episodes/9929.npz
"""
WALL_LOW, WALL_HIGH, WALL_RADIUS, AGENT_RADIUS = 5, 506, 2, 15
BIAS_PMF = np.array([[1/2, 1/3, 1/6], [1/6, 1/3, 1/2]])
DURATIONS = np.array([5, 10, 15], dtype=np.uint8)
# Independently derived PCG64 XSL-RR vectors for NumPy 2.2.6.
# Each fixture stores the uint32 reset, the first 12 duration indices and the first two 53-bit uniforms.
RNG_FIXTURES = {
    0: (3411777015, "120120001221", (6960552759724439, 7789797372389419)),
    1: (1480188806, "221212100022", (8242331962798294, 3035704868793635)),
    100: (200649165, "012012002212", (6231833298416277, 5076872940595735)),
    101: (3165054526, "112122221200", (8940852406306967, 3050983630027911)),
    102: (4189492662, "112011111221", (3981278918606644, 8045139760294858)),
    103: (1782247606, "200220121212", (7688750686395618, 8472875107084509)),
}
FRAMES, WIDTH, STRIDE, CHUNK, BATCH = 134, 192, 5, 10, 32
COMMANDS = FRAMES - 1
MASTER_SEED = 27027
MIN_FREE = 10 * 1024**3
PHYS_ATOL, LATENT_ATOL = 1e-8, 1e-5
FLOORS = np.array([5.3, 2.7, 3.9])
ARMS = ("nominal", "stoch")
PHYSICAL_FIELDS = (
    "agent_x", "agent_y", "block_x", "block_y", "block_angle_wrapped",
    "agent_vx", "agent_vy", "block_vx", "block_vy", "block_angle",
    "block_angular_velocity", "agent_angle", "agent_angular_velocity",
)
COUNT_FIELDS = ("actual_substeps", "all_contact_points", "block_contact_points", "success",
                "block_wall_points", "public_n_contacts")
POOL_SCHEMA = {
    "z": ((FRAMES, WIDTH), "float16"), "action_scaled": ((FRAMES, 2), "float32"),
    "state": ((FRAMES, 7), "float32"), "episode": ((FRAMES,), "int32"),
    "step": ((FRAMES,), "int32"),
}
TRACE_SCHEMA = {
    "actions": ((COMMANDS, 2), "float32"),
    "episode_id": ((), "int32"), "reset_seed": ((), "uint32"),
    **{
        f"{arm}_{key}": (shape, dtype)
        for arm in ARMS
        for key, (shape, dtype) in {
            "requested": ((COMMANDS,), "uint8"),
            "counts": ((COMMANDS, len(COUNT_FIELDS)), "int32"),
            "elapsed": ((COMMANDS,), "float64"),
            "physical": ((FRAMES, len(PHYSICAL_FIELDS)), "float64"),
            "rgb_sha256": ((FRAMES,), "S64"),
            "goal_state": ((7,), "float64"), "goal_pose": ((3,), "float64"),
            "geometry": ((FRAMES, 3), "float64"),
            "z_q95": ((FRAMES, WIDTH), "float16"), "jpeg_shift": ((FRAMES,), "float32"),
        }.items()
    },
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_local(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rng(episode_id, stream):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([MASTER_SEED, episode_id, stream])))


def reset_seed(episode_id):
    return int(rng(episode_id, 0).integers(0, 2**32, dtype=np.uint32))


def sample_durations(episode_id):
    return rng(episode_id, 2).choice(DURATIONS, COMMANDS)


def duration_bias(episode_id, length, persistent):
    draws = rng(episode_id, 3).integers(0, 2, size=1 if persistent else (length + STRIDE - 1) // STRIDE)
    regime = np.full(length, draws[0]) if persistent else np.repeat(draws, STRIDE)[:length]
    draws = rng(episode_id, 2).random(length)
    index = (draws[:, None] >= BIAS_PMF[regime].cumsum(axis=1)[:, :2]).sum(axis=1)
    return DURATIONS[index], regime


def make_cohort(smoke):
    first, sizes = (0, (5, 0, 5)) if smoke else (100, (50, 10, 40))
    episodes = []
    for split, size in zip(("train", "val", "test"), sizes):
        for _ in range(size):
            index = len(episodes)
            episode_id = first + index
            episodes.append({
                "id": episode_id, "row": FRAMES * index, "length": FRAMES,
                "split": split, "reset_seed": reset_seed(episode_id),
                "policy": "broad" if episode_id % 5 == 0 else "contact_biased",
            })
    require(len({e["reset_seed"] for e in episodes}) == len(episodes), "Duplicate reset seed")
    return episodes


def disk_guard(path, reserve=0):
    free = shutil.disk_usage(path).free
    require(free - reserve >= MIN_FREE, f"10 GiB disk floor at {path}. Free {free}, reserve {reserve}")
    return free


def atomic_write(path, write):
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    folder = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def write_json(path, data):
    payload = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    atomic_write(path, lambda stream: stream.write(payload))


def write_npz(path, arrays):
    atomic_write(path, lambda stream: np.savez(stream, **arrays))


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data.items())


def validate_arrays(path, arrays, schema, episodes, *, flatten):
    require(arrays.keys() == schema.keys(), f"Unexpected NPZ fields in {path}")
    for key, (trailing, dtype) in schema.items():
        shape = (len(episodes) * trailing[0], *trailing[1:]) if flatten else (len(episodes), *trailing)
        values = arrays[key]
        require(values.shape == shape and values.dtype == np.dtype(dtype), f"Bad {path}:{key} schema")
        if values.dtype.kind == "f":
            require(np.isfinite(values).all(), f"Nonfinite {path}:{key}")


def versions():
    names = (
        "stable-worldmodel", "torch", "torchvision", "transformers", "einops",
        "numpy", "gymnasium", "pygame", "pymunk", "shapely", "opencv-python-headless", "pillow",
    )
    swm = importlib.metadata.distribution("stable-worldmodel")
    source = json.loads(swm.read_text("direct_url.json") or "{}")
    require(source.get("url") == SWM_ARCHIVE, "Install stable-worldmodel from the pinned Job 2 archive")
    archive = source.get("archive_info", {}).get("hashes", {}).get("sha256")
    require(re.fullmatch(r"[0-9a-f]{64}", archive or ""), "Missing SWM archive SHA-256")
    installed_env = Path(swm.locate_file("stable_worldmodel/envs/pusht/env.py"))
    env_hash = digest(installed_env)
    require(env_hash == "6b71f441a72ae94e631fc80c756717e8c5b229b964a9b197e2962675fae6f864",
            f"Pinned PushT source mismatch: {installed_env}")
    packages = {name: importlib.metadata.version(name) for name in names}
    require(packages["torch"] == "2.8.0+cu126" and packages["torchvision"] == "0.23.0+cu126"
            and torch.version.cuda == "12.6", "Expected the exact Job 2 cu126 builds")
    require(packages["numpy"] == "2.2.6" and packages["pillow"] == "13.0.0",
            "Expected NumPy 2.2.6 and Pillow 13.0.0")
    return packages, {"archive_sha256": archive, "installed_pusht_sha256": env_hash,
                      "installed_record_sha256": hashlib.sha256(swm.read_text("RECORD").encode()).hexdigest()}



def jpeg_q95(rgb):
    from PIL import Image, JpegImagePlugin

    result = np.empty_like(rgb)
    for i, frame in enumerate(rgb):
        with BytesIO() as stream:
            Image.fromarray(frame).save(stream, format="JPEG", quality=95, subsampling=2)
            stream.seek(0)
            with Image.open(stream) as image:
                require(JpegImagePlugin.get_sampling(image) == 2, "Expected JPEG 4:2:0")
                result[i] = np.asarray(image.convert("RGB"))
    return result


class Encoder:
    def __init__(self):
        self.model, self.metadata = load_local("codex_gate20").load_model()
        self.model.to("cuda")
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
        self.buffers = [
            (tensor, tensor.clone())
            for module in self.model.modules() if isinstance(module, torch.nn.BatchNorm1d)
            for tensor in (module.running_mean, module.running_var, module.num_batches_tracked)
        ]

    @torch.inference_mode()
    def __call__(self, rgb, *, padded=True):
        require(rgb.dtype == np.uint8 and rgb.shape[1:] == (224, 224, 3), "Expected native 224px RGB")
        encoded = np.empty((len(rgb), WIDTH), dtype=np.float32)
        for start in range(0, len(rgb), BATCH):
            frames = rgb[start:start + BATCH]
            count = len(frames)
            if padded and count < BATCH:
                frames = np.concatenate((frames, np.repeat(frames[-1:], BATCH - count, axis=0)))
            tensor = torch.from_numpy(frames).to("cuda").permute(0, 3, 1, 2)
            tensor = (tensor / 255 - self.mean) / self.std
            latent = self.model.encode({"pixels": tensor[:, None]})["emb"][:, 0]
            require(latent.shape == (len(frames), WIDTH), "Bad LeWM latent shape")
            encoded[start:start + count] = latent[:count].cpu().numpy()
        require(np.isfinite(encoded).all(), "Nonfinite FP32 latent")
        return encoded

    def check_frozen(self):
        require(not any(m.training for m in self.model.modules()), "LeWM left eval mode")
        require(not any(p.requires_grad for p in self.model.parameters()), "LeWM graph is trainable")
        require(bool(self.buffers) and all(torch.equal(a, b) for a, b in self.buffers), "BatchNorm drift")
        return len(self.buffers)


def make_env():
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401 (registers the pinned Gymnasium environment)

    return gym.make(
        "swm/PushT-v1", resolution=224, relative=True, render_mode="rgb_array",
        render_action=False, with_target=True, disable_env_checker=True,
    ).unwrapped


def physical(env):
    return np.array([
        *env._get_obs(), *env.block.velocity, env.block.angle, env.block.angular_velocity,
        env.agent.angle, env.agent.angular_velocity,
    ], dtype=np.float64)


def frame_hash(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest().encode("ascii")


_circle = np.arange(64) * (2 * np.pi / 64)
UNIT_DISK = np.column_stack((np.cos(_circle), np.sin(_circle)))
VIEWPORT = np.array([[0, 0], [512, 0], [512, 512], [0, 512]], dtype=np.float32)


class Simulator:
    def __init__(self):
        self.env = make_env()
        require(self.env.dt == 0.01 and self.env.control_hz == 10 and self.env.action_scale == 100
                and (self.env.k_p, self.env.k_v) == (100, 20), "Unexpected PushT controller constants")
        self.block_points = self.wall_points = self.substep = 0
        self.events = None
        self.min_separation = None
        self.native_contact = self.env._handle_collision
        self.env._handle_collision = self.contact

    def contact(self, arbiter, space, data):
        self.native_contact(arbiter, space, data)
        pair = sorted(self.shape_ids[shape] for shape in arbiter.shapes) if self.events is not None else None
        a, b = (shape.body for shape in arbiter.shapes)
        points = len(arbiter.contact_point_set.points)
        if {a, b} == {self.env.agent, self.env.block}:
            self.block_points += points
        if {a, b} == {self.env.space.static_body, self.env.block}:
            self.wall_points += points
        if pair is not None:
            self.events.append([self.substep, *pair, points])

    def reset(self, seed, options=None):
        self.events = self.min_separation = None  # Reset steps precede shape registration.
        self.env.reset(seed=seed, options=options)
        env = self.env
        walls = sorted((shape for shape in env.space.shapes if shape.body is env.space.static_body),
                       key=lambda shape: (tuple(shape.a), tuple(shape.b)))
        require({frozenset((tuple(shape.a), tuple(shape.b))) for shape in walls} == {
            frozenset(((5, 5), (5, 506))), frozenset(((5, 5), (506, 5))),
            frozenset(((506, 5), (506, 506))), frozenset(((5, 506), (506, 506))),
        } and all(shape.radius == WALL_RADIUS for shape in walls), "Unexpected pinned wall geometry")
        self.agent_shape, = env.agent.shapes
        require(self.agent_shape.radius == AGENT_RADIUS, "Unexpected PushT agent radius")
        self.block_shapes = sorted(env.block.shapes, key=lambda shape: tuple(map(tuple, shape.get_vertices())))
        self.shape_ids = {self.agent_shape: "agent"}
        self.shape_ids.update((shape, f"block_{i}") for i, shape in enumerate(self.block_shapes))
        self.shape_ids.update((shape, f"wall_{i}") for i, shape in enumerate(walls))

    def separation(self):
        # Query each polygon at the agent center and subtract the disk radius.
        return min(shape.point_query(self.env.agent.position).distance
                   for shape in self.block_shapes) - AGENT_RADIUS

    def geometry(self):
        import cv2

        xy = np.asarray(self.env.agent.position)
        # A fixed 64-vertex disk approximation is used only for visible area.
        polygons = [np.asarray([self.env.block.local_to_world(v) for v in shape.get_vertices()])
                    for shape in self.block_shapes]
        all_shapes = [xy + AGENT_RADIUS * UNIT_DISK, *polygons]
        total, visible = [], []
        for vertices in all_shapes:
            vertices = vertices.astype(np.float32)
            area = cv2.contourArea(vertices)
            inside = area if np.all((vertices >= 0) & (vertices <= 512)) else (
                cv2.intersectConvexConvex(vertices, VIEWPORT)[0])
            total.append(area)
            visible.append(min(area, max(0.0, inside)))
        return visible[0] / total[0], sum(visible[1:]) / sum(total[1:]), self.separation()

    def step(self, action, duration):
        env, calls, elapsed = self.env, 0, 0.0
        space = env.space
        native_step = space.step

        def counted_step(dt):
            nonlocal calls, elapsed
            self.substep = calls
            native_step(dt)
            if self.min_separation is not None:
                self.min_separation = min(self.min_separation, self.separation())
            calls += 1
            elapsed += dt

        self.block_points = self.wall_points = 0
        space.step = counted_step
        if duration != 10:
            # Upstream uses int(1 / (dt * control_hz)). Land inside the integer bin.
            # dt, gains, relative-target computation and native integrator stay fixed.
            env.control_hz = 1 / (env.dt * (int(duration) + 0.5))
        try:
            _, _, success, truncated, info = env.step(action)
        finally:
            env.control_hz = 10
            del space.step
        require(not truncated and calls == duration and abs(elapsed - 0.01 * calls) <= 1e-12,
                f"Duration audit failed. Scheduled {duration}, counted {calls}, elapsed {elapsed}")
        counts = (calls, env.n_contact_points, self.block_points, int(success),
                  self.wall_points, info["n_contacts"])
        return counts, elapsed


def policy_actions(sim, ep):
    policy = rng(ep["id"], 1)
    for _ in range(COMMANDS):
        agent = np.asarray(sim.env.agent.position)
        target = agent + 100.0 * policy.uniform(-1, 1, size=2)
        if ep["policy"] == "contact_biased":
            block = np.asarray(sim.env.block.position)
            target = np.clip(target, block - 30, block + 30)
        target = np.clip(target, 65, 447)
        yield np.clip((target - agent) / 100, -1, 1).astype(np.float32)


def rollout(sim, seed, actions, duration, *, render=True, events=None):
    sim.reset(seed)
    rgb = np.empty((FRAMES, 224, 224, 3), dtype=np.uint8) if render else None
    result = {
        "actions": np.empty((COMMANDS, 2), dtype=np.float32),
        "requested": duration,
        "counts": np.empty((COMMANDS, len(COUNT_FIELDS)), dtype=np.int32),
        "elapsed": np.empty(COMMANDS, dtype=np.float64),
        "physical": np.empty((FRAMES, len(PHYSICAL_FIELDS)), dtype=np.float64),
        "rgb_sha256": np.zeros(FRAMES, dtype="S64"),
        "goal_state": np.asarray(sim.env.goal_state).copy(),
        "goal_pose": np.asarray(sim.env.goal_pose).copy(),
        "geometry": np.zeros((FRAMES, 3), dtype=np.float64),
    }

    def observe(row):
        result["physical"][row] = physical(sim.env)
        if rgb is not None:
            result["geometry"][row] = sim.geometry()
            image = sim.env.render()
            require(image.shape == (224, 224, 3) and image.dtype == np.uint8, "Bad PushT RGB render")
            rgb[row] = image
            result["rgb_sha256"][row] = frame_hash(image)

    observe(0)
    for t, (action, steps) in enumerate(zip(actions, duration, strict=True)):
        result["actions"][t] = action
        if events is not None:
            sim.events = []
        result["counts"][t], result["elapsed"][t] = sim.step(action, steps)
        if events is not None and sim.events:
            events.append({"command": t, "contacts": sim.events})
        observe(t + 1)
    return result, rgb


def geometric_free(a, b):
    free = np.ones(a.shape[:-1], dtype=bool)
    for state in (a, b):
        agent, block = state[..., :2], state[..., 2:4]
        free &= np.linalg.norm(agent - block, axis=-1) > 100
        # Signed interior clearance from the agent disk to the wall's inner surface.
        wall = np.minimum(agent - WALL_LOW, WALL_HIGH - agent) - WALL_RADIUS - AGENT_RADIUS
        free &= wall.min(axis=-1) > 25
    return free


def pool_rows(ep, record, encoded, scaler):
    # Each row carries the outgoing command. The last observation has no command.
    actions = np.vstack((record["actions"], np.zeros((1, 2), dtype=np.float32)))
    mean, scale = scaler
    return {
        "z": encoded.astype(np.float16),
        "action_scaled": ((actions - mean) / scale).astype(np.float32),
        "state": record["physical"][:, :7].astype(np.float32),
        "episode": np.full(FRAMES, ep["id"], dtype=np.int32),
        "step": np.arange(FRAMES, dtype=np.int32),
    }


def chunk_paths(out, index):
    name = f"chunk_{index:03d}.npz"
    return out / "trace" / f"trace_{index:03d}.npz", out / "nominal" / name, out / "pool" / name


def checked_chunk(paths, arrays, batch, scaler):
    trace = arrays[0]
    validate_arrays(paths[0], trace, TRACE_SCHEMA, batch, flatten=False)
    require(np.array_equal(trace["episode_id"], [e["id"] for e in batch])
            and np.array_equal(trace["reset_seed"], [e["reset_seed"] for e in batch]),
            f"Invalid trace identities in {paths[0]}")
    require((np.abs(trace["actions"]) <= 1).all(), f"Out-of-range tape in {paths[0]}")
    for field in ("rgb_sha256", "goal_state", "goal_pose", "physical"):
        a, b = (trace[f"{arm}_{field}"] for arm in ARMS)
        if field in ("rgb_sha256", "physical"):
            a, b = a[:, 0], b[:, 0]
        equal = np.allclose(a, b, atol=PHYS_ATOL, rtol=0) if field == "physical" else np.array_equal(a, b)
        require(equal, f"Paired reset {field} mismatch in {paths[0]}")
    for arm, path, pool in zip(ARMS, paths[1:], arrays[1:], strict=True):
        validate_arrays(path, pool, POOL_SCHEMA, batch, flatten=True)
        require(np.array_equal(pool["episode"], np.repeat([e["id"] for e in batch], FRAMES))
                and np.array_equal(pool["step"], np.tile(np.arange(FRAMES), len(batch))),
                f"Misaligned rows in {path}")
        counts = trace[f"{arm}_counts"]
        requested, actual = trace[f"{arm}_requested"], counts[..., 0]
        require((counts >= 0).all() and (counts[..., 2] + counts[..., 4] <= counts[..., 1]).all()
                and (counts[..., 3] <= 1).all()
                and np.array_equal(counts[..., 5], (counts[..., 1] + actual - 1) // np.maximum(actual, 1)),
                f"Invalid contact or success counts in {paths[0]}:{arm}")
        require(all(re.fullmatch(rb"[0-9a-f]{64}", value) for value in trace[f"{arm}_rgb_sha256"].ravel()),
                f"Invalid RGB digest in {paths[0]}:{arm}")
        visibility = trace[f"{arm}_geometry"][..., :2]
        require(((visibility >= 0) & (visibility <= 1)).all()
                and (trace[f"{arm}_jpeg_shift"] >= 0).all(), f"Invalid geometry or JPEG shift in {paths[0]}:{arm}")
        expected = (np.full_like(requested, 10) if arm == "nominal"
                    else np.stack([sample_durations(e["id"]) for e in batch]))
        require(np.array_equal(expected, requested) and np.array_equal(requested, actual)
                and np.max(np.abs(trace[f"{arm}_elapsed"] - 0.01 * actual)) <= 1e-12,
                f"Invalid duration trace in {path}")
        require(np.array_equal(pool["state"], trace[f"{arm}_physical"][..., :7]
                               .reshape(-1, 7).astype(np.float32)), f"Misaligned state in {path}")
        raw = np.pad(trace["actions"], ((0, 0), (0, 1), (0, 0))).reshape(-1, 2)
        require(np.array_equal(pool["action_scaled"], ((raw - scaler[0]) / scaler[1]).astype(np.float32)),
                f"Misaligned outgoing actions in {path}")


def hashes(paths):
    return {str(p.relative_to(OUT)): digest(p) for p in paths}


def read_commit(receipt, paths):
    saved = json.loads(receipt.read_text())
    for path in paths:
        require(path.is_file(), f"Missing committed object: {path}")
        require(saved["sha256"].get(str(path.relative_to(OUT))) == digest(path), f"Corrupted committed object: {path}")
    return saved


def commit_chunk_path(out, index):
    return out / "trace" / f"commit_{index:03d}.json"


def collect(sim, encode, out, episodes, scaler, jpeg):
    traces, resumed = {}, 0
    manifest_hash = digest(out / "pool/manifest.json")
    for offset in range(0, len(episodes), CHUNK):
        batch = episodes[offset:offset + CHUNK]
        index = offset // CHUNK
        paths = chunk_paths(out, index)
        receipt = commit_chunk_path(out, index)
        disk_guard(out, 20 * 1024**2)
        if receipt.is_file():
            saved = read_commit(receipt, paths)
            require(saved["manifest_sha256"] == manifest_hash, f"Wrong manifest in {receipt}")
            arrays = [read_npz(path) for path in paths]
            checked_chunk(paths, arrays, batch, scaler)
            resumed += 1
            logging.info("Validated saved chunk %03d through episode %d", index, batch[-1]["id"])
        else:
            metadata, nominal_rows, stochastic_rows = [], [], []
            for ep in batch:
                seed = ep["reset_seed"]
                nominal, rgb = rollout(sim, seed, policy_actions(sim, ep), np.full(COMMANDS, 10, np.uint8))
                nominal_rows.append(encode_episode(ep, nominal, rgb, encode, scaler, jpeg))
                del rgb
                actions = nominal.pop("actions")
                stochastic, rgb = rollout(sim, seed, actions, sample_durations(ep["id"]))
                stochastic_rows.append(encode_episode(ep, stochastic, rgb, encode, scaler, jpeg))
                del rgb
                stochastic.pop("actions")
                metadata.append({
                    "actions": actions, "episode_id": np.int32(ep["id"]), "reset_seed": np.uint32(seed),
                    **{f"nominal_{k}": v for k, v in nominal.items()},
                    **{f"stoch_{k}": v for k, v in stochastic.items()},
                })
                logging.info("Collected and encoded episode %d (%s)", ep["id"], ep["policy"])
            arrays = [
                {key: np.stack([item[key] for item in metadata]) for key in TRACE_SCHEMA},
                *[{key: np.concatenate([item[key] for item in rows]) for key in POOL_SCHEMA}
                  for rows in (nominal_rows, stochastic_rows)],
            ]
            checked_chunk(paths, arrays, batch, scaler)
            encode.check_frozen()
            disk_guard(out, 20 * 1024**2)
            for path, data in zip(paths, arrays, strict=True):
                write_npz(path, data)
            write_json(receipt, {"manifest_sha256": manifest_hash, "sha256": hashes(paths)})
            logging.info("Committed chunk %03d", index)
        for i, ep in enumerate(batch):
            traces[ep["id"]] = {key: value[i] for key, value in arrays[0].items()}
    return traces, resumed


def encode_episode(ep, record, rgb, encode, scaler, jpeg):
    raw = encode(rgb)
    q95 = encode(jpeg_q95(rgb)) if jpeg else np.zeros_like(raw)
    record["z_q95"] = q95.astype(np.float16)
    record["jpeg_shift"] = np.linalg.norm(raw - q95, axis=1) if jpeg else np.zeros(FRAMES, np.float32)
    return pool_rows(ep, record, raw, scaler)


def compare_rows(a, b, label, fields=None, atol=0, first=0):
    equal = np.abs(a - b) <= atol if atol else a == b
    if not np.all(equal):
        index = tuple(np.argwhere(~equal)[0])
        row = first + index[0] if index else first
        field = fields[index[-1]] if fields and len(index) > 1 else index[1:]
        raise RuntimeError(f"{label}: first mismatch at row {row}, field {field}, "
                           f"command {max(0, row - 1)}; observed {a[index]}, expected {b[index]}")


def known_rng_answers(episodes):
    # Independent raw-word decoding for NumPy 2.2.6's uint32 reset and bounded draws.
    for ep in episodes:
        eid = ep["id"]
        reset, first_tape, raw_uniforms = RNG_FIXTURES[eid]
        compare_rows(sample_durations(eid)[:len(first_tape)],
                     DURATIONS[np.array(list(first_tape), dtype=int)], f"Fixed duration fixture {eid}")
        require(ep["reset_seed"] == reset, f"Fixed reset fixture mismatch: {eid}")
        expected = np.asarray(raw_uniforms, dtype=np.float64) * (2.0 / 2**53) - 1
        compare_rows(rng(eid, 1).uniform(-1, 1, size=2), expected, f"Policy proposal fixture {eid}")
        raw = np.random.PCG64(np.random.SeedSequence([27027, eid, 0])).random_raw()
        require(int(raw) & 0xffffffff == ep["reset_seed"], f"Reset known-answer mismatch: {eid}")
        bitgen = np.random.PCG64(np.random.SeedSequence([27027, eid, 2]))
        durations = []
        while len(durations) < COMMANDS:
            raw = int(bitgen.random_raw())
            for word in (raw & 0xffffffff, raw >> 32):
                product = 3 * word
                if product & 0xffffffff:  # Lemire rejection threshold for a range of 3.
                    durations.append(5 * (1 + (product >> 32)))
        compare_rows(sample_durations(eid), np.array(durations[:COMMANDS]), f"Duration known answer {eid}")


def smoke_contact(sim):
    # A straight push into the top bar of the pinned T from a separate diagnostic reset.
    sim.reset(0, options={"state": [170, 271, 256, 256, 0, 0, 0]})
    observed = []
    for command in range(3):
        sim.events = []
        counts, _ = sim.step(np.array([1, 0], dtype=np.float32), 10)
        observed.append({"command": command, "counts": counts, "events": sim.events})
    require(any(row["counts"][2] > 0 for row in observed), "Known push did not produce an agent–block callback")
    return observed


def seed_replays(sim, encode, out, episodes, scaler, smoke, jpeg):
    intervals = []
    official = make_env()
    try:
        limit = 2 if smoke else 4
        batch = episodes[:CHUNK]
        paths = chunk_paths(out, 0)
        saved = read_commit(commit_chunk_path(out, 0), paths)
        require(saved["manifest_sha256"] == digest(out / "pool/manifest.json"), "Replay manifest mismatch")
        arrays = [read_npz(path) for path in paths]
        checked_chunk(paths, arrays, batch, scaler)
        trace_batch = arrays[0]
        known_rng_answers(batch[:limit])
        if smoke:
            for name in ("actions", "stoch_counts"):
                corrupted = {**trace_batch, name: trace_batch[name].copy()}
                if name == "actions":
                    corrupted[name][0, 0, 0] = -1 if corrupted[name][0, 0, 0] > 0 else 1
                else:
                    corrupted[name][0, 0, 0] += 1
                try:
                    checked_chunk(paths, [corrupted, *arrays[1:]], batch, scaler)
                except RuntimeError:
                    pass
                else:
                    raise RuntimeError(f"Integrity checker accepted deliberately corrupted {name}")
        persisted = arrays[2]["z"].reshape(-1, FRAMES, WIDTH)
        for i, ep in enumerate(batch[:limit]):
            episode_id, seed = ep["id"], ep["reset_seed"]
            trace = {key: value[i] for key, value in trace_batch.items()}
            nominal, _ = rollout(sim, seed, policy_actions(sim, ep), np.full(COMMANDS, 10, np.uint8),
                                 render=False)
            requested = sample_durations(episode_id)
            compare_rows(nominal["actions"], trace["actions"], f"Nominal tape {episode_id}")
            compare_rows(requested, trace["stoch_requested"], f"Requested tape {episode_id}")
            events = []
            replay, rgb = rollout(sim, seed, trace["actions"], requested, events=events)
            for field in ("physical", "counts", "rgb_sha256", "goal_state", "goal_pose", "geometry", "elapsed"):
                compare_rows(replay[field], trace[f"stoch_{field}"], f"G-seed {episode_id}:{field}",
                             PHYSICAL_FIELDS if field == "physical" else COUNT_FIELDS if field == "counts" else None,
                             atol=PHYS_ATOL if field == "physical" else 0,
                             first=1 if field in ("counts", "elapsed") else 0)
            compare_rows(encode(rgb).astype(np.float16), persisted[i], f"Cached FP16 {episode_id}")
            if jpeg:
                compare_rows(encode(jpeg_q95(rgb)).astype(np.float16), trace["stoch_z_q95"],
                             f"Cached JPEG q95 FP16 {episode_id}")
            _, info = official.reset(seed=seed)
            for key in ("goal_state", "goal_pose"):
                require(np.array_equal(info[key], trace[f"nominal_{key}"]), f"Stock reset {key} {episode_id}")
            stock_error = 0.0
            for t in range(16):
                state = physical(official)
                stock_error = max(stock_error, float(np.max(np.abs(state - trace["nominal_physical"][t]))))
                compare_rows(state[None], trace["nominal_physical"][t:t + 1], f"Stock nominal {episode_id}",
                             PHYSICAL_FIELDS, atol=PHYS_ATOL, first=t)
                require(frame_hash(official.render()) == trace["nominal_rgb_sha256"][t],
                        f"Stock nominal RGB mismatch at {episode_id} row {t} after command {t - 1}")
                if t < 15:
                    _, _, success, truncated, info = official.step(trace["actions"][t])
                    row = trace["nominal_counts"][t]
                    require(not truncated and (official.n_contact_points, int(success), info["n_contacts"])
                            == (row[1], row[3], row[5]), f"Stock contact/success mismatch {episode_id}:{t}")
            intervals.append({
                "episode": episode_id, "frames_replayed": FRAMES, "stock_commands": 15,
                "max_physical_abs_error": float(np.max(np.abs(replay["physical"] - trace["stoch_physical"]))),
                "stock_max_physical_abs_error": stock_error, "contact_events": events,
            })
        return {"replays": intervals, "corruption_controls_rejected": smoke,
                "known_contact_push": smoke_contact(sim) if smoke else None}
    finally:
        official.close()


def restore_prefix(sim, ep, trace, t, *, context=False):
    sim.reset(ep["reset_seed"])
    rows = {t - 10, t - 5, t} if context else {t}
    for row in range(t + 1):
        if row in rows:
            compare_rows(physical(sim.env)[None], trace["nominal_physical"][row:row + 1],
                         f"Anchor {ep['id']}:{t}", PHYSICAL_FIELDS, atol=PHYS_ATOL, first=row)
            require(frame_hash(sim.env.render()) == trace["nominal_rgb_sha256"][row],
                    f"Anchor {ep['id']}:{t} RGB mismatch at row {row}, after command {row - 1}")
        if row < t:
            sim.step(trace["actions"][row], trace["nominal_requested"][row])


def run_block(sim, ep, trace, t, tape, *, control=False):
    restore_prefix(sim, ep, trace, t, context=control)
    states, counts, events = [], [], []
    sim.min_separation = sim.separation()
    for i, (action, steps) in enumerate(zip(trace["actions"][t:t + STRIDE], tape, strict=True)):
        if control:
            sim.events = []
        count, _ = sim.step(action, steps)
        if control and sim.events:
            events.append({"command": t + i, "contacts": sim.events})
        counts.append(count)
        states.append(physical(sim.env))
    return (sim.env.render(), np.stack(states), np.array(counts),
            (*sim.geometry()[:2], sim.min_separation), events)


def angle_wrap(radians):
    return (radians + np.pi) % (2 * np.pi) - np.pi


def repeated_block(sim, encode, ep, trace, t):
    tape = (10,) * STRIDE
    first, state, counts, _, events = run_block(sim, ep, trace, t, tape, control=True)
    second, replay_state, replay_counts, _, replay_events = run_block(sim, ep, trace, t, tape, control=True)
    end = t + STRIDE
    require(frame_hash(first) == trace["nominal_rgb_sha256"][end],
            f"Restored RGB endpoint disagrees with collection for {ep['id']}:{t}")
    compare_rows(state, trace["nominal_physical"][t + 1:end + 1], f"Nominal restore {ep['id']}:{t}",
                 PHYSICAL_FIELDS, atol=PHYS_ATOL, first=t + 1)
    compare_rows(counts, trace["nominal_counts"][t:end], f"Nominal restore {ep['id']}:{t}",
                 COUNT_FIELDS, first=t + 1)
    require(np.array_equal(first, second) and events == replay_events,
            f"G-seed branch RGB or ordered contacts mismatch for {ep['id']}:{t}")
    compare_rows(state, replay_state, f"Repeated branch {ep['id']}:{t}", PHYSICAL_FIELDS,
                 atol=PHYS_ATOL, first=t + 1)
    compare_rows(counts, replay_counts, f"Repeated branch {ep['id']}:{t}", COUNT_FIELDS, first=t + 1)
    tile = np.repeat(first[None], BATCH, axis=0)
    a, b, same = (encode(frames) for frames in (tile, np.repeat(second[None], BATCH, axis=0), tile))
    repeat_max = float(max(np.max(np.abs(a - b)), np.max(np.abs(a - same))))
    require(repeat_max <= LATENT_ATOL, f"G-seed FP32 branch mismatch for {ep['id']}:{t}")
    old_shapes = {}
    for size in (1, FRAMES % BATCH, 3**STRIDE % BATCH):
        legacy = encode(tile[:size], padded=False)
        old_shapes[str(size)] = float(np.linalg.norm(legacy - a[:size], axis=1).max())
    return first, a, {
        "repeated_physical_max_abs": float(np.max(np.abs(state - replay_state))),
        "repeated_latent_max_abs": repeat_max,
        "repeated_render_l2": float(np.linalg.norm(a - b, axis=1).max()),
        "reencoded_rgb_l2": float(np.linalg.norm(a - same, axis=1).max()),
        "identical_rgb_slot_l2": float(np.linalg.norm(a - a[0], axis=1).max()),
        "legacy_shape_l2": old_shapes, "ordered_all_10_contacts": events,
    }


def extremes_differ(rgb_a, rgb_b, state_a, state_b):
    delta = (state_a - state_b)[:5]
    delta[4] = angle_wrap(delta[4])
    return rgb_a != rgb_b and bool(np.max(np.abs(delta)) > 1e-3)


def select_anchors(episodes, traces):
    starts = np.arange(10, FRAMES - STRIDE)
    candidates = {"free": [], "contact": []}
    eligible = {"free": [], "contact": []}
    coverage = {
        f"{arm}_{policy}": {"windows": 0, "geometric_free": 0, "geometric_complement": 0,
                            "free": 0, "contact_near": 0, "confirmed_contact": 0}
        for arm in ARMS for policy in ("broad", "contact_biased")
    }
    for ep in episodes:
        if ep["split"] != "test":
            continue
        trace = traces[ep["id"]]
        for arm in ARMS:
            states = trace[f"{arm}_physical"]
            counts = trace[f"{arm}_counts"][:, 2]
            contact = np.lib.stride_tricks.sliding_window_view(counts, STRIDE)[starts].any(axis=1)
            geometry = geometric_free(states[starts], states[starts + STRIDE])
            free = geometry & ~contact
            row = coverage[f"{arm}_{ep['policy']}"]
            for k, value in (("windows", len(starts)), ("free", free.sum()),
                             ("geometric_free", geometry.sum()), ("geometric_complement", (~geometry).sum()),
                             ("contact_near", (~free).sum()), ("confirmed_contact", contact.sum())):
                row[k] += int(value)
            if arm == "nominal":
                for key, mask in (("contact", contact), ("free", free)):
                    if mask.any():
                        candidates[key].append((ep, int(starts[mask][0])))
                        eligible[key].append({"episode": ep["id"], "windows": int(mask.sum())})
    contact = candidates["contact"][:8]
    used = {ep["id"] for ep, _ in contact}
    free = [(ep, t) for ep, t in candidates["free"] if ep["id"] not in used][:8]
    return {"free": free, "contact": contact}, coverage, eligible


def rms_spread(values):
    displacement = values - values.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum(displacement**2, axis=1))))


def branch_spread(states, z):
    angles = states[:, 4]
    center = np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())
    return {
        "spread_l2": rms_spread(z.astype(np.float64)),
        "agent_xy_spread": rms_spread(states[:, :2]),
        "block_xy_spread": rms_spread(states[:, 2:4]),
        "block_angle_spread_deg": float(np.degrees(np.sqrt(np.mean(angle_wrap(angles - center)**2)))),
    }


def branches(sim, encode, out, ep, trace, t):
    directory = out / "branches"
    path = directory / f"episode_{ep['id']}_step_{t}.npz"
    receipt = path.with_suffix(".json")
    tapes = np.array(list(itertools.product(DURATIONS, repeat=STRIDE)), dtype=np.uint8)
    trace_path = chunk_paths(out, (ep["row"] // FRAMES) // CHUNK)[0]
    inputs = {"trace": digest(trace_path), "manifest": digest(out / "pool/manifest.json"),
              "encoder_weights": encode.metadata["sha256"], "episode": ep["id"], "step": t}
    if receipt.is_file():
        saved = read_commit(receipt, [path])
        require(saved["inputs"] == inputs, f"Branch input mismatch: {receipt}")
        logging.info("Validated saved branches %d:%d", ep["id"], t)
        return saved["metrics"]

    states = np.empty((len(tapes), len(PHYSICAL_FIELDS)))
    contacts = np.empty((len(tapes), len(COUNT_FIELDS)), dtype=np.int32)
    geometry = np.empty((len(tapes), 3))
    latents = np.empty((len(tapes), WIDTH), dtype=np.float32)
    q95 = np.empty_like(latents)
    rgb = np.empty((BATCH, 224, 224, 3), dtype=np.uint8)
    extreme_hashes = []
    first_rgb, all_ten, repeat = repeated_block(sim, encode, ep, trace, t)
    middle = len(tapes) // 2
    for first in range(0, len(tapes), BATCH):
        group = tapes[first:first + BATCH]
        for i, tape in enumerate(group):
            k = first + i
            frame, physics, counts, geometry[k], _ = run_block(sim, ep, trace, t, tape)
            rgb[i], states[k], contacts[k] = frame, physics[-1], counts.sum(axis=0)
            if k in (0, len(tapes) - 1):
                extreme_hashes.append(frame_hash(frame))
            if k == middle:
                require(np.array_equal(frame, first_rgb), f"All-10 enumeration RGB drift {ep['id']}:{t}")
        latents[first:first + len(group)] = encode(rgb[:len(group)])
        q95[first:first + len(group)] = encode(jpeg_q95(rgb[:len(group)]))
    slot_delta = latents[middle] - all_ten[middle % BATCH]
    require(np.max(np.abs(slot_delta)) <= LATENT_ATOL, f"All-10 encoding drift {ep['id']}:{t}")
    stored, stored_q95 = latents.astype(np.float16), q95.astype(np.float16)
    require(np.isfinite(stored).all() and np.isfinite(stored_q95).all(), f"Nonfinite branch FP16 {ep['id']}:{t}")
    rounding = float(np.sqrt(np.mean(np.sum((stored.astype(np.float64) - latents)**2, axis=1))))
    floor = max(0.001, rounding, repeat["repeated_render_l2"], repeat["reencoded_rgb_l2"],
                repeat["identical_rgb_slot_l2"], np.linalg.norm(slot_delta).item())
    raw = branch_spread(states, stored)
    shifts = np.linalg.norm(latents - q95, axis=1)
    fully_visible = (geometry[:, :2] >= 1 - 1e-6).all(axis=1)
    actual_contact = contacts[:, 2] > 0
    subsets = {}
    for name, mask in (("agent_block_solver_contact", actual_contact), ("no_agent_block_solver_contact", ~actual_contact),
                       ("fully_in_frame", fully_visible), ("partly_out_of_frame", ~fully_visible)):
        subsets[name] = {"branches": int(mask.sum()),
                         **(branch_spread(states[mask], stored[mask]) if mask.any() else {})}
    delta = states[-1, :5] - states[0, :5]
    delta[4] = np.degrees(angle_wrap(delta[4]))
    metrics = {
        **repeat, **raw, "episode": ep["id"], "step": t, "tapes": len(tapes), "rounding_rms_l2": rounding,
        "policy": ep["policy"], "anchor_pose": trace["nominal_physical"][t, :5].tolist(),
        "floor_l2": floor, "spread_over_floor": raw["spread_l2"] / floor,
        "all_10_enumeration_slot_l2": float(np.linalg.norm(slot_delta)),
        "extreme_latent_l2": float(np.linalg.norm(stored[0].astype(np.float64) - stored[-1])),
        "extreme_pose_delta_xyxy_deg": delta.tolist(),
        "extreme_rgb_and_pose_differ": extremes_differ(*extreme_hashes, states[0], states[-1]),
        "contact_fraction": float(np.mean(actual_contact)),
        "block_wall_contact_fraction": float(np.mean(contacts[:, 4] > 0)),
        "anchor_or_substep_overlap_fraction": float(np.mean(geometry[:, 2] < 0)),
        "min_agent_t_shape_separation_px": float(geometry[:, 2].min()),
        "branch_slices": subsets, "q95_spread_l2": rms_spread(stored_q95.astype(np.float64)),
        "raw_q95_shift_rms_l2": float(np.sqrt(np.mean(shifts**2))),
        "raw_q95_shift_p95_l2": float(np.percentile(shifts, 95)),
    }
    disk_guard(directory, 1024**2)
    write_npz(path, {
        "episode_id": np.int32(ep["id"]), "step": np.int32(t), "duration": tapes,
        "z": stored, "z_q95": stored_q95, "physical": states, "counts": contacts, "geometry": geometry,
    })
    write_json(receipt, {"inputs": inputs, "metrics": metrics, "sha256": hashes([path])})
    logging.info("Branches %d:%d spread %.4f, floor %.4f", ep["id"], t, raw["spread_l2"], floor)
    return metrics


def branch_gates(sim, encode, out, anchors, coverage, eligible, traces, seed_result, smoke, ep,
                 *, enumerate_branches):
    if smoke:
        t = 10
        trace = traces[ep["id"]]
        _, _, repeat = repeated_block(sim, encode, ep, trace, t)
        image_a, state_a, *_ = run_block(sim, ep, trace, t, (5,) * STRIDE, control=True)
        image_b, state_b, *_ = run_block(sim, ep, trace, t, (15,) * STRIDE, control=True)
        require(extremes_differ(frame_hash(image_a), frame_hash(image_b), state_a[-1], state_b[-1]),
                "G-seed smoke did not separate the all-5 and all-15 tapes")
        return {"G-seed": {"status": "PASS", **seed_result, "branch_control": repeat}}

    support = all(len(group) == 8 for group in anchors.values())
    data = {"free": [], "contact": []}
    # Pilot G-seed separation applies even to an observed, unfilled stratum.
    different = {}
    for kind, selected in anchors.items():
        different[kind] = 0
        for anchor, t in selected:
            trace = traces[anchor["id"]]
            first, state_a, *_ = run_block(sim, anchor, trace, t, (5,) * STRIDE, control=True)
            last, state_b, *_ = run_block(sim, anchor, trace, t, (15,) * STRIDE, control=True)
            different[kind] += extremes_differ(frame_hash(first), frame_hash(last), state_a[-1], state_b[-1])
    separated = all(different[kind] > 0 for kind, group in anchors.items() if group)
    if support and separated and enumerate_branches:
        data = {kind: [branches(sim, encode, out, anchor, traces[anchor["id"]], t)
                       for anchor, t in selected] for kind, selected in anchors.items()}

    def latent_signal(row):
        return row["spread_l2"] >= 0.05 and row["spread_over_floor"] >= 2

    def agent_signal(row):
        return latent_signal(row) and row["agent_xy_spread"] >= 2

    def block_signal(row):
        return latent_signal(row) and (row["block_xy_spread"] >= 2 or row["block_angle_spread_deg"] >= 3)

    agent = {key: sum(map(agent_signal, group)) for key, group in data.items()}
    block = sum(map(block_signal, data["contact"]))
    passed = all(n >= 4 for n in agent.values()) and block >= 4
    return {
        "G-seed": {"status": ("PASS" if support else "INCONCLUSIVE") if separated else "FAIL",
                   **seed_result, "different_extreme_pairs": different},
        "G-stoch": {"status": ("PASS" if passed else "FAIL") if data["free"] else (
                        "NOT_RUN" if support and separated else "INCONCLUSIVE"),
                    "coverage": coverage, "eligible": eligible, "anchors": data,
                    "selected": {kind: [{"episode": a["id"], "step": t, "policy": a["policy"],
                                         "pose": traces[a["id"]]["nominal_physical"][t, :5].tolist()}
                                        for a, t in selected] for kind, selected in anchors.items()},
                    "agent_signal": agent, "block_signal_contact_anchors": block,
                    "joint_contact_signal": sum(agent_signal(row) and block_signal(row) for row in data["contact"])},
    }


def free_flight_candidates(states, actions):
    from pymunk import Vec2d

    candidates = np.empty((len(DURATIONS), len(states), 2), dtype=np.float64)
    for i, (state, action) in enumerate(zip(states, actions, strict=True)):
        xy = Vec2d(*map(float, state[:2]))
        velocity = Vec2d(*map(float, state[5:7]))
        target = xy + action * 100
        for step in range(1, 16):
            acceleration = (target - xy) * 100 + (Vec2d(0, 0) - velocity) * 20
            updated = velocity + acceleration * 0.01
            # Match the native body getter/setter precision with the same vector primitives.
            velocity = Vec2d(float(updated.x), float(updated.y))
            xy += velocity * 0.01
            if step % 5 == 0:
                candidates[step // 5 - 1, i] = xy
    return candidates


def law_gate(traces, smoke):
    counted = np.stack([tr["stoch_counts"][:, 0] for tr in traces.values()])
    integrity = {}
    for arm in ARMS:
        actual = np.stack([tr[f"{arm}_counts"][:, 0] for tr in traces.values()])
        requested = np.stack([tr[f"{arm}_requested"] for tr in traces.values()])
        elapsed = np.stack([tr[f"{arm}_elapsed"] for tr in traces.values()])
        integrity[arm] = {"commands": int(actual.size),
                          "count_mismatches": int(np.count_nonzero(actual != requested)),
                          "max_elapsed_error_s": float(np.max(np.abs(elapsed - 0.01 * actual))),
                          "duration_counts": [int(np.sum(actual == value)) for value in DURATIONS]}
    if smoke:
        return {"status": "INTEGRITY_PASS", "counted_integrity": integrity}

    code = np.searchsorted(DURATIONS, counted)
    pooled = np.bincount(code.ravel(), minlength=3) / code.size
    position_codes = [code[:, i::STRIDE] for i in range(STRIDE)]
    position = np.stack([np.bincount(col.ravel(), minlength=3) / col.size for col in position_codes])
    adjacent = (3 * code[:, :-1] + code[:, 1:]).ravel()
    pair = (np.bincount(adjacent, minlength=9) / adjacent.size).reshape(3, 3)
    block = code[:, :COMMANDS // STRIDE * STRIDE].reshape(len(code), -1, STRIDE).sum(axis=-1).ravel()
    block_pmf = np.bincount(block, minlength=11) / block.size
    exact = np.ones(1)
    for _ in range(STRIDE):
        exact = np.convolve(exact, np.full(3, 1 / 3))
    hist_ok = (np.max(np.abs(pooled - 1 / 3)) <= 0.015
               and np.max(np.abs(position - 1 / 3)) <= 0.04
               and np.max(np.abs(pair - 1 / 9)) <= 0.02
               and np.max(np.abs(block_pmf - exact)) <= 0.03)

    before = np.concatenate([tr["stoch_physical"][:-1] for tr in traces.values()])
    after = np.concatenate([tr["stoch_physical"][1:] for tr in traces.values()])
    controls = np.concatenate([tr["actions"] for tr in traces.values()])
    geometry = geometric_free(before, after)
    no_contacts = np.concatenate([tr["stoch_counts"][:, 1] == 0 for tr in traces.values()])
    free = geometry & no_contacts
    candidates = free_flight_candidates(before[free], controls[free])
    separated = np.logical_and.reduce([
        np.linalg.norm(a - b, axis=1) >= 0.05 for a, b in itertools.combinations(candidates, 2)
    ])
    distance = np.linalg.norm(candidates[:, separated] - after[free, :2][separated], axis=2)
    support = int(separated.sum())
    true = counted.ravel()[free][separated]
    correct = DURATIONS[distance.argmin(axis=0)] == true
    residual = distance.min(axis=0)
    accuracy = float(correct.mean()) if support else None
    max_residual = float(residual.max()) if support else None
    ids = np.repeat(list(traces), COMMANDS)[free][separated]

    def stratify(values, categories):
        result = {}
        for key in categories:
            mask = values == key
            result[str(key)] = {"support": int(mask.sum()),
                                "correct": int(correct[mask].sum()),
                                "max_residual_px": float(residual[mask].max()) if mask.any() else None}
        return result

    policy = np.where(ids % 5 == 0, "broad", "contact_biased")
    centered = counted.astype(np.float64) - 10
    serial = {str(lag): float(np.mean(centered[:, :-lag] * centered[:, lag:]) / (50 / 3))
              for lag in (1, 2, 5, 10, 25, 50)}
    status = "FAIL"
    if hist_ok:
        if support < 200:
            status = "INCONCLUSIVE"
        elif accuracy >= 0.995 and max_residual <= 1e-5:
            status = "PASS"
    return {
        "status": status, "counted_integrity": integrity, "commands": int(code.size), "pooled": pooled.tolist(),
        "position": position.tolist(), "position_denominators": [int(col.size) for col in position_codes],
        "pair": pair.tolist(), "pair_count": int(adjacent.size), "block": block_pmf.tolist(),
        "exact_pooled": [1 / 3] * 3, "exact_position": [[1 / 3] * 3 for _ in range(STRIDE)],
        "exact_pair": [[1 / 9] * 3 for _ in DURATIONS], "exact_block": exact.tolist(),
        "block_substeps": list(range(25, 76, 5)), "block_ms": list(range(250, 751, 50)),
        "block_count": int(block.size), "histogram_checks_pass": bool(hist_ok),
        "unique_reset_seeds": len({int(row["reset_seed"]) for row in traces.values()}),
        "unique_duration_tapes": len({row.tobytes() for row in counted}),
        "duration_autocorrelation_about_registered_mean": serial,
        "exclusions": {"endpoint_geometry": int((~geometry).sum()),
                       "solver_contacts_among_geometric": int((geometry & ~no_contacts).sum()),
                       "candidate_separation": int(free.sum()) - support},
        "by_true_duration": stratify(true, DURATIONS),
        "by_policy": stratify(policy, ("broad", "contact_biased")),
        "by_episode": stratify(ids, traces),
        "inversion_eligible": support, "inversion_accuracy": accuracy, "max_inversion_residual_px": max_residual,
    }


def approximate_visibility(state):
    # Shared, conservative filter for both cohorts. The 122 px circle encloses the pinned T.
    agent, block = state[:, :2], state[:, 2:4]
    return ((agent >= AGENT_RADIUS) & (agent <= 512 - AGENT_RADIUS)).all(axis=1) & (
        (block >= 122) & (block <= 390)).all(axis=1)


@torch.inference_mode()
def teacher_errors(model, z, actions):
    starts = np.arange(10, FRAMES - STRIDE)
    results = []
    for start in np.array_split(starts, (len(starts) + BATCH - 1) // BATCH):
        context = start[:, None] + np.array([-10, -5, 0])
        zt = torch.as_tensor(z[context].astype(np.float32), device="cuda")
        act = actions[context[:, :, None] + np.arange(STRIDE)].reshape(-1, 3, 10)
        at = torch.as_tensor(act, device="cuda")
        target = torch.as_tensor(z[start + STRIDE].astype(np.float32), device="cuda")
        prediction = model.predict(zt, model.action_encoder(at))[:, -1]
        results.append(torch.stack(((prediction - target).square().sum(-1),
                                    (zt[:, -1] - target).square().sum(-1)), dim=1).cpu().numpy())
    return np.concatenate(results)


def render_gate(out, episodes, traces, encode, branch_rows):
    d7 = load_local("diag_lewm_tests")
    xtr, ytr, train_ids = d7.pool_arrays("train")
    xv, yv, val_ids = d7.pool_arrays("val")
    pool_files = sorted(d7.POOL.glob("chunk_*.npz"))
    require(len(pool_files) == 20 and len(xtr) + len(xv) == 267896 and len(np.unique(train_ids)) == 1900
            and len(np.unique(val_ids)) == 100, "D7 requires the complete 2,000-episode mirror pool")
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6

    def features(x):
        return torch.as_tensor((x.astype(np.float32, copy=False) - mu) / sd, device="cuda")

    def targets(s):
        return torch.as_tensor(np.concatenate(
            [s[:, :4] / 100.0, np.sin(s[:, 4:5]), np.cos(s[:, 4:5])], axis=1
        ).astype(np.float32), device="cuda")

    torch.manual_seed(27007)
    net = torch.nn.Sequential(
        torch.nn.Linear(WIDTH, 256), torch.nn.GELU(), torch.nn.Linear(256, 256),
        torch.nn.GELU(), torch.nn.Linear(256, 6),
    ).to("cuda")
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    x, y, xval, yval = features(xtr), targets(ytr), features(xv), targets(yv)
    del xtr, ytr, xv, yv
    best, best_state, best_epoch = float("inf"), None, None
    for epoch in range(1, 61):
        for ids in torch.randperm(len(x), device="cuda").split(512):
            loss = (net(x[ids]) - y[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = (net(xval) - yval).square().mean().item()
        if val < best:
            best, best_state, best_epoch = val, {k: t.clone() for k, t in net.state_dict().items()}, epoch
        if epoch % 10 == 0:
            logging.info("D7 mirror probe epoch %d/60, val MSE %.6g", epoch, val)
    require(best_state is not None, "D7 did not obtain a finite validation score")
    net.load_state_dict(best_state)
    net.eval()

    def decode(z):
        with torch.inference_mode():
            pred = net(features(z)).cpu().numpy()
        return np.column_stack((pred[:, :4] * 100, np.arctan2(pred[:, 4], pred[:, 5])))

    def errors(z, state, *, decoded=False):
        pose = z if decoded else decode(z)
        delta = pose[:, :4] - state[:, :4]
        angle = np.degrees(angle_wrap(pose[:, 4] - state[:, 4]))
        squared = np.column_stack((
            np.mean(delta[:, :2].astype(np.float64)**2, axis=1),
            np.mean(delta[:, 2:].astype(np.float64)**2, axis=1),
            angle.astype(np.float64)**2,
        ))
        return squared.sum(axis=0), len(squared)

    mirror, axes = [], {}
    slices = {}
    def record(group, z, state, masks):
        pred = decode(z)
        delta = pred[:, :4] - state[:, :4]
        axes.setdefault(group, []).append((np.square(delta.astype(np.float64)).sum(axis=0), len(delta)))
        for name, mask in masks.items():
            if mask.any():
                slices.setdefault(group, {}).setdefault(name, []).append(
                    errors(pred[mask], state[mask], decoded=True))
        return errors(pred, state, decoded=True)

    mirror_manifest = json.loads((MIRROR_SLICE / "manifest.json").read_text())
    pool_ids = set(train_ids.tolist()) | set(val_ids.tolist())
    for ep in mirror_manifest["episodes"]:
        if ep["split"] == "test":
            require(ep["id"] not in pool_ids, "D7 mirror test overlaps the probe fit pool")
            with np.load(MIRROR_SLICE / "episodes" / f"{ep['id']}.npz", allow_pickle=False) as data:
                start, stop = ep["crop"]
                rows = slice(start, stop)
                require(len(data["state"]) == ep["length"] and np.array_equal(data["step_idx"], np.arange(ep["length"]))
                        and (data["episode_idx"] == ep["id"]).all(), f"Unexpected mirror identity {ep['id']}")
                state = data["state"][rows]
                visible = approximate_visibility(state)
                mirror.append(record("mirror", data["z"][rows], state, {"fully_in_frame": visible}))
    require(len(mirror) == 32, "D7 requires all 32 Gate 21 test episodes")
    test_ids = {ep["id"] for ep in episodes if ep["split"] == "test"}
    new = {}
    prediction_stats = {}
    for arm in ("nominal", "pool"):
        cohort, recoded, shift = [], [], []
        for path in sorted((out / arm).glob("chunk_*.npz")):
            data = read_npz(path)
            for start in range(0, len(data["episode"]), FRAMES):
                episode = int(data["episode"][start])
                if episode in test_ids:
                    rows = slice(start, start + FRAMES)
                    trace = traces[episode]
                    prefix = "nominal" if arm == "nominal" else "stoch"
                    geo = trace[f"{prefix}_geometry"]
                    contact = np.r_[False, trace[f"{prefix}_counts"][:, 2] > 0]
                    state = data["state"][rows]
                    masks = {"fully_in_frame": approximate_visibility(state),
                             "fully_in_frame_geometric": (geo[:, :2] >= 1 - 1e-6).all(axis=1),
                             "confirmed_agent_block_contact": contact, "no_confirmed_agent_block_contact": ~contact}
                    cohort.append(record(arm, data["z"][rows], state, masks))
                    recoded.append(record(f"{arm}_q95", trace[f"{prefix}_z_q95"], state, masks))
                    shift.extend(trace[f"{prefix}_jpeg_shift"])
                    if arm == "nominal":
                        prediction_stats[episode] = teacher_errors(encode.model, data["z"][rows],
                                                                   data["action_scaled"][rows])
        require(len(cohort) == len(test_ids), f"Incomplete {arm} probe test cohort")
        new[arm] = cohort
        new[f"{arm}_q95"] = recoded
        axes[f"{arm}_raw_q95_shift"] = shift

    boot = np.random.Generator(np.random.PCG64(27008))

    def scores(cohort, bootstrap=False):
        sums, counts = map(np.asarray, zip(*cohort))
        point = np.sqrt(sums.sum(axis=0) / counts.sum())
        require(np.isfinite(point).all(), "Nonfinite pose errors")
        if bootstrap:
            indices = boot.integers(0, len(cohort), (2000, len(cohort)))
            return point, np.sqrt(sums[indices].sum(axis=1) / counts[indices].sum(axis=1)[:, None])
        return point

    mirror_rmse, mirror_boot = scores(mirror, True)
    nominal_rmse, nominal_boot = scores(new["nominal"], True)
    require((mirror_boot > 0).all(), "Undefined D7 bootstrap ratio")
    upper = np.percentile(nominal_boot / mirror_boot, 95, axis=0)
    caps = 1.25 * FLOORS
    if np.any(mirror_rmse > caps):
        status = "INCONCLUSIVE"
    elif np.any(nominal_rmse > caps):
        status = "FAIL"
    else:
        status = "PASS" if np.all(upper <= 1.25) else "INCONCLUSIVE"
    branch_probes = []
    for row in branch_rows:
        episode, t = row["episode"], row["step"]
        branch = read_npz(out / "branches" / f"episode_{episode}_step_{t}.npz")
        measures = {}
        for field in ("z", "z_q95"):
            decoded = decode(branch[field])
            squared, count = errors(decoded, branch["physical"], decoded=True)
            measures[field] = {"pose_rmse": np.sqrt(squared / count).tolist(),
                               "decoded_spread": branch_spread(decoded, branch[field])}
        predictor_rmse = float(np.sqrt(prediction_stats[episode][t - 10, 0]))
        measures.update(episode=episode, step=t, nominal_predictor_error_l2=predictor_rmse,
                        raw_q95_shift_rms_l2=row["raw_q95_shift_rms_l2"],
                        spread_over_raw_q95_shift=(row["spread_l2"] / row["raw_q95_shift_rms_l2"]
                                                  if row["raw_q95_shift_rms_l2"] else None),
                        spread_over_nominal_predictor_error=(row["spread_l2"] / predictor_rmse
                                                            if predictor_rmse else None))
        branch_probes.append(measures)
    forecast_rmse = np.sqrt(np.concatenate(list(prediction_stats.values())).mean(axis=0))
    return {
        "status": status, "coordinates": ["agent_xy_px", "block_xy_px", "angle_deg"],
        "mirror": mirror_rmse.tolist(), "nominal": nominal_rmse.tolist(),
        "stochastic_descriptive": scores(new["pool"]).tolist(), "caps": caps.tolist(),
        "q95_descriptive": {arm: scores(new[f"{arm}_q95"]).tolist() for arm in ("nominal", "pool")},
        "raw_q95_shift_l2": {arm: {"rms": float(np.sqrt(np.mean(np.square(axes[f"{arm}_raw_q95_shift"])))),
                                   "p95": float(np.percentile(axes[f"{arm}_raw_q95_shift"], 95))}
                              for arm in ("nominal", "pool")},
        "axis_rmse_xyxy": {name: scores(cohort).tolist() for name, cohort in axes.items()
                           if not name.endswith("_shift")},
        "descriptive_slices": {arm: {name: {"frames": sum(n for _, n in cohort),
                                             "rmse": scores(cohort).tolist()}
                                     for name, cohort in groups.items()} for arm, groups in slices.items()},
        "mirror_rmse_ci95": np.percentile(mirror_boot, [2.5, 97.5], axis=0).tolist(),
        "nominal_rmse_ci95": np.percentile(nominal_boot, [2.5, 97.5], axis=0).tolist(),
        "nominal_forecast": {"windows": sum(len(v) for v in prediction_stats.values()),
                             "teacher_forced_rmse_l2": float(forecast_rmse[0]),
                             "persistence_rmse_l2": float(forecast_rmse[1])},
        "branch_probes": branch_probes,
        "ratio": (nominal_rmse / mirror_rmse).tolist(), "upper95_ratio": upper.tolist(),
        "mirror_episodes": len(mirror), "new_episodes": len(test_ids),
        "mirror_frames": sum(row[1] for row in mirror), "new_frames": len(test_ids) * FRAMES,
        "best_epoch": best_epoch, "best_validation_mse": best,
    }


def collection_summary(episodes, traces):
    summary = {}
    for arm, policy in itertools.product(ARMS, ("broad", "contact_biased")):
        selected = [e for e in episodes if e["policy"] == policy]
        subset = [traces[e["id"]] for e in selected]
        states = np.stack([tr[f"{arm}_physical"] for tr in subset])
        counts = np.stack([tr[f"{arm}_counts"] for tr in subset])
        geometry = np.stack([tr[f"{arm}_geometry"] for tr in subset])
        actions = np.stack([tr["actions"] for tr in subset])
        target = states[:, :-1, :2] + 100 * actions
        excursion = np.maximum(np.maximum(65 - target, target - 447), 0)
        relative_block = np.abs(target - states[:, :-1, 2:4]).max(axis=-1)
        summary[f"{arm}_{policy}"] = {
            "episodes": len(subset), "commands_with_agent_block_solver_contact": int(np.sum(counts[..., 2] > 0)),
            "commands_with_block_wall_solver_contact": int(np.sum(counts[..., 4] > 0)),
            "episodes_with_command_endpoint_goal_state_success": int(np.sum(counts[..., 3].any(axis=1))),
            "command_endpoint_goal_state_successes": int(counts[..., 3].sum()),
            "goal_fields": [{"episode": e["id"], "overlay_goal_pose": tr[f"{arm}_goal_pose"].tolist(),
                             "scored_goal_state": tr[f"{arm}_goal_state"].tolist()}
                            for e, tr in zip(selected, subset, strict=True)],
            "target_outside_nominal_band_fraction": float((excursion > 0).any(axis=-1).mean()),
            "max_target_excursion_px_by_axis": excursion.max(axis=(0, 1)).tolist(),
            "applied_target_distance_to_block_max_axis_px": np.percentile(relative_block, [50, 95, 100]).tolist(),
            "applied_target_outside_block_square_fraction": float((relative_block > 30).mean()),
            "action_mean": actions.mean(axis=(0, 1), dtype=np.float64).tolist(),
            "action_sd": actions.std(axis=(0, 1), dtype=np.float64).tolist(),
            "action_saturation_fraction": (np.abs(actions) >= 1).mean(axis=(0, 1)).tolist(),
            "mean_in_frame_footprint_fraction": geometry[..., :2].mean(axis=(0, 1)).tolist(),
            "fraction_partly_out_of_frame": (geometry[..., :2] < 1 - 1e-6).mean(axis=(0, 1)).tolist(),
            "min_agent_t_shape_separation_px": float(geometry[..., 2].min()),
            "agent_center_out_of_view_rate": float(np.mean(
                ((states[..., :2] < 0) | (states[..., :2] >= 512)).any(axis=-1)
            )),
            "block_origin_out_of_view_rate": float(np.mean(
                ((states[..., 2:4] < 0) | (states[..., 2:4] >= 512)).any(axis=-1)
            )),
        }
    return summary


def energy_score(paths, observed):
    # An unbiased Monte Carlo estimate of the energy score for each marginal and the joint path.
    distance = np.linalg.norm(paths - observed, axis=-1)
    pairs = np.linalg.norm((paths[:, None] - paths[None, :]), axis=-1)
    n = len(paths)
    marginal = distance.mean(axis=0) - pairs.sum(axis=(0, 1)) / (2 * n * (n - 1))
    joint = np.linalg.norm(distance, axis=1).mean() - np.linalg.norm(pairs, axis=2).sum() / (2 * n * (n - 1))
    return np.r_[joint, marginal]


def bias_rollout(sim, encode, ep, trace, history, future, t, *, observed=False):
    horizons = (1, 5, 10, 15)
    actions = trace["actions"]
    sim.reset(ep["reset_seed"])
    context = [sim.env.render()] if observed else []
    hits, frames = 0, []
    for i, (action, steps) in enumerate(zip(actions[:t], history, strict=True), 1):
        counts, _ = sim.step(action, steps)
        hits += int(counts[2] > 0)
        if observed and i % STRIDE == 0:
            context.append(sim.env.render())
    if future is None:
        return encode(np.stack(context)).astype(np.float16).astype(np.float64), hits
    endpoints = {h * STRIDE for h in horizons}
    for i, (action, steps) in enumerate(zip(actions[t:t + len(future)], future, strict=True), 1):
        sim.step(action, steps)
        if i in endpoints:
            frames.append(sim.env.render())
    return encode(np.stack(frames)).astype(np.float16).astype(np.float64)


def bias_reference(sim, encode, ep, trace, t, bank, weights, persistent, generator):
    counts = len(bank)
    selected = generator.choice(counts, size=24, p=weights / weights.sum())
    paths = []
    length = 15 * STRIDE
    for j in selected:
        past, last_regime = bank[j]
        regime = (np.full(length, last_regime) if persistent else
                  np.repeat(generator.integers(0, 2, length // STRIDE), STRIDE))
        draws = generator.random(length)
        future = DURATIONS[(draws[:, None] >= BIAS_PMF[regime].cumsum(axis=1)[:, :2]).sum(axis=1)]
        paths.append(bias_rollout(sim, encode, ep, trace, past, future, t))
    return np.stack(paths)


def bias_history_bank(sim, encode, ep, trace, t, persistent, generator):
    # Stratify this replay bank by the known prior over one or two blocks.
    laws = [(0,) * (t // STRIDE), (1,) * (t // STRIDE)] if persistent else list(
        itertools.product((0, 1), repeat=t // STRIDE))
    regimes = np.array(laws)[np.arange(48) % len(laws)]
    bank, encoded = [], []
    for row in regimes:
        regime = np.repeat(row, STRIDE)
        draws = generator.random(t)
        tape = DURATIONS[(draws[:, None] >= BIAS_PMF[regime].cumsum(axis=1)[:, :2]).sum(axis=1)]
        bank.append((tape, int(row[-1])))
        context, _ = bias_rollout(sim, encode, ep, trace, tape, None, t, observed=True)
        encoded.append(context)
    return bank, np.stack(encoded)


def option_a(sim, encode, out, episodes, traces):
    starts = np.arange(10, FRAMES - STRIDE, STRIDE)
    tests = [e for e in episodes if e["split"] == "test"]
    onset_signal = []
    for ep in (row for row in episodes if row["split"] != "test"):
        tr = traces[ep["id"]]
        state, geo = tr["nominal_physical"], tr["nominal_geometry"]
        actual_contact = np.lib.stride_tricks.sliding_window_view(tr["nominal_counts"][:, 2], STRIDE)[starts]
        visible = (geo[:, :2] >= 1 - 1e-6).all(axis=1)
        keep = geometric_free(state[starts], state[starts + STRIDE]) & ~actual_contact.any(axis=1)
        keep &= visible[starts - 10] & visible[starts - 5] & visible[starts] & visible[starts + STRIDE]
        if not keep.any():
            continue
        t = int(starts[keep][0])
        metrics = branches(sim, encode, out, ep, tr, t)
        data = read_npz(out / "branches" / f"episode_{ep['id']}_step_{t}.npz")
        pmf = BIAS_PMF[:, np.searchsorted(DURATIONS, data["duration"])].prod(axis=-1)
        require(np.allclose(pmf.sum(axis=1), 1), "Option A onset PMF does not sum to one")
        z, physical_end = data["z"].astype(np.float64), data["physical"][:, :5]
        centroid = pmf @ z
        scale = float(np.linalg.norm(centroid[1] - centroid[0]))
        angles = physical_end[:, 4]
        angle_means = np.arctan2(pmf @ np.sin(angles), pmf @ np.cos(angles))
        onset_signal.append({
            "episode": ep["id"], "step": t, "mean_latent_distance": scale,
            "floor_l2": metrics["floor_l2"], "pass": scale >= max(0.05, 2 * metrics["floor_l2"]),
            "fast_minus_slow_centroid_xyxy_deg": np.r_[np.diff(pmf @ physical_end[:, :4], axis=0)[0],
                                                       np.degrees(angle_wrap(angle_means[1] - angle_means[0]))].tolist(),
            "within_regime_spread_l2": np.sqrt((pmf * ((z - centroid[:, None])**2).sum(axis=-1)).sum(axis=-1)).tolist(),
        })
        if len(onset_signal) == 8:
            break
    result = {"onset_signal": onset_signal, "schedule_diagnostics": {}}
    schedules = [duration_bias(e["id"], COMMANDS, True)[0] for e in tests]
    redraws = [duration_bias(e["id"], COMMANDS, False)[0] for e in tests]
    for name, rows, expected in (("persistent", schedules, 1/6), ("transient", redraws, 0)):
        arr = np.asarray(rows, dtype=np.float64)
        result["schedule_diagnostics"][name] = {
            "lag5_correlation_about_uniform_mean": float(np.mean((arr[:, :-5] - 10) * (arr[:, 5:] - 10)) / (50/3)),
            "expected": expected, "marginal_pmf": [(arr == d).mean().item() for d in DURATIONS],
        }
    if len(onset_signal) < 8 or sum(row["pass"] for row in onset_signal) < 4:
        return {**result, "status": "INCONCLUSIVE" if len(onset_signal) < 8 else "FAIL"}

    pairs = {"persistent": [], "transient": []}
    for ep in tests:
        tr = traces[ep["id"]]
        for cohort, t in (("clean_onset", 10), ("established_history", 5 + 5 * (ep["id"] % 2))):
            clean = cohort == "clean_onset"
            generator = rng(ep["id"], 10 + int(clean))
            if clean:
                fixed = np.full(t, 10, np.uint8)
                banks = [[(fixed, 0), (fixed, 1)]] * 2
                embedded = None
            else:
                banks, embedded = zip(*(bias_history_bank(sim, encode, ep, tr, t, p, generator)
                                        for p in (True, False)))
            for name, persistent in (("persistent", True), ("transient", False)):
                length = 15 * STRIDE
                if clean:
                    past = fixed
                    future, regime = duration_bias(ep["id"], length, persistent)
                    hits = 0
                else:
                    duration, regime = duration_bias(ep["id"], t + length, persistent)
                    past, future = duration[:t], duration[t:]
                observed = bias_rollout(sim, encode, ep, tr, past, future, t)
                if clean:
                    weights = [np.ones(2), np.ones(2)]
                else:
                    context, hits = bias_rollout(sim, encode, ep, tr, past, None, t, observed=True)
                    # Likelihood on RGB-derived latents, with a fixed bandwidth in L2 units.
                    weights = []
                    for bank_context in embedded:
                        loss = np.square(bank_context - context).sum(axis=(1, 2)) / (2 * (1.202**2))
                        weights.append(np.exp(loss.min() - loss))
                persistent_paths, transient_paths = [
                    bias_reference(sim, encode, ep, tr, t, bank, weight, p, generator)
                    for bank, weight, p in zip(banks, weights, (True, False), strict=True)]
                persist_score = energy_score(persistent_paths, observed)
                redraw_score = energy_score(transient_paths, observed)
                oracle = None
                if persistent:
                    oracle_mask = np.array([b == int(regime[0]) for _, b in banks[0]])
                    oracle_weights = weights[0] * oracle_mask
                    if not oracle_weights.any() and embedded is not None:
                        loss = np.square(embedded[0] - context).sum(axis=(1, 2))
                        oracle_weights[oracle_mask] = np.exp(
                            (loss[oracle_mask].min() - loss[oracle_mask]) / (2 * (1.202**2)))
                    oracle = energy_score(bias_reference(sim, encode, ep, tr, t, banks[0], oracle_weights,
                                                        True, generator), observed).tolist()
                pairs[name].append({"episode": ep["id"], "cohort": cohort, "context_blocks": t // STRIDE,
                                    "history_contact_commands": hits, "realized_regime_labels_evaluation_only": regime.tolist(),
                                    "realized_substeps_evaluation_only": np.r_[past, future].tolist(),
                                    "persistent": persist_score.tolist(),
                                    "redraw": redraw_score.tolist(), "oracle": oracle,
                                    "reference_effective_samples": [float(w.sum()**2 / np.square(w).sum()) for w in weights]})
        logging.info("Option A path comparison episode %d", ep["id"])

    result.update(horizons=["joint", 1, 5, 10, 15], scores=pairs, strata={})
    for name, rows in pairs.items():
        result["strata"][name] = {}
        groups = {"clean_onset": [r for r in rows if r["cohort"] == "clean_onset"]}
        for blocks, contact in itertools.product((1, 2), (False, True)):
            groups[f"history_{blocks}_blocks_contact_{contact}"] = [
                r for r in rows if r["cohort"] == "established_history"
                and r["context_blocks"] == blocks and (r["history_contact_commands"] > 0) == contact]
        groups["established_history"] = [r for r in rows if r["cohort"] == "established_history"]
        for stratum, subset in groups.items():
            result["strata"][name][stratum] = {
                "episodes": len(subset),
                "redraw_minus_persistent_energy_score": np.mean(
                    [np.array(r["redraw"]) - r["persistent"] for r in subset], axis=0).tolist() if subset else None,
                "oracle_energy_score": np.mean([r["oracle"] for r in subset], axis=0).tolist()
                if subset and name == "persistent" else None,
            }
        diff = np.array([np.mean([np.array(row["redraw"]) - row["persistent"] for row in rows
                                 if row["episode"] == ep["id"]], axis=0) for ep in tests])
        indices = rng(0, 21).integers(len(tests), size=(2000, len(tests)))
        result[f"{name}_redraw_minus_persistent_energy_score"] = diff.mean(axis=0).tolist()
        result[f"{name}_paired_episode_ci95"] = np.percentile(diff[indices].mean(axis=1),
                                                               [2.5, 97.5], axis=0).tolist()
    result["status"] = "PASS" if result["persistent_paired_episode_ci95"][0][0] > 0 else "FAIL"
    return result


def prepare_manifest(out, episodes, encode, package_info, build, references, scaler, smoke, jpeg):
    mirror_scaler = MIRROR_SLICE / "action_scaler.json"
    packages, swm = package_info
    manifest = {
        "episodes": episodes, "seed": MASTER_SEED, "stride": STRIDE,
        "chunk_episodes": CHUNK, "encode_batch": BATCH, "tail_padding": "repeat_last_frame",
        "jpeg_diagnostic": jpeg, "substep_seconds": 0.01, "reset_options": {},
        "reference_sha256": references, "native_build": build, "swm_source": swm,
        "geometry_fields": ["agent_in_frame_fraction", "block_in_frame_fraction", "agent_t_signed_separation_px"],
        "physical_fields": PHYSICAL_FIELDS, "count_fields": COUNT_FIELDS,
        "stable_worldmodel_commit": SWM_REV, "packages": packages,
        "renderer": {"id": "swm/PushT-v1", "resolution": 224, "render_mode": "rgb_array",
                     "relative": True, "render_action": False, "with_target": True},
        "encoder": encode.metadata, "device": torch.cuda.get_device_name(0),
        "action_scaler": {"sha256": digest(mirror_scaler), "mean": scaler[0].tolist(), "scale": scaler[1].tolist()},
        "source_sha256": {
            str(path): digest(path) for path in (
                SCRIPT, ROOT / "src/codex_gate20.py", ROOT / "src/diag_lewm_tests.py",
                ROOT / "docs/pc_jobs/JOB_2_prereg.md", EXT / "lewm_pusht_ckpt/config.json",
                EXT / "LeWorldModel/jepa.py", EXT / "LeWorldModel/module.py",
            )
        },
    }
    # Canonicalize tuples before comparing with a loaded JSON manifest.
    manifest = json.loads(json.dumps(manifest, allow_nan=False))
    if not smoke:
        prior = json.loads((OUT / "smoke/pool/manifest.json").read_text())
        for key in manifest.keys() - {"episodes"}:
            require(prior.get(key) == manifest[key], f"Pilot differs from the successful smoke: {key}")
        require(not ({entry["reset_seed"] for entry in prior["episodes"]}
                     & {entry["reset_seed"] for entry in episodes}), "Smoke and pilot share reset seeds")
    for name in ("pool", "nominal"):
        folder = out / name
        arm = "stoch" if name == "pool" else "nominal"
        law = {"duration_support": DURATIONS.tolist(), "duration_pmf": [1 / 3] * 3, "dependence": "iid"} if (
            arm == "stoch") else {"duration_support": [10], "duration_pmf": [1], "dependence": "constant"}
        expected = {**manifest, "arm": arm, **law}
        path = folder / "manifest.json"
        if path.exists():
            require(json.loads(path.read_text()) == expected, f"Resume provenance mismatch in {path}")
        else:
            require(not any(folder.glob("chunk_*.npz")), f"Cannot adopt chunks without {path}")
            write_json(path, expected)
        unexpected = {p.name for p in folder.glob("chunk_*.npz")} - {
            f"chunk_{i:03d}.npz" for i in range((len(episodes) + CHUNK - 1) // CHUNK)
        }
        require(not unexpected, f"Unexpected chunks in {folder}: {sorted(unexpected)}")


def marker_diagnostic(sim, episodes, traces, mirror_lance):
    from PIL import Image

    if mirror_lance is None:
        return {"status": "UNVERIFIED", "reason": "No locally staged pinned mirror pixel source was supplied"}
    import lance

    manifest = json.loads((MIRROR_SLICE / "manifest.json").read_text())
    require(mirror_lance.is_dir(), f"Missing pinned local mirror Lance dataset: {mirror_lance}")
    dataset = lance.dataset(str(mirror_lance), version=manifest["lance_version"])

    def signature(frames):
        masks = []
        for frame in frames:
            red, green, blue = np.moveaxis(frame.astype(np.int16), -1, 0)
            masks.append((green - red >= 35) & (green - blue >= 35))
        return np.logical_or.reduce(masks)

    mirror, nominal, rows, rgb_hashes = [], [], [], []
    for ep in [e for e in manifest["episodes"] if e["split"] == "test"][:8]:
        t = ep["crop"][0]
        table = dataset.take([ep["row"] + t], columns=["episode_idx", "step_idx", "state", "pixels"])
        row = table.to_pylist()[0]
        with np.load(MIRROR_SLICE / "episodes" / f"{ep['id']}.npz", allow_pickle=False) as data:
            require(row["episode_idx"] == ep["id"] and row["step_idx"] == t
                    and np.array_equal(row["state"], data["state"][t]), f"Mirror marker sample identity: {ep['id']}:{t}")
        with Image.open(BytesIO(row["pixels"])) as image:
            rgb = np.asarray(image.convert("RGB"))
            require(rgb.shape == (224, 224, 3), "Unexpected mirror marker frame shape")
            mirror.append(rgb.copy())
        rows.append([ep["id"], t])
        rgb_hashes.append(frame_hash(rgb).decode())
    for ep in [e for e in episodes if e["split"] == "test"][:8]:
        restore_prefix(sim, ep, traces[ep["id"]], 10)
        nominal.append(sim.env.render())
    a, b = signature(mirror), signature(nominal)
    union = int((a | b).sum())
    return {"status": "MEASURED" if union else "INCONCLUSIVE",
            "mirror_episode_steps": rows, "mirror_rgb_sha256": rgb_hashes,
            "mirror_green_pixels": int(a.sum()), "nominal_green_pixels": int(b.sum()),
            "green_union_iou": float((a & b).sum() / union) if union else None,
            "comparison": "Union of green-channel excess masks across eight frames per cohort"}


def reference_inputs():
    expected = dict(PINNED)
    for line in REFERENCE_NPZ_SHA256.strip().splitlines():
        sha, name = line.split()
        expected[f"lewm_cache/{name}"] = sha
    for name, sha in expected.items():
        path = EXT / name
        require(path.is_file(), f"Missing pinned input: {path}")
        observed = digest(path)
        require(observed == sha, f"Pinned input changed: {path} expected {sha}, observed {observed}")
    observed_pool = {str(p.relative_to(EXT)) for p in MIRROR_POOL.glob("chunk_*.npz")}
    expected_pool = {name for name in expected if name.startswith("lewm_cache/pool/chunk_")}
    require(observed_pool == expected_pool, f"Unexpected mirror pool chunks: {sorted(observed_pool - expected_pool)}")
    return expected


def init_runtime():
    import cv2
    from PIL import features
    import pygame
    import pymunk

    require(torch.cuda.is_available() and "3060 Ti" in torch.cuda.get_device_name(0),
            "Job 2 requires its WSL2 RTX 3060 Ti on CUDA device 0")
    random.seed(MASTER_SEED)
    np.random.seed(MASTER_SEED)
    torch.manual_seed(MASTER_SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    pygame.display.init()
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                      "--format=csv,noheader", "--id=0"], text=True).strip()
    jpeg_libraries = sorted((Path(features.__file__).resolve().parents[1] / "pillow.libs").glob("libjpeg*"))
    require(len(jpeg_libraries) == 1
            and digest(jpeg_libraries[0]) == "cc04bc42fd6296e81d24d13955fb95bd829624f6c74105eaf4a7fcf2ce42e048"
            and features.version_feature("libjpeg_turbo") == "3.2.0",
            "Use the pinned Pillow 13.0.0 binary wheel with its libjpeg-turbo 3.2.0 build")
    return {
        "driver": driver, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "pymunk_native": str(getattr(pymunk, "chipmunk_version", "UNAVAILABLE")),
        "sdl": pygame.get_sdl_version(), "opencv_build": cv2.getBuildInformation(),
        "libjpeg": features.version_codec("jpg"), "libjpeg_turbo": features.version_feature("libjpeg_turbo"),
        "libjpeg_sha256": digest(jpeg_libraries[0]), "deterministic_algorithms": True,
        "cudnn_benchmark": False, "cudnn_tf32": False,
        "attention": {"flash": torch.backends.cuda.flash_sdp_enabled(),
                      "efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                      "math": torch.backends.cuda.math_sdp_enabled()},
    }


def get_scaler():
    source = json.loads((MIRROR_SLICE / "action_scaler.json").read_text())
    scaler = tuple(np.asarray(source[key], dtype=np.float64) for key in ("mean", "scale"))
    require(all(x.shape == (2,) and np.isfinite(x).all() for x in scaler) and (scaler[1] > 0).all()
            and source["n_samples_seen"] == 2336736, "Invalid full-mirror action scaler")
    return scaler


def replay_worker(out, smoke, jpeg):
    import pygame

    init_runtime()
    sim, encode = Simulator(), Encoder()
    try:
        episodes = make_cohort(smoke)
        result = seed_replays(sim, encode, out, episodes, get_scaler(), smoke, jpeg)
        result["worker_pid"] = os.getpid()
        result["worker_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["worker_cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["worker_cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        encode.check_frozen()
        write_json(out / "replay.json", result)
    finally:
        sim.env.close()
        pygame.display.quit()


def timed_stage(out, stages, name, work):
    start = time.monotonic()
    free = disk_guard(out)
    torch.cuda.reset_peak_memory_stats()
    try:
        return work()
    finally:
        stages[name] = {
            "seconds": time.monotonic() - start, "free_disk_before_bytes": free,
            "free_disk_after_bytes": shutil.disk_usage(out).free,
            "process_high_water_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        write_json(out / "stages.json", stages)


def run(out, args):
    import pygame

    start = time.monotonic()
    build = init_runtime()
    stages = {}
    for folder in ("pool", "nominal", "trace", "branches"):
        (out / folder).mkdir(exist_ok=True)
    packages = versions()
    scaler = get_scaler()
    episodes = make_cohort(args.smoke)
    references = timed_stage(out, stages, "input_verification", reference_inputs)
    encode = timed_stage(out, stages, "encoder_setup", Encoder)
    prepare_manifest(out, episodes, encode, packages, build, references, scaler, args.smoke, args.jpeg_q95)
    logging.info("Strict checkpoint loaded on %s (%s)", torch.cuda.get_device_name(0), packages[0])
    sim = Simulator()
    optional = {}
    try:
        traces, resumed = timed_stage(out, stages, "collection",
                                      lambda: collect(sim, encode, out, episodes, scaler, args.jpeg_q95))
        if args.resume:
            require(resumed == len(episodes) // CHUNK, "Second smoke must validate every committed chunk")
        law = law_gate(traces, args.smoke)
        anchors, coverage, eligible = select_anchors(episodes, traces)

        def replay():
            torch.cuda.empty_cache()
            result = out / "replay.json"
            result.unlink(missing_ok=True)
            child = subprocess.run([
                sys.executable, "-I", "-B", "-u", "-c",
                "import runpy, sys; from pathlib import Path; "
                "runpy.run_path(sys.argv[1])['replay_worker'](Path(sys.argv[2]), "
                "sys.argv[3] == 'True', sys.argv[4] == 'True')",
                str(SCRIPT), str(out), str(args.smoke), str(args.jpeg_q95),
            ], stderr=subprocess.PIPE, text=True)
            if child.stderr:
                logging.info("Replay worker output:\n%s", child.stderr.rstrip())
            require(child.returncode == 0, f"Independent replay failed ({child.returncode}): {child.stderr.strip()}")
            return json.loads(result.read_text())

        replays = timed_stage(out, stages, "independent_replay", replay)
        gates = timed_stage(out, stages, "branch_controls_and_enumeration", lambda: branch_gates(
            sim, encode, out, anchors, coverage, eligible, traces, replays, args.smoke, episodes[0],
            enumerate_branches=law["status"] == "PASS"))
        gates["G-law"] = law
        if not args.smoke:
            if all(gate["status"] == "PASS" for gate in gates.values()):
                rows = list(itertools.chain.from_iterable(gates["G-stoch"]["anchors"].values()))
                def probe():
                    folder = out / "branches"
                    path = out / "d7.json"
                    inputs = [out / "pool/manifest.json", out / "nominal/manifest.json"]
                    inputs.extend(sorted((out / "trace").glob("commit_*.json")))
                    inputs.extend(folder / f"episode_{row['episode']}_step_{row['step']}.json" for row in rows)
                    pins = hashes(inputs)
                    if path.is_file():
                        result = json.loads(path.read_text())
                        require(result["inputs"] == pins, f"D7 resume provenance mismatch: {path}")
                        return result["metrics"]
                    metrics = render_gate(out, episodes, traces, encode, rows)
                    write_json(path, {"inputs": pins, "metrics": metrics})
                    return metrics

                gates["G-render"] = timed_stage(out, stages, "d7_fit_and_evaluation", probe)
                gates["G-render"]["goal_overlay_mirror_check"] = marker_diagnostic(sim, episodes, traces, args.mirror_lance)
                if args.option_a and gates["G-render"]["status"] == "PASS":
                    optional["Option A"] = timed_stage(out, stages, "option_a",
                                                       lambda: option_a(sim, encode, out, episodes, traces))
            else:
                gates["G-render"] = {"status": "NOT_RUN", "reason": "Earlier registered gate blocks the pilot"}
            if args.option_a and "Option A" not in optional:
                optional["Option A"] = {"status": "NOT_RUN", "reason": "Registered pilot gates did not pass"}
    finally:
        sim.env.close()
        pygame.display.quit()
    checked_buffers = encode.check_frozen()
    final_free = disk_guard(out, 1024**2)
    passed = args.smoke or all(gate["status"] == "PASS" for gate in (*gates.values(), *optional.values()))
    verdict = "SMOKE_OK" if args.smoke else ("PASS" if passed else "STOP")
    report = {
        "verdict": verdict, "episodes_per_arm": len(episodes), "observations_per_arm": len(episodes) * FRAMES,
        "run_id": time.time_ns(), "resumed_chunks": resumed, "gates": gates,
        "collection": collection_summary(episodes, traces), "packages": packages[0],
        "device": torch.cuda.get_device_name(0), "batchnorm_unchanged": True,
        "batchnorm_buffers_verified": checked_buffers, "optional": optional,
        "elapsed_seconds": time.monotonic() - start, "free_disk_bytes": final_free,
        "invocation_stage_resources": stages,
    }
    write_json(out / "gates.json", report)
    logging.info("%s %s", verdict, {key: gate["status"] for key, gate in gates.items()})
    return 0 if passed else 2


def smoke_inputs(out):
    return [out / "pool/manifest.json", out / "nominal/manifest.json", commit_chunk_path(out, 0)]


def check_smoke_report(path):
    require(path.is_file() and path.stat().st_mtime_ns > SCRIPT.stat().st_mtime_ns,
            f"Need a new successful smoke report after the last edit to {SCRIPT}: {path}")
    data = json.loads(path.read_text())
    require(data["verdict"] == "SMOKE_OK" and data["episodes_per_arm"] == 10
            and data["observations_per_arm"] == 1340 and data["batchnorm_unchanged"] is True,
            f"Invalid smoke report: {path}")
    return data


def approved_pilot(option_a_requested):
    smoke = OUT / "smoke"
    proof_path = smoke / "resume_receipt.json"
    report_path = smoke / "gates.json"
    require(APPROVAL.is_file() and not APPROVAL.is_symlink(), f"Missing coordinator confirmation: {APPROVAL}")
    require(proof_path.is_file(), f"Missing successful two-pass smoke receipt: {proof_path}")
    report = check_smoke_report(report_path)
    first_report = check_smoke_report(smoke / "first_gates.json")
    proof = read_commit(proof_path, [report_path, smoke / "first_gates.json", smoke / "first_pass.json",
                                    *smoke_inputs(smoke)])
    require(proof["source_sha256"] == digest(SCRIPT) and proof["second_run_id"] == report["run_id"]
            and proof["first_run_id"] == first_report["run_id"] != report["run_id"]
            and report["resumed_chunks"] == 1 and proof["two_successful_smokes"] is True,
            "Smoke receipt is stale or does not record a successful resume")
    read_commit(commit_chunk_path(smoke, 0), chunk_paths(smoke, 0))
    approval = json.loads(APPROVAL.read_text())
    require(APPROVAL.stat().st_mtime_ns >= proof_path.stat().st_mtime_ns
            and approval.get("smoke_receipt_sha256") == digest(proof_path)
            and approval.get("job1_complete") is True and approval.get("option_a") is option_a_requested,
            "Need fresh coordinator confirmation tied to this smoke receipt, completed Job 1 and the selected arms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--smoke", action="store_true", help="Collect 10 episodes and verify the execution path")
    stage.add_argument("--pilot", action="store_true", help="Collect 100 episodes and evaluate the registered gates")
    parser.add_argument("--resume", action="store_true", help="Mark the second smoke pass and require actual resume")
    parser.add_argument("--jpeg-q95", action=argparse.BooleanOptionalAction, default=True,
                        help="Encode a paired JPEG q95 diagnostic alongside raw RGB (required for pilot)")
    parser.add_argument("--option-a", action="store_true", help="Run the separately authorized duration-bias evaluation")
    parser.add_argument("--mirror-lance", type=Path, help="Optional local pinned mirror pixels for the overlay diagnostic")
    args = parser.parse_args()
    if (args.resume and not args.smoke) or (args.option_a and not args.pilot) or (args.mirror_lance and not args.pilot):
        parser.error("--resume is for smoke; --option-a and --mirror-lance are for pilot")
    if args.pilot and not args.jpeg_q95:
        parser.error("The pilot requires the paired JPEG diagnostic")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stage_name = ("smoke" if args.jpeg_q95 else "smoke_raw_only") if args.smoke else "pilot"
    out = OUT / stage_name
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(exist_ok=True)
        proof = out / "resume_receipt.json"
        first_path = out / "first_pass.json"
        first_report_path = out / "first_gates.json"
        if args.smoke:
            proof.unlink(missing_ok=True)
            if not args.resume:
                first_path.unlink(missing_ok=True)
                first_report_path.unlink(missing_ok=True)
        try:
            disk_guard(ROOT)
            if args.pilot:
                approved_pilot(args.option_a)
            first = None
            if args.resume:
                first = read_commit(first_path, [first_report_path, *smoke_inputs(out)])
                require(first["source_sha256"] == digest(SCRIPT), "First smoke used a different script")
                previous = check_smoke_report(first_report_path)
                require(first["first_run_id"] == previous["run_id"], "First smoke report identity mismatch")
            status = run(out, args)
            if args.smoke and status == 0:
                report_path = out / "gates.json"
                report = check_smoke_report(report_path)
                if args.resume:
                    require(report["run_id"] != first["first_run_id"], "Second smoke must be a distinct invocation")
                    write_json(proof, {
                        "two_successful_smokes": True, "source_sha256": digest(SCRIPT),
                        "first_run_id": first["first_run_id"], "second_run_id": report["run_id"],
                        "sha256": hashes([report_path, first_report_path, first_path, *smoke_inputs(out)]),
                    })
                else:
                    write_json(first_report_path, report)
                    write_json(first_path, {
                        "first_run_id": report["run_id"], "source_sha256": digest(SCRIPT),
                        "sha256": hashes([first_report_path, *smoke_inputs(out)]),
                    })
            return status
        except Exception as error:
            write_json(out / f"failed_attempt_{time.time_ns()}.json",
                       {"status": "INTEGRITY_ERROR", "type": type(error).__name__, "error": str(error),
                        "source_sha256": digest(SCRIPT), "resume": args.resume})
            raise


if __name__ == "__main__":
    raise SystemExit(main())
