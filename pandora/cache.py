"""Separate acquisition from inference: local lookup never contacts a hub."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import os

from .config import DATA, SHARED_DATA, atomic_json, read_json
from .omni_cache import MODEL_ID as OMNI_ID, REPOSITORY as OMNI_REPO, REVISION as OMNI_REVISION, FILES as OMNI_FILES, MARKER as OMNI_MARKER


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    repo: str
    required: tuple[str, ...]
    note: str
    patterns: tuple[str, ...] = ()
    revision: str = ""
    file_bytes: int = 0
    sha256: str = ""
    files: tuple[tuple[str, int, str], ...] = ()


QWEN4_MODEL_ID = 'qwen4-35b-a3b-q4'
QWEN4_IQ4_XS_ID = 'qwen4-35b-a3b-iq4-xs'
QWEN4_MODEL_IDS = frozenset({QWEN4_MODEL_ID, QWEN4_IQ4_XS_ID})
DORY2_MODEL_ID = 'nemotron-dory2-4b-q8-0'
DORY2_Q4_MODEL_ID = 'nemotron-dory2-4b-q4-k-m'
DORY2_Q4_MODEL_IDS = frozenset({DORY2_Q4_MODEL_ID})
DORY2_MODEL_IDS = frozenset({DORY2_MODEL_ID, *DORY2_Q4_MODEL_IDS})
LFM25_MODEL_ID = 'lfm25-350m-q8-0'


def is_dory_model(model_id):
    return isinstance(model_id, str) and model_id in DORY2_MODEL_IDS


def is_dory_q4_model(model_id):
    return isinstance(model_id, str) and model_id in DORY2_Q4_MODEL_IDS


CATALOG = (
    ModelSpec(LFM25_MODEL_ID, 'LFM2.5-350M · Q8_0 · text',
              'LiquidAI/LFM2.5-350M-GGUF',
              ('LFM2.5-350M-Q8_0.gguf',),
              '0.379 GB · official Liquid AI instruction-tuned weights · 32K context · local llama.cpp',
              revision='657e078c94084481950a2d555a941481f715536b',
              files=(('LFM2.5-350M-Q8_0.gguf', 379217632,
                      'be036a757295e550098b85e13f6af2735d0fa73b41e1156a40c7d8e8e32a5766'),)),
    ModelSpec(QWEN4_MODEL_ID, 'Qwen4-35B-A3B · UD-Q4_K_M · vision',
              'unsloth/Qwen4-35B-A3B-GGUF',
              ('UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',
               'UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'),
              '35.185 GB · GPU + system RAM · requires Qwen4 runtime and projector',
              revision='85a51187d937d87d799be9a10fa30732ee31432c',
              files=(('UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf', 23664328800,
                      'e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76'),
                     ('UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf', 11520258240,
                      '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4'))),
    ModelSpec(QWEN4_IQ4_XS_ID, 'Qwen4-35B-A3B · UD-IQ4_XS · vision',
              'unsloth/Qwen4-35B-A3B-GGUF',
              ('UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf',
               'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf'),
              '32.037 GB · shares Qwen4 vision projector and optional MTP weights',
              revision='85a51187d937d87d799be9a10fa30732ee31432c',
              files=(('UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf', 20516282464,
                      '513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c'),
                     ('UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf', 11520258240,
                      '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4'))),
    ModelSpec(DORY2_MODEL_ID, 'Nemotron Labs Dory 2.0 4B · Q8_0',
              'netprojects/Nemotron-Labs-Dory2.0-4B-GGUF',
              ('Nemotron-Labs-Dory2.0-4B-Q8_0.gguf',),
              '4.39 GB · text · community quantization · requires a Dory-enabled runtime',
              revision='5f4c3ff3cbfacf3e965e1728b6901357b083245f',
              files=(('Nemotron-Labs-Dory2.0-4B-Q8_0.gguf', 4386247616,
                      '27207b8598d9b311b95752bb4bb34ffcb656c15519e45992a5add27ff79dd238'),)),
    ModelSpec(DORY2_Q4_MODEL_ID, 'Nemotron Labs Dory 2.0 4B · Q4_K_M',
              'ai-laboratories/Dory2.0-4B-GGUF',
              ('Dory2.0-4B-Q4_K_M.gguf',),
              '2.694 GB · text · community quantization of the stock checkpoint · requires a Dory-enabled runtime',
              revision='9986f32e06d8a681d2ae16dd700e5a9b1ed42bf7',
              files=(('Dory2.0-4B-Q4_K_M.gguf', 2693927648,
                      '33983d7eaee7fb9617af05f98b6cad81e636153d6cb4bd12c90c115f014ddd99'),)),
    ModelSpec('gemma4-e2b-google-qat', 'Gemma 4 E2B · Google QAT · vision',
              'google/gemma-4-E2B-it-qat-q4_0-gguf',
              ('gemma-4-E2B_q4_0-it.gguf', 'gemma-4-E2B-it-mmproj.gguf'),
              '4.336 GB including vision projector · official Google instruction-tuned QAT weights',
              revision='675cff42a74c774d6cb76f76d8eacb49b48c9b93',
              files=(('gemma-4-E2B_q4_0-it.gguf', 3349516256,
                      'fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634'),
                     ('gemma-4-E2B-it-mmproj.gguf', 986833664,
                      '021059cce659fe7f9170d5599761d7bbaf644b798dab9503aca30dc43e6beb14'))),
    ModelSpec('qwen4-projector-f16', 'Qwen4 · vision projector', 'unsloth/Qwen4-35B-A3B-GGUF',
              ('mmproj-F16.gguf',), '0.899 GB · required for local Qwen4 image input',
              revision='85a51187d937d87d799be9a10fa30732ee31432c', file_bytes=899283200,
              sha256='3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6'),
    ModelSpec('qwen4-mtp-q8', 'Qwen4 · optional MTP accelerator', 'unsloth/Qwen4-35B-A3B-GGUF',
              ('MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf',), '2.007 GB · optional speculative decoding',
              revision='85a51187d937d87d799be9a10fa30732ee31432c',
              files=(('MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf', 2006805984,
                      '397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89'),)),
    ModelSpec('qwen38-27b-ai3', 'Qwen3.8-27B · llamAmpere AI3 · experimental',
              'jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3',
              ('qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3.gguf',),
              '11.242 GB · 12 GB GPU + RAM context cache · requires llamAmpere and LSA sidecar',
              revision='000dd3cab1af67feb4a39d3f2e1d88f974fb2370', file_bytes=11242149920,
              sha256='d28a3c00f53ce95566df6478b9733d570e8143d5cca669ff057465f1e26812f5'),
    ModelSpec('qwen38-ai3-lsa', 'Qwen3.8 AI3 · LSA sidecar',
              'jakeatx/qwen3.8-27b-Swift1.5-Uncensored-ATX-AI3',
              ('lsa-qwen38-27b-d2048.gguf',), '8.39 MB · required local attention index map',
              revision='000dd3cab1af67feb4a39d3f2e1d88f974fb2370', file_bytes=8390624,
              sha256='5489a4f2f6e9169c57db7344afdebdca243c3d438d8e70197c52a6c95244aa68'),
    ModelSpec(OMNI_ID, 'Qwen3-Omni 30B-A3B Instruct · full suite', OMNI_REPO,
              (*OMNI_FILES, OMNI_MARKER), '70.531 GB · experimental local reasoning, vision, hearing and speech · two GPUs + RAM',
              patterns=OMNI_FILES, revision=OMNI_REVISION),
    ModelSpec("kimi-linear-48b-q4", "Kimi Linear 48B-A3B · Q4_K_M", "bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF",
              ("moonshotai_Kimi-Linear-48B-A3B-Instruct-Q4_K_M.gguf",), "30.061 GB · experimental text reasoning · GPU and RAM",
              revision="228dbe476e5a02091624a19068f4c962caa8a1c5", file_bytes=30061058720,
              sha256="a1a7d865370652221f937163f7e94c99e1f114861335ba4f8666606843f1620f"),
    ModelSpec("kimi-vl-thinking-q4", "Kimi-VL Thinking · Q4_K_M", "ggml-org/Kimi-VL-A3B-Thinking-2506-GGUF",
              ("Kimi-VL-A3B-Thinking-2506-Q4_K_M.gguf",), "10.541 GB · image/text reasoning · needs vision projector",
              revision="e7dcd093335f922a057772febc7ab27eda985b40", file_bytes=10540747680,
              sha256="72253d82d21c546587139dfd12597d491c25a13c6540d2ce18ca1581967338c5"),
    ModelSpec("kimi-vl-projector-f16", "Kimi-VL · vision projector", "ggml-org/Kimi-VL-A3B-Thinking-2506-GGUF",
              ("mmproj-Kimi-VL-A3B-Thinking-2506-f16.gguf",), "0.905 GB · required for Kimi-VL images",
              revision="e7dcd093335f922a057772febc7ab27eda985b40", file_bytes=905371712,
              sha256="1386854a5031970a92ec458ddcc2dfce575f28edf6463643e50ac2f008068fb3"),
    ModelSpec("sdxl-turbo-fp16", "SDXL Turbo · FP16", "stabilityai/sdxl-turbo",
              ("sd_xl_turbo_1.0_fp16.safetensors",), "6.938 GB · fast 512 px drafts",
              revision="71153311d3dbb46851df1931d3ca6e939de83304", file_bytes=6938081905,
              sha256="e869ac7d6942cb327d68d5ed83a40447aadf20e0c3358d98b2cc9e270db0da26"),
    ModelSpec("dreamshaper-8", "DreamShaper 8", "Lykon/DreamShaper",
              ("DreamShaper_8_pruned.safetensors",), "2.133 GB · SD 1.5 illustration and portraits",
              revision="228d79cb20811466f5c5710aa91f05dabd0b8a14", file_bytes=2132625894,
              sha256="879db523c30d3b9017143d56705015e15a2cb5628762c11d086fed9538abd7fd"),
    # Hunyuan3D-2mv multi-view shape model (default mesh model): weights, config and pinned hy3dgen
    # source are installed by scripts/acquire_hunyuan3d_mv.py; readiness comes from its profile.
    ModelSpec("hunyuan3d-2mv", "Hunyuan3D-2mv · multi-view 3D shapes · default mesh model", "tencent/Hunyuan3D-2mv",
              ("hunyuan3d-dit-v2-mv/model.fp16.safetensors", "hunyuan3d-dit-v2-mv/config.yaml"),
              "4.928 GB · front/left/back/right views → untextured mesh · RTX 3060 · offline after download",
              revision="3a761b539b29fe4ff64714813aa9560fd66f5de0", file_bytes=4928151562,
              sha256="d36f5881bcdc56726b73e517cd444c13c60732431622da7268145355c8d38e9c"),
    ModelSpec("hunyuan3d-2mv-fast", "Hunyuan3D-2mv Fast · optional", "tencent/Hunyuan3D-2mv",
              ("hunyuan3d-dit-v2-mv-fast/model.fp16.safetensors", "hunyuan3d-dit-v2-mv-fast/config.yaml"),
              "4.931 GB · guidance-distilled multi-view shapes, about twice as fast",
              revision="3a761b539b29fe4ff64714813aa9560fd66f5de0", file_bytes=4930777530,
              sha256="dcd6e2716ff13f2de1e4480bcfe779f330f6494af6f1bedbd4f1e503f198e785"),
    ModelSpec("hunyuan3d-2mv-turbo", "Hunyuan3D-2mv Turbo · optional", "tencent/Hunyuan3D-2mv",
              ("hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors", "hunyuan3d-dit-v2-mv-turbo/config.yaml"),
              "4.931 GB · 5-step multi-view shapes with FlashVDM, fastest",
              revision="3a761b539b29fe4ff64714813aa9560fd66f5de0", file_bytes=4930777530,
              sha256="172d7a989b99f66af760da0080d8c6f6350c72609536cf0c55b87a4afa574e45"),
    ModelSpec("gpt-oss-20b-mxfp4", "gpt-oss-20b · MXFP4", "ggml-org/gpt-oss-20b-GGUF",
              ("gpt-oss-20b-MXFP4.gguf",), "12.110 GB · sparse local planning and tools",
              revision="41e8a94d15d62070b36cf4553a0250717ecf46b8", file_bytes=12109566624,
              sha256="27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"),
    ModelSpec("devstral-small-2-q4", "Devstral Small 2 24B · Q4_K_M", "unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF",
              ("Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf",), "14.334 GB · text-only coding specialist",
              revision="6e458b8add42681bfd023de5eab93637694aaf82", file_bytes=14334446752,
              sha256="d14ba9edee1bb4c4996a726deb81e49ae81800a3216f0774634238c380aee496"),
    ModelSpec("qwen35-9b-q4", "Qwen3.5-9B · Q4_K_M · vision", "unsloth/Qwen3.5-9B-GGUF",
              ("Qwen3.5-9B-Q4_K_M.gguf",), "5.681 GB · CUDA conversation",
              revision="3885219b6810b007914f3a7950a8d1b469d598a5", file_bytes=5680522464,
              sha256="03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"),
    ModelSpec("qwen35-9b-projector-f16", "Qwen3.5-9B · vision projector", "unsloth/Qwen3.5-9B-GGUF",
              ("mmproj-F16.gguf",), "0.918 GB · paired with Qwen3.5-9B · image understanding",
              revision="3885219b6810b007914f3a7950a8d1b469d598a5", file_bytes=918166080,
              sha256="f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f"),
    ModelSpec("qwen36-35b-a3b-q4", "Qwen3.6-35B-A3B · UD-Q4_K_M · vision", "unsloth/Qwen3.6-35B-A3B-GGUF",
              ("Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",), "22.135 GB · mixture of experts · GPU and system RAM",
              revision="a483e9e6cbd595906af30beda3187c2663a1118c", file_bytes=22134528992,
              sha256="ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61"),
    ModelSpec("qwen36-35b-projector-f16", "Qwen3.6-35B-A3B · vision projector", "unsloth/Qwen3.6-35B-A3B-GGUF",
              ("mmproj-F16.gguf",), "0.899 GB · paired with Qwen3.6-35B-A3B · image understanding",
              revision="a483e9e6cbd595906af30beda3187c2663a1118c", file_bytes=899283680,
              sha256="8971ee4f331ff0a4c609374f32984b3d4e6dc086c0aa35f1d637fad1829e887f"),
    ModelSpec("qwen38-27b-q4", "Qwen3.8-27B · UD-Q4_K_M · vision", "unsloth/Qwen3.8-27B-GGUF",
              ("Qwen3.8-27B-UD-Q4_K_M.gguf",), "16.564 GB · dense experimental reasoner · GPU + RAM · requires paired projector",
              revision="4af51b3542f775b0a8e4b310bfb3f17e01c306c9", file_bytes=16564259744,
              sha256="1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529"),
    ModelSpec("qwen38-27b-projector-f16", "Qwen3.8-27B · vision projector", "unsloth/Qwen3.8-27B-GGUF",
              ("mmproj-F16.gguf",), "0.928 GB · paired with Qwen3.8-27B · image understanding, not image generation",
              revision="4af51b3542f775b0a8e4b310bfb3f17e01c306c9", file_bytes=927607488,
              sha256="cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e"),
    ModelSpec("voxcpm2", "VoxCPM2 · default", "openbmb/VoxCPM2",
              ("config.json", "audiovae.pth", "*.safetensors", "tokenizer.json", "tokenizer_config.json"),
              "Native streaming · voice design and reference cloning · substantial RAM/VRAM"),
    ModelSpec("cosyvoice3", "CosyVoice3 · 0.5B", "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
              ("cosyvoice3.yaml", "llm.pt", "flow.pt", "hift.pt", "campplus.onnx", "speech_tokenizer_v3.onnx", "CosyVoice-BlankEN/config.json"),
              "Native streaming · separate CosyVoice checkout/environment required",
              ("*.yaml", "llm.pt", "flow.pt", "hift.pt", "campplus.onnx", "speech_tokenizer_v3.onnx", "CosyVoice-BlankEN/*", "*.json")),
    ModelSpec("qwen3_tts", "Qwen3-TTS · 1.7B Base", "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
              ("config.json", "*.safetensors", "speech_tokenizer/config.json", "speech_tokenizer/*.safetensors"),
              "Reference cloning · sentence audio, not native chunk streaming · no Base style instructions"),
    ModelSpec("kokoro", "Kokoro · stock English voices", "hexgrad/Kokoro-82M",
              ("config.json", "kokoro-v1_0.pth", "voices/af_heart.pt"),
              "Stock English voices · 341870408 bytes · optional CPU setup required",
              revision='f3ff3571791e39611d31c381e3a41a3af07b4987', files=(('config.json', 2351, '5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f'), ('kokoro-v1_0.pth', 327212226, '496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4'), ('voices/af_alloy.pt', 523425, '6d877149dd8b348fbad12e5845b7e43d975390e9f3b68a811d1d86168bef5aa3'), ('voices/af_aoede.pt', 523425, 'c03bd1a4c3716c2d8eaa3d50022f62d5c31cfbd6e15933a00b17fefe13841cc4'), ('voices/af_bella.pt', 523425, '8cb64e02fcc8de0327a8e13817e49c76c945ecf0052ceac97d3081480e8e48d6'), ('voices/af_heart.pt', 523425, '0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff'), ('voices/af_jessica.pt', 523435, 'cdfdccb8cc975aa34ee6b89642963b0064237675de0e41a30ae64cc958dd4e87'), ('voices/af_kore.pt', 523420, '8bfbc512321c3db49dff984ac675fa5ac7eaed5a96cc31104d3a9080e179d69d'), ('voices/af_nicole.pt', 523430, 'c5561808bcf5250fe8c5f5de32caf2d94f27e57e95befdb098c5c85991d4c5da'), ('voices/af_nova.pt', 523420, 'e0233676ddc21908c37a1f102f6b88a59e4e5c1bd764983616eb9eda629dbcd2'), ('voices/af_river.pt', 523425, 'e149459bd9c084416b74756b9bd3418256a8b839088abb07d463730c369dab8f'), ('voices/af_sarah.pt', 523425, '49bd364ea3be9eb3e9685e8f9a15448c4883112a7c0ff7ab139fa4088b08cef9'), ('voices/af_sky.pt', 523351, 'c799548aed06e0cb0d655a85a01b48e7f10484d71663f9a3045a5b9362e8512c'), ('voices/am_adam.pt', 523420, 'ced7e284aba12472891be1da3ab34db84cc05cc02b5889535796dbf2d8b0cb34'), ('voices/am_echo.pt', 523420, '8bcfdc852bc985fb45c396c561e571ffb9183930071f962f1b50df5c97b161e8'), ('voices/am_eric.pt', 523420, 'ada66f0eefff34ec921b1d7474d7ac8bec00cd863c170f1c534916e9b8212aae'), ('voices/am_fenrir.pt', 523430, '98e507eca1db08230ae3b6232d59c10aec9630022d19accac4f5d12fcec3c37a'), ('voices/am_liam.pt', 523420, 'c82550757ddb31308b97f30040dda8c2d609a9e2de6135848d0a948368138518'), ('voices/am_michael.pt', 523435, '9a443b79a4b22489a5b0ab7c651a0bcd1a30bef675c28333f06971abbd47bd37'), ('voices/am_onyx.pt', 523420, 'e8452be16cd0f6da7b4579eaf7b1e4506e92524882053d86d72b96b9a7fed584'), ('voices/am_puck.pt', 523420, 'dd1d8973f4ce4b7d8ae407c77a435f485dabc052081b80ea75c4f30b84f36223'), ('voices/am_santa.pt', 523425, '7f2f7582fa2b1f160e90aafe6d0b442a685e773608b6667e545d743b073e97a7'), ('voices/bf_alice.pt', 523425, 'd292651b6af6c0d81705c2580dcb4463fccc0ff7b8d618a471dbb4e45655b3f3'), ('voices/bf_emma.pt', 523420, 'd0a423deabf4a52b4f49318c51742c54e21bb89bbbe9a12141e7758ddb5da701'), ('voices/bf_isabella.pt', 523440, 'cdd4c37003805104d1d08fb1e05855c8fb2c68de24ca6e71f264a30aaa59eefd'), ('voices/bf_lily.pt', 523420, '6e09c2e481e2d53004d7e5ae7d3a325369e130a6f45c35a6002de75084be9285'), ('voices/bm_daniel.pt', 523430, 'fc3fce4e9c12ed4dbc8fa9680cfe51ee190a96444ce7c3ad647549a30823fc5d'), ('voices/bm_fable.pt', 523425, 'd44935f3135257a9064df99f007fc1342ff1aa767552b4a4fa4c3b2e6e59079c'), ('voices/bm_george.pt', 523430, 'f1bc812213dc59774769e5c80004b13eeb79bd78130b11b2d7f934542dab811b'), ('voices/bm_lewis.pt', 523425, 'b5204750dcba01029d2ac9cec17aec3b20a6d64073c579d694a23cb40effbd0e'))),
    ModelSpec("zonos2", "ZONOS2 · local Vulkan server", "Zyphra/ZONOS2-GGUF",
              ("zonos2-q4_k.gguf", "dac.gguf", "spk-encoder.gguf"),
              "Official Windows C++ runtime · launch local server separately",
              ("zonos2-q4_k.gguf", "dac.gguf", "spk-encoder.gguf", "README.md")),
    ModelSpec("asr_small", "Whisper Small · ASR", "Systran/faster-whisper-small",
              ("config.json", "model.bin", "tokenizer.json"),
              "Local CPU int8 transcription · push-to-talk turns"),
)
SPECS = {item.id: item for item in CATALOG}
MESH_VARIANTS = {"hunyuan3d-2mv": "standard", "hunyuan3d-2mv-fast": "fast", "hunyuan3d-2mv-turbo": "turbo"}


class CacheMissing(RuntimeError):
    pass


class ModelCache:
    def __init__(self, root: Path = SHARED_DATA / "models", manifest: Path | None = None,
                 shared_hub: Path | None = None):
        self.root = Path(root).resolve()
        self.manifest = manifest or self.root / "manifest.json"
        self.shared_hub = shared_hub or Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub")))

    @staticmethod
    def _complete_file(path: Path) -> bool:
        """A Git LFS pointer or empty placeholder is not downloaded model data."""
        try:
            if not path.is_file() or path.stat().st_size <= 0:
                return False
            with path.open("rb") as stream:
                return not stream.read(128).startswith(b"version https://git-lfs.github.com/spec/v1")
        except OSError:
            return False

    @staticmethod
    def validate(spec: ModelSpec, path: Path) -> Path:
        if spec.id in MESH_VARIANTS:
            from .hunyuan3d_contract import MV_ROOT, mv_readiness
            status = mv_readiness(MESH_VARIANTS[spec.id])
            if not status["ready"]:
                raise CacheMissing(status["reason"])
            return MV_ROOT
        path = Path(path).expanduser().resolve()
        if spec.id == OMNI_ID:
            from .omni_cache import validate_verified_cache
            try:
                return validate_verified_cache(path)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                raise CacheMissing('The complete verified Omni cache is unavailable: ' + str(exc)
                                   + '. No online fallback was attempted.') from exc
        if not path.is_dir():
            raise CacheMissing(f"{spec.name} is not cached. Download it in Models or register a local folder.")
        missing = [pattern for pattern in spec.required
                   if not any(ModelCache._complete_file(p) for p in path.glob(pattern))]
        if not missing and spec.file_bytes and (path / spec.required[0]).stat().st_size != spec.file_bytes:
            raise CacheMissing(f"{spec.name} is incomplete. Its cached weight file has the wrong size.")
        for filename, size, digest in spec.files:
            candidate = path / filename
            if not candidate.is_file() or candidate.stat().st_size != size:
                missing.append(filename)
        if spec.files and not missing:
            receipt = read_json(path / 'verified-files.json', {})
            if receipt.get('revision') != spec.revision or receipt.get('files') != [list(x) for x in spec.files]:
                raise CacheMissing(f'{spec.name} has no matching acquisition verification receipt. No online fallback was attempted.')
        # An index itself is not a model: every sharded weight must exist.
        for index in path.rglob("*.safetensors.index.json"):
            try:
                contents = read_json(index, {})
                mapping = contents.get("weight_map")
                if not isinstance(mapping, dict) or not mapping or not all(isinstance(name, str) and name for name in mapping.values()):
                    raise ValueError("invalid weight_map")
            except (ValueError, TypeError, AttributeError, OSError) as exc:
                raise CacheMissing(f"{spec.name} cache has an invalid shard index: {index.name}. No online fallback was attempted.") from exc
            for name in set(mapping.values()):
                relative = Path(name)
                candidate = index.parent / relative
                if relative.is_absolute() or relative.drive or ".." in relative.parts or not ModelCache._complete_file(candidate):
                    missing.append(name)
        if missing:
            raise CacheMissing(f"{spec.name} cache is incomplete: {', '.join(missing)}. No online fallback was attempted.")
        return path

    def resolve(self, model_id: str) -> Path:
        spec = SPECS[model_id]
        if model_id in MESH_VARIANTS:
            return self.validate(spec, self.root)
        entry = read_json(self.manifest, {}).get(model_id)
        if entry:
            # A registered entry is authoritative; corruption must not switch to a new version.
            return self.validate(spec, Path(entry["path"]))
        local = self.root / model_id
        if local.exists():
            return self.validate(spec, local)
        snapshots = []
        for hub in (self.root / "hub", self.shared_hub):
            repo = hub / ("models--" + spec.repo.replace("/", "--"))
            if not repo.exists() and hub.exists():
                repo = next((p for p in hub.iterdir() if p.name.lower() == repo.name.lower()), repo)
            if spec.revision:
                snapshots.append(repo / "snapshots" / spec.revision)
                continue
            main_ref = repo / "refs/main"
            if main_ref.is_file():
                revision = main_ref.read_text(encoding="utf-8").strip()
                if revision and all(c in "0123456789abcdef" for c in revision.lower()):
                    snapshots.append(repo / "snapshots" / revision)
            if (repo / "snapshots").is_dir():
                snapshots.extend(sorted((repo / "snapshots").iterdir(), key=lambda p: p.name))
        for path in snapshots:
            try:
                return self.validate(spec, path)
            except CacheMissing:
                continue
        raise CacheMissing(f"{spec.name} is not cached. Use Download missing in Models. Inference stays offline.")

    def register(self, model_id: str, path: Path) -> Path:
        from filelock import FileLock
        resolved = self.validate(SPECS[model_id], path)
        self.manifest.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.manifest) + ".lock"):
            entries = read_json(self.manifest, {})
            entries[model_id] = {"repo": SPECS[model_id].repo, "path": str(resolved),
                                 "revision": SPECS[model_id].revision or (resolved.name if resolved.parent.name == "snapshots" else "local")}
            atomic_json(self.manifest, entries)
        return resolved

    def _stage_shared_shard(self, spec, size, digest, folder):
        """Reuse matching pinned bytes under each GGUF's required second-shard name."""
        if spec.id not in QWEN4_MODEL_IDS:
            return None
        for other in QWEN4_MODEL_IDS - {spec.id}:
            for filename, length, sha in SPECS[other].files:
                if (length, sha) != (size, digest):
                    continue
                try:
                    source = self.resolve(other) / filename
                except CacheMissing:
                    continue
                # Never give a shared inode to the resumable network writer.
                staged = folder / (digest + '.reuse')
                staged.unlink(missing_ok=True)
                try:
                    staged.hardlink_to(source)
                except OSError:
                    # Registered folders can reside on another volume.
                    import shutil
                    shutil.copyfile(source, staged)
                return staged
        return None

    def download(self, model_id: str, progress=print, *, approved_bytes=None) -> Path:
        # Must be called in the acquisition subprocess, never an inference worker.
        if model_id in MESH_VARIANTS:
            try:
                existing = self.resolve(model_id)
                progress(f"Using cached {model_id}: {existing}; no network request.")
                return existing
            except CacheMissing:
                pass
            # Pinned weights, config and hy3dgen source with their own checks and a CPU load test.
            from scripts.acquire_hunyuan3d_mv import main as acquire
            progress('Acquiring the pinned Hunyuan3D-2mv files; inference stays offline.')
            acquire(['--variants', MESH_VARIANTS[model_id]])
            return self.resolve(model_id)
        try:
            existing = self.resolve(model_id)
        except CacheMissing:
            existing = None
        if existing is not None:
            progress(f"Using cached {model_id}: {existing}; no network request.")
            return self.register(model_id, existing)
        if read_json(self.manifest, {}).get(model_id):
            raise CacheMissing("Registered cache is incomplete. Restore its missing files; automatic re-download is disabled.")
        if model_id == OMNI_ID:
            # This approved multi-shard package has its own resumable acquisition
            # and per-file checksums. The single-GGUF branch below is unsuitable.
            from scripts.download_omni import main, TARGET
            from .omni_cache import TOTAL_BYTES
            if type(approved_bytes) is not int or approved_bytes != TOTAL_BYTES:
                raise CacheMissing(f'Omni requires explicit approval for {TOTAL_BYTES:,} model bytes. '
                                   'Use Download in Models or CLI --approve-bytes with that total.')
            if self.root.resolve() != TARGET.parent.resolve():
                raise CacheMissing('Omni acquisition uses its approved Pandora cache folder.')
            progress('Acquiring the approved pinned Omni bundle; inference stays offline.')
            main(['--approve-bytes', str(approved_bytes)])
            return self.register(model_id, TARGET)
        from huggingface_hub import snapshot_download
        spec = SPECS[model_id]
        progress(f"Downloading missing {spec.repo}; this is the only model acquisition step.")
        if spec.files:
            from dataclasses import replace
            from filelock import FileLock
            from .pinned_download import fetch
            target = self.root / model_id
            folder = self.root / '.acquiring' / model_id
            folder.mkdir(parents=True, exist_ok=True)
            with FileLock(str(folder / 'install.lock')):
                for filename, size, digest in spec.files:
                    destination = target / filename
                    if destination.is_file() and destination.stat().st_size == size:
                        with destination.open('rb') as stream:
                            if hashlib.file_digest(stream, 'sha256').hexdigest() == digest:
                                continue
                    part = replace(spec, required=(filename,), files=(), file_bytes=size, sha256=digest)
                    staged = self._stage_shared_shard(spec, size, digest, folder)
                    if staged is None:
                        staged = fetch(part, folder, progress, remote=filename)
                    else:
                        progress(f'Verifying shared local shard for {filename}')
                    with staged.open('rb') as stream:
                        verified = hashlib.file_digest(stream, 'sha256').hexdigest() == digest
                    if not verified:
                        if staged.suffix == '.reuse':
                            staged.unlink(missing_ok=True)
                        else:
                            (folder / (digest + '.ranges.json')).unlink(missing_ok=True)
                        raise CacheMissing(f'{filename} failed SHA-256 verification.')
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged, destination)
                atomic_json(target / 'verified-files.json', {'revision': spec.revision, 'files': spec.files})
                return self.register(model_id, target)
        if spec.revision:
            from filelock import FileLock
            from .pinned_download import fetch
            filename = spec.required[0]
            folder = self.root / ".acquiring" / model_id
            folder.mkdir(parents=True, exist_ok=True)
            with FileLock(str(folder / "install.lock")):
                try:
                    return self.resolve(model_id)
                except CacheMissing:
                    pass
                staged = fetch(spec, folder, progress)
                with staged.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != spec.sha256:
                        (folder / (spec.sha256 + ".ranges.json")).unlink(missing_ok=True)
                        raise CacheMissing(f"{spec.name} failed SHA-256 verification.")
                target = self.root / model_id
                target.mkdir(parents=True, exist_ok=True)
                os.replace(staged, target / filename)
                return self.register(model_id, target)
        kwargs = {"repo_id": spec.repo, "cache_dir": str(self.root / "hub")}
        if spec.patterns:
            kwargs["allow_patterns"] = list(spec.patterns)
        path = snapshot_download(**kwargs)
        return self.register(model_id, Path(path))

    def rows(self) -> list[dict]:
        result = []
        for spec in CATALOG:
            try:
                path = self.resolve(spec.id)
                status = "Cached locally"
            except CacheMissing:
                path, status = "", "Not cached"
            result.append({"id": spec.id, "name": spec.name, "status": status,
                           "note": spec.note, "path": str(path)})
        return result
