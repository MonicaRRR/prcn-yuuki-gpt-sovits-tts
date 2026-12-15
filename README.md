# Princess Connect! Re:Dive — Yuuki (骑士君 / 佑树 / ユウキ) GPT-SoVITS v2 TTS Model & Local API

《公主连结 Re:Dive》主角 **骑士君（佑树 / ユウキ，CV：阿部敦）** 的 GPT-SoVITS v2 微调语音合成模型与本地 HTTP API 封装。

## 目录结构

```text
.
├── weights/
│   ├── GPT_weights_v2/0001_ユウキ-e12.ckpt          # GPT v2 权重 (12 epochs, Git LFS / Release)
│   └── SoVITS_weights_v2/0001_ユウキ_e8_s272.pth    # SoVITS v2 权重 (8 epochs, Git LFS / Release)
├── reference_pool/
│   └── 0001_ユウキ/                                 # 5 种情绪参考音频与 manifest.json
├── samples/
│   ├── yuuki_test_ja.wav                            # 日语合成试听样本
│   └── yuuki_test_zh.mp3                            # 中文合成试听样本
└── server/
    ├── tts_server.py                                # FastAPI 本地 TTS HTTP 服务
    └── client_example.py                            # Python 调用示例
```

## 快速启动本地 TTS API

1. 克隆本仓库（需安装 [Git LFS](https://git-lfs.com/)，或从 [Releases](../../releases) 直接下载两个权重文件放入 `weights/` 对应目录）：
   ```bash
   git lfs install
   git clone https://github.com/MonicaRRR/prcn-yuuki-gpt-sovits-tts.git
   cd prcn-yuuki-gpt-sovits-tts
   ```

2. 使用已安装 [GPT-SoVITS v2](https://github.com/RVC-Boss/GPT-SoVITS) 与 `fastapi` / `uvicorn` / `soundfile` 的 Python 环境启动服务：
   ```bash
   python server/tts_server.py \
     --gsv-dir /path/to/GPT-SoVITS \
     --models-dir . \
     --host 127.0.0.1 \
     --port 9880
   ```

## API 接口说明

- `GET /health` — 健康检查与设备状态
- `GET /characters` — 列出已加载角色及可用情绪
- `POST /reload` — 热重载模型权重与参考池
- `POST /tts` — 文本转语音合成

**支持的佑树角色别名**：`0001_ユウキ`、`ユウキ`、`0001`、`yuuki`、`knight`、`kishikun`、`骑士君`、`佑树`、`佑樹`、`主角`、`主人公`

### `curl` 调用示例

```bash
curl -X POST http://127.0.0.1:9880/tts \
  -H "Content-Type: application/json" \
  -d '{
    "character": "骑士君",
    "text": "モニカ、大丈夫？僕がそばにいるから、もう一人じゃないよ。",
    "text_lang": "ja",
    "emotion": "normal",
    "speed": 1.0,
    "format": "wav"
  }' \
  --output yuuki.wav
```

### Python 调用示例

参见 [`server/client_example.py`](server/client_example.py)。

## 模型信息与声明

- **基础框架**：GPT-SoVITS v2 (`s1bert25hz` + `s2G2333k`)
- **训练轮次**：SoVITS 8 epochs / GPT 12 epochs（top-3 token accuracy `97.2%`）
- **免责声明**：本模型仅供个人学习、同人二创与非商业技术研究使用，严禁用于任何商业用途或违法违规场景。角色与原声版权归 Cygames 及相关版权方所有。
