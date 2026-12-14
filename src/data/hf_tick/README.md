# hf_tick · 期货 tick 原始数据上传到 HuggingFace

目标仓库：[siesta-lab/cn-futures-tick](https://huggingface.co/datasets/siesta-lab/cn-futures-tick)（dataset，public）。数据集说明见仓库里的 README，源文件在 `staging/README.md`。

| 文件 | 作用 |
|---|---|
| `build_staging.py` | 读取 `~/Downloads/tick数据`，用软链接在 `~/hf_staging/cn-futures-tick` 建上传目录；**只读 zip 的文件目录，不解压**。同时生成 `meta/`（manifest、交易日历、品种表）；把日包和月包逐个比对，完全相同的日包跳过 |
| `upload.py` | `--pilot`：只传 README、meta 和 201101 一个月；`--all`：用 `upload_large_folder` 全量上传，支持断点续传 |
| `run_upload.sh` | 后台长时间运行：用 caffeinate 防止 Mac 睡眠，香港隧道和 pproxy 断了自动重连，失败后自动重试 |

网络：Mac 连不上 HF，所以流量走香港入口机的 SSH SOCKS 隧道（`link/hk_proxy.sh`，端口 1080），再经本地 pproxy 转成 HTTP 代理（`127.0.0.1:8899`）。

```bash
python build_staging.py --src ~/Downloads/tick数据 --out ~/hf_staging/cn-futures-tick
nohup bash run_upload.sh > ~/hf_staging/upload.log 2>&1 &
tail -f ~/hf_staging/upload.log
```

以后来了新的月包或日包：重新跑 `build_staging.py`，再跑 `run_upload.sh`，已经传过的文件会自动跳过。
