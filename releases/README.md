# NCCL Release 源码归档

本目录存放 NVIDIA NCCL 各主要版本（每个 minor 版本的最后一个 patch）的源码快照，来源为
`https://github.com/NVIDIA/nccl/archive/refs/tags/<tag>.tar.gz`。

重新下载 / 补齐：

```bash
./scripts/download_releases.sh
```

## 目录

| 目录 | 说明 |
|---|---|
| `v1.3.4-1/` | NCCL 1.x 最后版本（单机多卡、Ring） |
| `v2.3.7-1/` … `v2.32.7-1/` | NCCL 2.x 每个 minor 的最终 patch，共 30 个 |
| `notes/` | 全部 77 个 `v1.*`/`v2.*` tag 的发布说明：tag 提交信息 + GitHub Release 正文 |

说明：

- NCCL 2.0 ~ 2.2 只以二进制形式发布，GitHub 上第一个开源的 2.x 版本是 `v2.3.5-5`（2018-09）。
- 2.30 起 tag 的提交信息只给出链接，完整发布说明在 GitHub Release 正文里，`notes/` 两者都保存了。
- 每个 minor 的主要新特性一般写在该 minor 的**第一个** patch（如 `v2.18.1-1`）的说明里，看 `notes/` 时要连同中间 patch 一起看。

技术演进分析见 [`docs/NCCL技术演进报告.md`](../docs/NCCL技术演进报告.md)。
