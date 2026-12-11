# Qwen4-35B-A3B × ik_llama.cpp：CPU 雙插槽 IQ4 量化 + 本機最佳化

把 `Qwen4-35B-A3B`（GGUF 架構 `qwen4exp`，實測 **55.52B** 參數）在純 CPU 機器上：
**從 BF16 現場算 imatrix → 量化成 IQ4_KS_R16 → 套用本機 patch 提速 → 啟動 OpenAI 相容 server**。
全部包成一支 `oneclick.sh`，模型與中間檔不進 repo。

- 最終模型：`Qwen4-35B-A3B-IQ4_KS_R16-IMX.gguf`（**28.41 GiB**、4.25 bpw）
- 品質：PPL **7.4483**（BF16 7.3763，僅 +0.98%）
- 速度（本機 40 執行緒）：pp512 ≈ 460 t/s、pp2048 ≈ 480 t/s、tg128 ≈ 31–33 t/s
- 程式修改：對本模型 **PPL 位元級完全相同**，速度持平（±5% 噪音內）；同一 patch 在 MiniCPM5-15B-A2.5B 上有 +4.5% tg、server 端 +8% 的實測增益

---

## 1. 所在系統（實測環境）

| 項目 | 內容 |
|---|---|
| CPU | 2 socket × 20 實體核 × 2 HT = 80 threads（Sapphire Rapids 級） |
| 指令集 | AVX512F / AVX512-VBMI / AVX512-VNNI / AVX512-BF16 / AMX |
| 記憶體 | ~251 GiB |
| NUMA | node0 = `0-19,40-59`，node1 = `20-39,60-79` |
| 頻率 | governor `powersave`；HWP EPP=`performance`；sysfs 唯讀，無法改 governor |
| 限制 | 容器內 **禁用 mbind / numactl NUMA 記憶體策略**（`numactl: This system does not support NUMA policy`） |
| 軟體 | Linux、gcc、CMake；ik_llama.cpp 基底 commit `40d4ad0` |
| 量測注意 | 機器有常駐負載，**量測雜訊 ±5~30%**；表中數字皆為同時段多次交替 A/B 的中位/代表值 |

**結論先講**：本機最佳執行方式是 **只用 40 個實體核（`taskset -c 0-39`、`-t 40`）**。
`t=60`、`t=80`（跑 HT）會讓 pp 掉到 1/3 ~ 1/4，千萬不要開。

## 2. 建置方法

### 一鍵（建議）

```bash
git clone https://github.com/yl01inve/qwen4-ikllama.git
cd qwen4-ikllama
./oneclick.sh              # clone→patch→編譯→下載 BF16→算 imatrix→量化→啟動→測試
```

其他子命令：`repo` `build` `model` `serve` `test` `bench` `stop`。

第一次的固定成本：
- BF16 下載 **113 GB**（unsloth 3 個 shard，自動續傳）
- imatrix **約 8 分鐘**（100 chunks、512 ctx、40 threads、BF16 prefill 約 110 t/s）
- 量化 **約 5.5 分鐘**（IQ4_KS_R16、40 threads）
- 之後啟動只需載入 28.4 GiB 模型

### 手動

```bash
git clone https://github.com/ikawrakow/ik_llama.cpp.git
cd ik_llama.cpp && git checkout 40d4ad0
git apply ../qwen4-ikllama/ikllama-qwen4-cpu-opt-20261211.patch

cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON \
  -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON -DLLAMA_CURL=OFF
cmake --build build -j 60 --target llama-server llama-cli llama-bench \
  llama-quantize llama-perplexity llama-imatrix

# 1) BF16（3 shards，放到同一目錄）
#    https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/BF16
# 2) imatrix（400 KB wikitext-2 raw，100 chunks）
./build/bin/llama-imatrix -m BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  -f imatrix-corpus.txt -o imatrix-qwen4.gguf -c 512 -t 40 -fa 1 --chunks 100
# 3) 量化（傳第一個 shard，loader 會自動接其餘 shard）
./build/bin/llama-quantize --imatrix imatrix-qwen4.gguf \
  BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  Qwen4-35B-A3B-IQ4_KS_R16-IMX.gguf IQ4_KS_R16 40
# 4) 啟動
GGML_NUMA_INTERLEAVE=1 GGML_TINY_REPLICA=1 \
taskset -c 0-39 ./build/bin/llama-server \
  -m Qwen4-35B-A3B-IQ4_KS_R16-IMX.gguf \
  -t 40 -ub 4096 -c 16384 -fa 1 --no-mmap -ctk q8_0 -ctv q8_0 \
  --jinja --port 8080
```

## 3. 量化與品質數據

### 模型本體

| 項目 | 值 |
|---|---|
| GGUF 架構 | `qwen4exp` |
| 參數（量化檔回報） | **55.52 B** |
| BF16 大小 | 107.6 GB（3 shards 共 113 GB 檔） |
| 量化型別 | `IQ4_KS_R16` + 本機算的 imatrix |
| 輸出大小 | **28.41 GiB**（30,976,837,280 bytes，4.25 bpw） |
| 量化警告 | 2 個 tensor fallback（不影響載入） |
| imatrix | 100 chunks × 512 ctx、400 KB wikitext-2 raw；722 個 entry 中 642 個有資料（MoE 專家僅部分被激活，屬正常） |

### PPL（`test150k.txt`、n_ctx=512、70 chunks，同一份語料比較）

| 模型 | PPL | 相對 BF16 |
|---|---:|---:|
| BF16（shards 合併載入） | **7.3763 ± 0.148** | — |
| **IQ4_KS_R16-IMX（本方案）** | **7.4483 ± 0.148** | **+0.98%** |

> 註：imatrix 是用另一份 400 KB 切片算的（`--chunks 100`），與 PPL 語料不重疊；BF16 在該切片上 PPL 7.5409。
> MoE 模型用「只激活部分專家」的 imatrix 量化，仍能把損失壓在 1% 內。

### PPL 之外的參考：與系統現有 UD-IQ4_XS 的同機比較

同一台機、同窗、同參數（t40 / ub4096 / fa1 / KV q8_0）、同一份 PPL 語料：

| 量化 | 大小 | pp512 | pp2048 | tg128 | PPL | 相對 BF16 |
|---|---:|---:|---:|---:|---:|---:|
| `UD-IQ4_XS`（unsloth，系統現有） | 29.27 GiB | 368.5 | 403.5 | 27.49 | 7.4079 | +0.43% |
| **`IQ4_KS_R16-IMX`（本方案）** | **28.41 GiB** | **455.1** | **491.1** | **32.94** | 7.4483 | +0.98% |
| 差異 | −0.86 GiB | **+23.5%** | **+21.7%** | **+19.8%** | +0.55pp | — |

- 取捨：本方案用 **+0.55 個百分點的 PPL**，換到 **約 +20% 速度**、檔案再小 0.9 GiB。
- 外部參考（不同硬體，速度不可直接比）：Kaggle 4 vCPU 的 `UD-IQ3_XXS`（27.9 GB）pp512 17.58 / tg 3.89；
  系統舊紀錄 `UD-IQ4_XS` @ ctx 64k、ub4096、無 patch：pp65536 198.4 / tg 25.47。

## 4. 執行參數掃描（同一台機、同窗量測）

### 執行緒數（ub=4096、KV q8_0、pp2048）

| threads | pp2048 t/s |
|---:|---:|
| 20 | 323.5 |
| **40（實體核，最佳）** | **477.7 ~ 490** |
| 60（HT 超賣） | 161.4 |
| 80（HT 超賣） | 119.0 |

> 重點：**threads 超過實體核數是災難級退化**（跨 socket + HT 爭用）。

### ubatch（t=40、pp2048）

| ub | pp2048 t/s |
|---:|---:|
| 1024 | 425.9 |
| 2048 | 468.1 |
| 4096 | 477.7 |
| 8192 | 478.9 ~ 488.8 |
| 16384 | 482.9 |

> `ub ≥ 4096` 後幾乎持平；選 **4096**（記憶體較省、與 MiniCPM 設定一致）。

### KV cache 型別（t=40、ub=4096、pp2048）

| KV | pp2048 t/s | tg128 t/s |
|---|---:|---:|
| **q8_0（採用）** | **478 ~ 488** | **31–33** |
| f16 | 226.4 | — |

> 反直覺但與 MiniCPM 一致：**KV 用 q8_0 比較快**（KV 佔用減半、頻寬壓力下降），f16 幾乎腰斬。

### 其他地方（皆無效或更差）

| 開關 | 結果 |
|---|---|
| `GGML_HUGEPAGE=1` | tg 32.0 / 30.7 vs 不開 33.2 / 32.6 → **關** |
| `--numa isolate/distribute` | 本機容器不支援 NUMA 記憶體策略 |
| mmap 開 | 無優勢（模型 28.4 GiB 全部常駐較穩） |

## 5. 程式修改（patch）與效果

Patch 檔：`ikllama-qwen4-cpu-opt-20261211.patch`（基底 `40d4ad0`，339 行），改 `ggml/src/ggml.c` 與 `ggml/src/ggml-backend.cpp`。

### 5.1 tiny-op 排程（`GGML_TINY_REPLICA`，預設開，`=0` 關）

小於 16384 個元素的逐元素 op 由 **thread 0 單獨執行**；連續多個 tiny op 之間**不插 barrier**，在下一個大型 op 前才同步一次。

納入的 op（皆確認「不呼叫內部 `ggml_barrier`、不推進 node index」）：

`ADD, GET_ROWS, FUSED_RMS_NORM, MUL_MULTI_ADD, FUSED_MUL_UNARY, ROPE, CPY,`
`FMA, L2_NORM, NORM, MUL, MULTI_ADD, MULTI_ADD_UNARY, SET_ROWS, SOFTCAP`

刻意**排除**：`UNARY / SCALE / ARGSORT / SOFT_MAX / SSM_CONV / DELTA_NET / CONT / SUM_ROWS / CONCAT`。
原因：這些 arm 會「融合並吃掉後續節點」（`i += k`）或內部自行 barrier，若用單執行緒跑，
各執行緒看到的 barrier 次數會不一致 → 直接死鎖；這是設計上必須排除的硬限制。
`GGML_TINY_OPS="add,fma,l2norm,..."` 可做子集 bisect。

### 5.2 NUMA 交錯 first-touch（`GGML_NUMA_INTERLEAVE=1`）

容器禁用 `mbind`，因此改在配置時讓 **所有執行緒輪流 first-touch** 各頁，把 28.4 GiB 權重平均鋪到兩個 NUMA node。
只在「執行緒橫跨兩個 socket」時有利；單插槽或 `numa isolate` 時要關掉。

### 5.3 觀測工具（`GGML_PROFILE=1`）

per-node 計時 + barrier 統計。本模型 `pp2048` 的實測分佈：

```
MUL_MAT 40.5% | DELTA_NET 7.7% | MOE_FUSED_UP_GATE 7.1% | SCALE 6.0%
MUL_MAT_ID 5.4% | UNARY 4.8% | CONT 3.9% | FLASH_ATTN_EXT 3.2% | barrier(ith0) 53.6%
```

### 5.4 實測效果

| 指標 | 原始碼 | 本 patch |
|---|---:|---:|
| PPL（70 chunks） | 7.4483 | **7.4483（完全相同）** |
| pp512 | 460.2 | 465.9 |
| pp2048 | 490.3 | 486.2 |
| tg128 | 31.98 | 31.55 |
| server 端到端 tg（同窗 A/B） | 31.38 | 32.59 |

**結論（誠實版）**：
- 正確性：PPL **位元級一致**，可放心使用。
- 速度：Qwen4-35B-A3B **量不到增益，屬持平**（差異在雜訊內）。
- 原因：這是 55.5B 的 MoE，單 token 只啟用 ~3B 參數但權重隨機散落在 28.4 GiB 中，
  tg 由**記憶體延遲**主導；profile 看到的 53.6% barrier 佔比大多其實是**等最慢執行緒（跨 NUMA）**，
  不是可回收的同步開銷。微型 op 排程在此模型上省不到東西。
- 同一 patch 在 **MiniCPM5-15B-A2.5B**（7.6 GiB、每層 tiny op 佔比更高）上則有實測增益：
  tg **57.80 → 60.40**、server tg **53.73 → 58.22**、NUMA 交錯 A/B **53.9 → 59.3**，PPL 同樣不變。
- 對本模型真正有效的是**參數**：`t=40`（不可超賣）、`ub≥4096`、`KV q8_0`、`--no-mmap`、`-fa 1`。

## 6. 使用

```bash
./oneclick.sh serve    # 啟動（背景）
./oneclick.sh test     # 送出 chat 測試並印出 t/s
./oneclick.sh bench    # llama-bench（pp512/pp2048/tg128）
./oneclick.sh stop     # 停止
```

OpenAI 相容端點：`http://127.0.0.1:8080/v1/chat/completions`（`--jinja` 已開）。

## 7. 重現性

| 產物 | 大小 | SHA256 |
|---|---|---|
| `Qwen4-35B-A3B-IQ4_KS_R16-IMX.gguf` | 30,976,837,280 B | `4e92ac27f4abd54d1ca33fcff9e70f02f23e6d21ad4662030dcaea144ef7ecce` |
| `imatrix-qwen4.gguf` | 71,640,076 B | `f8944e0f5acf593ade79a506917252042fc07794949a9af1f43d92ae6ae0fff9` |

> 大檔（BF16、IQ4、imatrix）一律不進 git；`.gitignore` 已排除 `models/ data/ logs/ ik_llama.cpp/ *.gguf`。

## 8. 參考

- 模型：https://huggingface.co/Qwen/Qwen4-35B-A3B
- BF16 GGUF：https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
- ik_llama.cpp：https://github.com/ikawrakow/ik_llama.cpp
- MiniCPM5 同級實驗：https://github.com/yl01inve/minicpm5-ikllama
