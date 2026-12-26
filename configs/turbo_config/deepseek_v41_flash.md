# DeepSeek V4.1 Flash on 910C

The [SFT](#run-sft) and [OpenR1MM GRPO](#run-multimodal-grpo) recipes run the 40-layer 1214 model on a single supernode with 16 hosts. Each host exposes eight physical 910C cards as 16 logical NPUs, for 128 cards and 256 ranks in total.

Both recipes use the BF16 multimodal checkpoint with all 384 routed experts and the complete vision tower. They disable MTP and freeze the vision tower, aligner, image markers, router, indexer and host Engram embedding table.

## Environment

Use the PyTorch 2.13 environment from [Dockerfile.npu_turbo](../../docker/Dockerfile.npu_turbo) on every host. Both scripts put the image's `$HOME/FSDPTurbo` checkout (revision `9d92ebbf` with the image's compatibility changes) first on `PYTHONPATH`. Keep Megatron-LM, Megatron-Bridge's `src` directory and MindSpeed on `PYTHONPATH` for the Relax argument parser.

The top-level `ops` mapping selects the attention, indexer, vision, activation and mHC implementations. SFT defaults to eager mHC. GRPO and the optimized SFT configuration use the Triton Sinkhorn kernel and the AscendC post operation supplied by the 910C image.

FSDPTurbo handles KV AllGather and chunked loss. Labels shift before sharding, so the preceding shard predicts each supervised token at a shard boundary. Host Engram tables are sharded over the vocabulary parallel group.

## Run SFT

The [SFT script](../../scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh) reads the [SFT configuration](deepseek_v41_flash.yaml). Use a dedicated, idle Ray cluster with 16 logical NPUs per host. Run the following commands once on the Ray head from the Relax root. All workers need the same paths to Relax, the checkpoint and the data. Keep the composite `config.json`, tokenizer, native encoding files, vision weights, Engram tables and indexed safetensors together. The script reads `messages` and `images` from JSONL or Parquet and uses the native 1214 supervision mask.

```bash
export HF_CHECKPOINT="$(realpath "${MODEL_DIR:?Set MODEL_DIR to the 1214 checkpoint directory}")"
export DATA_PATH="$(realpath "${SFT_FILE:?Set SFT_FILE to the training file}")"
export GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE to the shared inter-host interface}"
export RAY_JOB_ADDRESS="http://${MASTER_ADDR:?Set MASTER_ADDR to the Ray head address}:8265"
```

Keep the frozen Engram tables and their scales. The script defaults to 50 steps from the initial weights without checkpoint I/O. The script sets up the Ray job environment and skips cluster cleanup. `DRY_RUN=1` prints the training command without contacting Ray.

```bash
unset FSDP_TURBO_ROOT SAVE_DIR LOAD_PATH TURBO_CONFIG RAY_NO_WAIT USE_CLEARML NUM_STEPS MICRO_BATCH_SIZE RUNTIME_ENV_JSON
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
script=scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh
DRY_RUN=1 bash "$script"
```

The training plan uses TP 1, KV CP 4, FSDP 64, EP 32, expert FSDP 8 and vocabulary parallelism 128. Four ranks share each example. The 64 data groups process eight examples each per optimizer step with a default microbatch of one. Set `MICRO_BATCH_SIZE` to cap the number of examples per microbatch. The 8,192-token budget per rank covers a 32,768-token example. The run uses fused `torch.optim.AdamW` on NPU with FP32 moments, a 1,000-step cosine schedule, seed 1234, shuffled data, two in-flight SFT steps, manual GC every step and 1,024-row attention tiles. It prefetches one layer of parameters in each direction and offloads recomputation inputs. Sparse attention runs in eager mode.

On a rebuilt image, run `bash "$script"` to train with the default YAML. For a quick check, run `NUM_STEPS=3 bash "$script"`. The run follows the step count across epoch boundaries. Extra training arguments after the script name apply to both the preview and the Ray job. For a throughput comparison, keep the same input file and seed, discard the warm-up step and divide the sum of `perf/actor_train_tokens` by the sum of `perf/actor_train_time` over steps 2–50. Use the sum of `perf/train_time` and `perf/train_wait_time` for throughput including waits. Divide by 128 for per-card rates.

## Compare mHC implementations

Run the default recipe with `NUM_STEPS=8 bash "$script"` first. For the second run, use the same input order, initial weights and image. Create a copy of the YAML on shared storage and change only the two mHC backends.

```bash
work="$(mktemp -d "${SHARED_DIR:?Set SHARED_DIR to a shared directory}/v41.XXXXXXXX")"
export TURBO_CONFIG="$work/optimized.yaml"
sed -e 's/^  mhc_pre_sinkhorn_premix: eager$/  mhc_pre_sinkhorn_premix: triton/' \
    -e 's/^  mhc_post: eager$/  mhc_post: ascendc/' configs/turbo_config/deepseek_v41_flash.yaml > "$TURBO_CONFIG"
NUM_STEPS=8 bash "$script"
```

For the earlier `86c476bd` image, use the [matching code and reproduction instructions](https://github.com/redai-studio/Relax/blob/4d87f2f43483309822dd611db9139f19c9666e92/configs/turbo_config/deepseek_v41_flash.md#reproduce-on-an-earlier-910c-image). That image takes several operator switches under `model` and shards host Engram over the expert group.

For the optimized run, compare steps 2–8 against the same steps on the reference hardware. Check input and supervised token counts per step before comparing loss and gradient norm. Divide the total input tokens by the sum of `actor_train_time` for those updates, then divide by 128 for tokens per physical card per second.

## Save and resume SFT

Set `SAVE_DIR` to a shared directory and choose a fresh `EXP_NAME` for each independent run. The recipe saves model shards, AdamW state, the learning rate scheduler and the SFT data cursor under `$SAVE_DIR/$EXP_NAME`. SFT writes its data cursor before the first model checkpoint. To protect an existing run, the script accepts a non-empty output directory only when `LOAD_PATH` points to that same experiment root.

The recipe saves every 25 steps by default and at the end of training. Allow several TiB per checkpoint and leave room for the next save before older checkpoints are pruned.

Run these commands in order, waiting for the first Ray job to finish. The first job saves after step 2. The second reads the latest complete checkpoint and trains steps 3 and 4 without writing another checkpoint.

```bash
export EXP_NAME="deepseek-v41-resume-$(date +%Y%m%d-%H%M%S)"
ckpt_root="${SHARED_DIR:?Set SHARED_DIR to a shared filesystem path}/checkpoints"
SAVE_DIR="$ckpt_root" SAVE_INTERVAL=2 NUM_STEPS=2 bash "$script"
LOAD_PATH="$ckpt_root/$EXP_NAME" NUM_STEPS=4 bash "$script"
```

`NUM_STEPS` is the total target across runs. Set both `LOAD_PATH` and `SAVE_DIR` to keep saving during resumed training. Keep the original `HF_CHECKPOINT` for frozen Engram rows, the same input data and the same training plan. Resume from a checkpoint that includes the first and second moments of AdamW. Set `USE_CLEARML=1` to enable ClearML and the metrics service.

Use distributed checkpoints (DCP) for `--save` and `--load`. Keep `model.engram_storage_backend: host_offload` and the Engram embedding freeze rule. Legacy HF checkpoints and HF export are unsupported.

## SFT evaluation

The FSDPTurbo revision in the image supports KV-AllGather only during training. For periodic SFT evaluation with `--eval-interval`, use a plan with `kv_allgather_parallel_size: 1` and adjust the batch size for the new data parallel degree.

## Run multimodal GRPO

The [GRPO script](../../examples/models/deepseek-v41/scripts/run-deepseek-v4.1-flash-1214-openr1mm-256xnpu.sh) pairs the [GRPO configuration](deepseek_v41_flash_grpo.yaml) with the [OpenR1MM reward](../../examples/models/deepseek-v41/rewards/openr1mm.py). Build the image from this revision with the [SGLang patch](../../docker/npu_patch/fsdp_turbo/sglang.patch), [FSDP Turbo patch](../../docker/npu_patch/fsdp_turbo/fsdpturbo.patch) and [router](../../docker/patch/sglang-router/README.md). The router preserves expert IDs during generation. The default weight update uses BF16 experts in NZ format. The optional [Shard P2P path](#enable-shard-p2p-weight-sync) uses contiguous BF16 experts in ND format.

Run once from the Relax root on an idle Ray head. Every host needs the same absolute paths. Point `MODEL_DIR` at the composite BF16 checkpoint and `OPENR1MM_SPLIT` at the `stratified-eval128-v1` directory containing `train.parquet` and `eval.parquet`. Both files use `prompt`, `image` and `label` columns. Keep the 128 evaluation examples separate from training.

```bash
export HF_CHECKPOINT="$(realpath "${MODEL_DIR:?Set MODEL_DIR to the 1214 checkpoint directory}")"
export DATA_DIR="$(realpath "${OPENR1MM_SPLIT:?Set OPENR1MM_SPLIT to the split directory}")"
export GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE to the shared inter-host interface}"
export RAY_JOB_ADDRESS="http://${MASTER_ADDR:?Set MASTER_ADDR to the Ray head address}:8265"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
unset FSDP_TURBO_ROOT TURBO_CONFIG LOAD_PATH SAVE_DIR RAY_NO_WAIT NUM_STEPS
unset SGLANG_NPU_DSV41_FUSE_SINKHORN SGLANG_NPU_DSV41_FUSE_DECODE
script=examples/models/deepseek-v41/scripts/run-deepseek-v4.1-flash-1214-openr1mm-256xnpu.sh
DRY_RUN=1 bash "$script"
```

Run `NUM_STEPS=2 bash "$script"` to exercise a complete update and the next rollout. Run `bash "$script"` on an idle cluster for a fresh 200-update job. Each update samples eight replies for each of 64 prompts (GBS 512). Each sequence allows 2,048 prompt tokens and 6,144 response tokens. The holdout runs every ten updates with one reply per prompt at temperature zero.

| Phase       | Configuration                                                                                                                                                                                            |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Training    | TP 1, KV CP 2, EP 32, FSDP 64, expert FSDP 8, vocabulary parallelism 128. The 128 data groups process four samples each with microbatch size one. FSDP offloads shards to the host and uses fused AdamW. |
| Rollout     | Eight colocated SGLang engines with 32 ranks each, EP 32 and attention DP 4. Decode graphs cover batch sizes 8 and 16. Prefill runs eagerly.                                                             |
| Weight sync | By default, each engine receives one dense copy per host and complete local BF16 expert projections through shared memory. Keep the engine CPU backup enabled so frozen weights survive offload.         |

This recipe uses round-robin routing to distribute 512 requests across eight engines. For batches with shared prefixes, compare `--sglang-router-policy cache_aware` on your workload. Routing changes request placement and can change sampled replies.

The recipe enables two SGLang switches before capturing the BF16 decode graphs on 910C. Both default to off outside this recipe. `SGLANG_NPU_DSV41_FUSE_SINKHORN=1` fuses the 4×4 mHC normalization. With Sinkhorn enabled, `SGLANG_NPU_DSV41_FUSE_DECODE=1` overlaps residual and shared expert computation, fuses partial RoPE, reuses attention metadata, skips padded expert rows and gathers all 40 layers of expert IDs together for routing replay. Prefill, actor training and weight synchronization use the same paths in both runs.

Run each command separately on an idle cluster. Restart the engines when changing the switches so the graphs capture the selected implementation.

```bash
# Sinkhorn alone, with cache-aware routing
SGLANG_NPU_DSV41_FUSE_DECODE=0 NUM_STEPS=4 bash "$script" --skip-eval-before-train --sglang-router-policy cache_aware

# Full decode optimizations and round-robin routing
NUM_STEPS=4 bash "$script" --skip-eval-before-train
```

To disable both kernel switches, set `SGLANG_NPU_DSV41_FUSE_SINKHORN=0`. Explicit worker settings in `RUNTIME_ENV_JSON` take precedence over shell settings.

Check that each optimizer step completes and the next rollout uses the updated weights. Compare training reward and holdout accuracy separately. `train_rollout_logprob_abs_diff` averages the absolute difference between the actor and rollout log probabilities over valid response tokens. It compares the two paths on the same generated replies.

Checkpoint writes are disabled by default. To save, set `SAVE_DIR` to a shared path and choose a fresh `EXP_NAME`. The script writes to `$SAVE_DIR/$EXP_NAME` with a default interval of 200 updates and retains one actor checkpoint. Allow space for a complete new checkpoint before the previous one is removed.

### Enable Shard P2P weight sync

Use a 910C image with HIXL and the SGLang patch from this revision on every host. Start fresh engines when changing layouts. The script sets `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1` on training and rollout workers when you pass `--use-shard-p2p-weight-sync`. Keep `FSDPTURBO_SYNC_CPU_SHM=1` for weights that require native loading, including normalization, mHC and compressor parameters.

```bash
# First run after a model, topology or image change
NUM_STEPS=4 bash "$script" --skip-eval-before-train \
    --use-shard-p2p-weight-sync --check-shard-p2p-weight-consistency

# Subsequent runs with the same layout
bash "$script" --use-shard-p2p-weight-sync
```

Look for `Shard P2P mode=unified` and `transport=hixl scatter=triton` in the bound schedule. The logged `direct_pct` uses all registered parameter bytes in one rollout replica as the denominator, including frozen weights.

For V4.1 the consistency check compares the initial publication and the first trained policy with native loading. It clears only the parameters written by the native loader before each replay, then compares fingerprints across all device parameters. Expect two `consistency_check PASSED` messages with `mismatches=0`. Exclude these checks and graph capture from steady-state timing.
