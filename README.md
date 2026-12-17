# Private Kernel Gen v0.1 (`pkgen`)

离线生成器：从模型定义 / ATen 图出发，发现 Twist 公共算子闭包之外的私有算子（如 Qwen3 的 per-head q/k RMSNorm + NEOX rope），并生成与 `twist`（分支 `twist-op-race`）`deploy_policy/dense_llm/sub/<variant>/` 完全同构的 **Private Op Package**。

生成器自身只跑在离线 Python（torch / SymPy 生态可用）里，**不进 Twist Runtime、不新造 IR / 调度接口**；产物就是 CPU 喂任务链能直接消费的 `(graph handle, views)` 资产：twist-graph v1 图、私有 `op_id64` 闭包、静态 `SubPolicy` 记录、A 侧 commands handler、私有 `.cu/.h` 与模型准入表。

## 事实源（不写死魔法数字）

`pkgen/twist.py` 直接从 twist 头文件解析所有身份：

| 事实 | 解析来源 |
|---|---|
| 公共算子族号 `KRT_OP_*`、部署私有域 `KRT_DEP_*` | `sdk/include/kruntime/krt_op_registry.h` |
| dtype 闭门枚举 `KRT_DTYPE_*` | `sdk/include/kruntime/krt_op_id64.h` |
| 公共闭包 `kSupportedOps[]` 及顺序 | `deploy_policy/dense_llm/contracts/supported_ops.h` |
| 现有子策略 prefix（防撞号） | `deploy_policy/dense_llm/sub/<v>/<v>_ops.h` |

私有身份编码：`opid = [域:8] | [槽:24] << 32 | dtype:8`，槽 = `(sub-policy prefix << 8) | family-local counter`。`qk_norm` 的 `qk_norm_rope`：prefix 1、counter 0 → slot `0x100`、family `0x02000100`、opid `0x0200010000000003`（BF16）。

## 流水线

```
模型定义(torch.nn.Module) ──examples/tiny_model.py
        │  torch.export
        ▼
ATen 图 (pkgen/atengraph.py)  ── 35 个 call_function 节点
        │  pkgen/discovery.py
        ├─ 公共族匹配 : aten.linear → Linear（2 处）
        ├─ 复合模式识别: 两个 per-head rms_norm 锚点 → neg/cat/mul/add 旋转 → 收束在 rope 的 add sink
        │                body = 18 节点（归一 + 旋转），prep = 7 节点（cos/sin 行查表与广播，核内完成）
        ├─ layout plumbing: view/slice/reshape/输出打包 cat
        └─ 未覆盖区域 → unknown_region（不静默吞掉）
        ▼
GapRecord(pattern="qk_norm_rope", composable=False, reason=公共闭包无 per-head q/k RMSNorm，
          weight-free 的 KRT_OP_ROPE 无法吸收 norm, suggested_recipe="qk_norm_rope")
        │  规格映射 (pkgen/spec.py + specs/*.yaml)
        ▼
VariantSpec ── pkgen/recipes/qk_norm_rope.py（配方：核 .h/.cu + A 侧 command case + 语义参考实现）
        │  pkgen/emit.py
        ▼
out/dense_llm/sub/<variant>/            ← 与 twist 子策略目录一一对应
  ├─ <variant>_ops.h          闭包 = 公共族 ∪ 私有 opid + 一排 static_assert
  ├─ <variant>_policy.h       静态 SubPolicy 记录（claims / call_sequence / closure / models.yaml / flags）
  ├─ <variant>_commands.cpp   A 侧 handler：公共族委托 plane，私有族填 desc 走 HostNodeCommand::execute
  ├─ <op>.h / <op>.cu         私有核（BF16、8 warps/block、double 累加、NEOX half-split、越界 position 返回）
  ├─ graphs/graph_{prefill,decode}.graph   twist-graph v1：`module 2 <variant>` + 两模板（层链 + epilogue）
  ├─ models.yaml              准入行（arch / fingerprint）
  ├─ REGISTER.txt             两处注册表 + CMake 的追加行
  └─ pkgen_manifest.json      生成指纹：opid 表、闭包、spec/recipe sha256、twist HEAD
```

## 用法

```bash
cd private_kernel_gen
PYTHONPATH=. python3 -m pkgen.cli discover                      # torch.export → out/discovery_report.json
PYTHONPATH=. python3 -m pkgen.cli generate --spec specs/qk_norm.yaml   # 产出 Private Op Package 到 out/
PYTHONPATH=. python3 -m pkgen.cli verify   --spec specs/qk_norm.yaml   # host 侧门禁
python3 -m pytest -q                                            # 21 个测试（函数级 + 意图级）
```

## 门禁与已验证事实（external facts）

`verify` / `pytest` 的判据全部取外部可复核事实，不信任生成器自述：

1. **头文件编译**：`g++ -std=c++17 -fsyntax-only` 编译生成 `<variant>_ops.h` / `<variant>_policy.h`（对 twist 自己的 `kruntime` 头）；一排 `static_assert` 钉死 opid/family/slot/域/dtype 基线、公共族号不漂移、私有 family 不遮蔽闭包内公共族、被替换的公共 `Rope` 不在闭包内。
2. **负向量**：把生成的 opid 基线改成错值 → 编译必须失败（`static assertion failed`）。
3. **真实 `graph_loader` 接收**：`twist/kernel/fiber/graph_loader.cpp` 用生成的 `k<Variant>Ops` 闭包解析 `graph_prefill.graph` / `graph_decode.graph` 成功。
4. **真实 `graph_loader` 拒载**：同一图只给公共 `kSupportedOps` 闭包 → 拒载，错误串带未补零的私有身份 `0x200010000000003 ... is not in the deployment closure`（v2 变体为 `0x200020000000003`；v1 闭包也拒 v2 的图）。
5. **round-trip 结构等价**：用真实 loader 的 `dump`（module/templates/nodes/edges/bindings）比对，生成图与 twist 手写 `sub/qk_norm/graphs/graph_{prefill,decode}.graph` **逐字节相同**；生成的 `qk_norm_commands.cpp` 去掉注释后与手写版代码行完全一致；`.h/.cu` 仅注释与换行缩进不同。
6. **第二变体是独立身份**：`specs/qk_norm_v2.yaml` 不填 prefix → 自动分配 prefix 2，opid `0x0200020000000003`，编译/解析/拒载门禁全过，且与 v1 互不认。
7. **语义参考对拍**：`pkgen/recipes/qk_norm_rope.py::conformance_reference` 与逐元素朴素实现（GQA/MHA 多组几何）、`examples/tiny_model.py` 的 PyTorch 分解三方一致；v heads 逐位不变；错误几何显式抛 `ValueError`。
8. **nvcc 实编译（只编不跑）**：`nvcc -std=c++17 -O2 -arch=sm_80 -c qk_norm_rope.cu` 通过（CUDA 12.9.86），产出 `.o` 内含 `.nv_fatbin` 设备镜像；`qk_norm_v2` 同样通过。
9. **commands TU 实编译**：`g++ -std=c++20 -fsyntax-only <variant>_commands.cpp` 对 twist 真实 `dense_host_plane.h` + CUDA 头通过（twist host 侧是 C++20）。

### 本机 CUDA 工具链（非系统安装，用户目录自持）

- nvcc/ptxas/cicc/nvlink：`~/.local/cuda_nvcc/12.9.86/`（NVIDIA 官方 `cuda_nvcc` redist 包）
- 头文件：`pip install --user nvidia-cuda-runtime-cu12 nvidia-cuda-cccl-cu12`（`cuda_runtime.h` / `cuda_bf16.h` / `nv/target`）
- `Validator` 自动发现上述位置；也可用 `PKGEN_NVCC` / `PKGEN_CUDA_INCLUDE` 显式指定。找不到工具链时 `verify` 打印 `[SKIP]`，不误报失败。

## 硬约束的落点

- **KV 只接接口**：私有核与 command case 只读 `p.private_op_view()` 的 `DenseTensors`（`qkv / w_q_norm / w_k_norm / cos_sin / position_ids`）与 `DenseGeom`（heads/head_dim/eps），不碰 `k_cache/v_cache/kv_slots`、页几何或 slot 映射；`store_kvcache / attention_core` 仍由 plane 委托。缺字段走 `p.refuse_family(node, family)` 显式拒绝。
- **错误归因**：manifest 记录 spec/recipe sha256、twist HEAD 与闭包；ops 头的 `static_assert` 与 loader 的 hex 拒载让身份/闭包漂移在编译或装载期就炸，不静默替换；发现阶段的未覆盖区域以 `unknown_region` 记录而非丢弃。

## 尚未覆盖的门禁（如实声明）

- **只编不跑**：本机无 GPU，核未在设备上执行；设备语义由参考实现对拍 + 与手写样板同构 + nvcc 实编译保证。
- 未做 twist 整仓 CMake 构建/链接（`REGISTER.txt` 的注册行尚未落进 twist 仓，`.cu` 与 `commands.cpp` 单独编译通过，未与 DLL 链接）。
- 已实现的配方只有 `qk_norm_rope` 一族；发现器对未知区域诚实报 `unknown_region`。