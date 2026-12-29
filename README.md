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
out/dense_llm/families/<variant>/      ← 与 twist 模型族目录一一对应
  ├─ <variant>_ops.h          闭包 = 对 SDK 默认集的**引用** ∪ 本族**自带**的私有 opid + 一排 static_assert
  ├─ <variant>_policy.h       静态 AttentionPolicy 行（claims / call_sequence / closure / qualified.yaml / flags）
  ├─ <variant>_commands.cpp   A 侧 handler：默认集族委托 plane，私有族填 desc 走 HostNodeCommand::execute
  ├─ <op>.h / <op>.cu         私有核（BF16、8 warps/block、double 累加、NEOX half-split、越界 position 返回）
  ├─ graphs/graph_{prefill,decode}.graph   twist-graph v1：`module 2 <variant>` + 两模板（层链 + epilogue）
  ├─ qualified.yaml           准入行（arch / fingerprint），policy 行指向它
  ├─ models.yaml              同一份准入行的别名路径（twist 族目录约定）
  ├─ CMakeLists.txt           本族自带的构建单元（families/CMakeLists.txt 按 glob 收）
  ├─ REGISTER.txt             两张表的追加行（数据表 + 命令表）
  └─ pkgen_manifest.json      生成指纹：opid 表、闭包、spec/recipe sha256、twist HEAD
```

## 用法

```bash
cd private_kernel_gen
PYTHONPATH=. python3 -m pkgen.cli discover                      # torch.export → out/discovery_report.json
PYTHONPATH=. python3 -m pkgen.cli generate --spec specs/qk_norm.yaml   # 产出 Private Op Package 到 out/
PYTHONPATH=. python3 -m pkgen.cli verify   --spec specs/qk_norm.yaml   # host 侧门禁
PYTHONPATH=. python3 -m pkgen.cli bootstrap --plan deployments/protein_fold.yaml  # 新 policy 根族谱草案
python3 -m pytest -q                                            # 32 个测试（函数级 + 意图级）
```

## 第二个 policy 根：ESMFold / protein_fold（族谱草案）

规则（已确认）：**公共有 → 用公共；公共没有 → 在 policy 下开新策略**。单个融合缺口开 `sub/<variant>/`（qk_norm 属于此类），成片闭包缺口单开 policy 根（ESMFold 属于此类，`deploy_policy/protein_fold/`）。

`bootstrap` 把这个判断机械化：`deployments/protein_fold.yaml` 是一张**手写分类表**，族谱里 89 种 ATen 必须逐一归类，**未分类即报错**（不允许"默认当私有算子"这种静默兜底）。分流结果：

| 桶 | 数量 | 含义 |
| --- | --- | --- |
| `reuse` | 1 | 已在公共闭包（`Linear`），直接复用，绝不重新生成私有算子 |
| `new_public` | 35 个调用 → **30 个新公共族** | policy 根自己的闭包要补的原语（LayerNorm/Softmax/MatMul/Compare…） |
| `plumbing` | 19 | 只改形状布局（view/slice/permute/cat/…），由张量视图消化，无核 |
| `export_artifact` | 16 | functionalize/导出残留（`copy_`/`lift_fresh_copy`/`_assert_*`/`to.dtype`…），不得进入生成 |
| `needs_template` | 9 | 常量与索引生成（arange/linspace/zeros/one_hot…），落 plane 或 init 期算子 |
| `unrepresentable` | 8 | 主机侧或数据相关（`item`/`nonzero`/`sym_size`/标量比较残留），必须提出图外 |
| `private_candidate` | 1 | 复合体（`einsum`），必须先识别收缩模式再谈融合 |

产出（`out/protein_fold/`）：`contracts/supported_ops.h`（新闭包，含复用族的**同一公共身份** `Linear = 0x0000000200000003`）、`patches/patch_krt_op_registry.txt`（`KRT_DEP_PROTEIN_FOLD = 5` + 30 条 `KRT_OP_* = 64..` 的补丁行，**不自动应用**：全局身份要人合）、`patches/pkgen_provisional_ids.h`（离线编译门禁用）、`plan.json`、`REGISTER.txt`。

## 与 twist 新架构（SDK 默认集 + 族引用/自带）的对齐

twist 把算子归属重画成两层：**部署默认集**（`deploy_policy/<dep>/contracts/supported_ops.h`，dense_llm 是 6 个公共族）与**模型族**（`deploy_policy/<dep>/families/<name>/`）。模型族对默认集只有两种动作——**引用**（`kSupportedOps[i]`）或**自带**（`krt_make_private_op_id` 在本部署私有域里铸一个 opid），不再各自复制一份完整闭包。

生成器据此改了四处，都是"对准事实源"而不是新增语义：

1. `pkgen/twist.py`：默认集从 `contracts/supported_ops.h` 读，**命名空间也从该头文件读**（`twist::dense`，不写死）；族前缀从 `families/*/*_ops.h` 的 `k<X>Prefix` 读；族 flags 的合法名字从 `families/attention_policy.h` 的 `AttentionPolicyFlag` 读（枚举值支持 `0u` / `1u << 0` 这类表达式）；发射器依赖的 `krt_ops_unique / krt_ops_owned_by / krt_op_is_private / krt_op_domain / krt_opid_slot` 若在 `kruntime` 头里找不到就直接报错，而不是发出一份编不过的头。
2. `pkgen/emit.py`：输出目录 `sub/` → `families/`；闭包里公共族写成 `kSupportedOps[i]`（引用），私有族写成 `krt_make_private_op_id(...)`（自带）；策略行类型 `SubPolicy` → `AttentionPolicy`；`models.yaml` → `qualified.yaml`（policy 行指向它）+ 同内容的 `models.yaml`；新增本族自带 `CMakeLists.txt`。
3. `pkgen/validate.py`：编译门禁与 `graph_gate` 的路径随目录改；`stage_validation_headers` 改为布置 `contracts/supported_ops.h` + `families/attention_policy.h`。
4. `REGISTER.txt`：从"两表 + 中央 CMake 两行"变成"两张表"（本族 CMake 随包发布，`families/CMakeLists.txt` 靠 glob 收，中央清单不再点族名）。

图侧也变了一处（twist "几何与图路径由 asset 定"）：`bind` 行不再带 `(N, K)` 词，只留 plane/weight/bias-slot。`specs/*.yaml` 已同步，往返比对因此重新逐字节相同。

**矩阵面是占位符，不是常量。** 同一族的 `(M, N)` 逐节点不同（qkv 2048×1536、o 1536×1536、gate_up 17920×1536、down 1536×8960、lm_head 151936×1536），所以它们不可能写进图：twist 在绑定期从载入的权重块解出 `m/n`（`dense_resources.h::bind_linear → slab_matrix_dims`），并用 `slab.elems == m*n` 校验；`dense_tensors.cuh` 的绑定词注释直接写明"<family> <in> <out> <w> [bias]；不接受形状字段"。生成器因此分两层处理：

- **发射层**：`BIND_ARITY` 钉死每个族的词数（Linear 4 或 5，FusedAddRmsnorm 3），多一个词就报错，报错文案指向"矩阵面是绑定期占位符"。
- **声明层**：spec 里每个 Linear 节点必须写 `shape: [out, in]`，但它只进 `pkgen_manifest.json` 的 `shape_expectations` 当作**待核对断言**（换 checkpoint 时形状变了会被抓出来），绝不进图。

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
10. **新 policy 根闭包头可编译**：`g++ -std=c++17 -fsyntax-only -include patches/pkgen_provisional_ids.h contracts/supported_ops.h` 通过；负向量把 `KRT_OP_RELU` 改成 `KRT_OP_RELU_TYPO` → 必须编译失败（证明该门禁不是空过）。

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
- `pkgen bootstrap`（protein_fold 族谱）还是旧口径：它把缺口算成"30 个新公共族 + 全局注册表补丁"。在"SDK 默认集 + 族引用/自带"下这些缺口应分成**进默认集**（LayerNorm/Softmax/MatMul 这类跨族通用）与**族自带**（protein 特有的 triangle attention/IPA/einsum 收缩），目前尚未拆分。
- `protein_fold` 目前只有**族谱与闭包骨架**：30 个新公共族还没有核或委托实现，`sub/<variant>/`、图、私有配方都未生成；`KRT_DEP_PROTEIN_FOLD=5` 与族号 64..93 只是补丁草案，需要与 registry 的并发改动对账后再合。

## twist 侧的三个补丁（`twist_patches/`）

`twist_patches/000{1,2,3}-*.patch` 是提交给 twist 的 `git format-patch`，基线
`twist-op-race @ 27a70e0`：

```sh
cd twist && git am ../private_kernel_gen/twist_patches/*.patch
```

- **0001 head_dim 单求解器**：`AttentionPolicy` 增 `seat_head_dim`，
  `verify_policy_seat()` 在 geom 定稿后唯一校验一次 —— policy 只接受 config 派生的
  形状，选错族就带两个数字拒绝装载。
- **0002 给 gelu_unary 发号 43**：`families/gpt_neox` 的闭包早已按 43 钉基线，
  公共注册表却缺这个号，导致凡 include 到族聚合头的 TU 都编译不过。
- **0003 callgraph DSL**：`families/callgraph_dsl.h` + `devtool/callgraph/`。作者写
  `chain()`，id/边/topo/bind 全推导；两种链形（`residual` 六族、
  `parallel_residual` gpt_neox），`--check` 要求七族 14 个图**逐 token 相同**，
  `--selftest` 给负向量。

`tests/test_twist_seat.py` 跑 0001 的向量：twist 检出未合补丁时 SKIP（不是 PASS），
合了才真正跑。`--check`/`--selftest` 的实测数字记在 `twist_patches/VERIFY.txt`。

## 按 twist 2026-12 布局生成（默认路径）

`bootstrap` 默认 `--layout twist`，产物是 twist 那个布局的镜像，不是我们自创的形状：

```sh
python3 -m pkgen.cli bootstrap --plan deployments/protein_fold.yaml --out out/protein_fold_twist
python3 -m pkgen.cli check-contract --deploy-policy out/protein_fold_twist/deploy_policy --deployment protein_fold
```

| 位置 | 内容 | 为什么是它 |
| --- | --- | --- |
| `contracts/supported_ops.h` | 全闭包 opid 数组 + 计数 | twist 的闭包契约只有这一处 |
| `families/<fam>/{ops.h,policy.h,commands.cpp,CMakeLists.txt}` | 一行策略、一族闭包、一个命令实现 | `families/CMakeLists.txt` 靠 glob 找目录，族不点族名 |
| `families/<fam>/{qualified.yaml,registry.yaml}` | 注册与合格声明 | 模型匹配走 arch 表，不走代码 |
| `families/family_policies.h`、`plugin/attention_commands.cpp` | 两个注册点 | 少一个就是"策略存在但没有命令"的运行时炸点 |
| `families/attention_policy.h` | 数据侧接口的**带指纹副本** | twist 没给公共的家，副本 + 指纹比相对路径能活 |
| `graphs/SEGMENTATION.md` | 无图的理由与切图约束 | 生成器不造拓扑 |

编译门：`contracts/supported_ops.h`、`families/<fam>/<fam>_ops.h`、`families/<fam>/<fam>_policy.h`
三份各跑一次 `-fsyntax-only`，配 `patches/pkgen_provisional_ids.h` 顶替未合并的注册表补丁。

判据在 `tests/test_twist_layout.py`（8 条）：族目录齐备、`resolve_ops` 不许给已有族二次发号
（`LayerNorm` 必须复用 `KRT_OP_LAYERNORM=25`）、契约与闭包数量一致、不造假图、
两个注册点都指向该族、部署根缺 host 骨架时 `FATAL_ERROR`、三份头能编、`check_contract_copy`
能判出 stale。twist 检出不在时这些测试 SKIP 而不是 PASS。

## 第二个部署：ViT

```sh
PYTHONPATH=. python3 examples/vit_probe.py            # 真实 ViTModel -> out/vit_discovery_report.json
python3 -m pkgen.cli bootstrap --plan deployments/vit.yaml --out out/vit_twist
```

77 个 call_function 节点、18 种 ATen 目标，分成 8 个 op family（+ 复用 Linear）：

| 分桶 | 内容 |
| --- | --- |
| reuse | `linear` ×13 → `Linear` |
| 按名复用已有号 | `layer_norm`→`KRT_OP_LAYERNORM=25`、`gelu`→`KRT_OP_GELU_UNARY=43`（不是 `GELU=21`，那是 GeGLU 的拼接行版） |
| new_public | `Add`、`Compare`、`Concat`、`Conv2d`、`Sdpa`、`Tanh` |
| plumbing | unsqueeze / transpose / view / reshape / expand / flatten / select |
| export_artifact | `dropout`（eval 恒等，进图只是导出残留） |
| needs_template | `arange`（位置 id 是初始化期常量表） |

**关键判断：`scaled_dot_product_attention` 不复用 `AttentionCore`。** ViT 是双向全注意力、无 KV cache、无 causal mask，而 `AttentionCore` 是带 cache 的融合 decode/prefill 算子。拿它套 ViT 要么塞一个空 cache 假装在 decode，要么把双向注意力说成因果——负向量过不了，所以按"语义不同就开新策略"发 `KRT_OP_SDPA`。这也正好守住"KV 只接接口"：ViT 这条路径根本不碰 KV。

## 发号账本 `deployments/op_ledger.yaml`

Twist 的 op 号是全局身份，但每份计划是单独写的。两个计划各自从 `family_number_base` 起"发下一个空号"就会撞：蛋白折的 `Clamp=65` 和 ViT 的 `Concat=65` 是同一个 id 两个算子，而两边永远不互相 include，编译期不会报。

所以发号不再是计划内的动作：`resolve_ops` 的查找顺序是 **twist 注册表 → 账本 → 发新号**，账本记下每个族拿过的号，后一个部署复用而不是再发一个。ViT 因此拿到 `Add=64`、`Compare=66`（蛋白折已发）和 `Concat=93`/`Conv2d=94`/`Sdpa=95`/`Tanh=96`（新发，`next` 已到 97）。合并补丁时按账本合并，一次就够。

## 第三个部署：DeepSeek-V3 的 MLA 段

```sh
PYTHONPATH=. python3 examples/deepseek_mla_probe.py     # 只导 attention 段
python3 -m pkgen.cli bootstrap --plan deployments/deepseek_mla.yaml --out out/deepseek_mla_twist
```

只切 attention，不切整个模型：整模型实测 342 节点 / 54 种 ATen，里面混了 MoE 路由
（`topk`/`sort`/`histc`/`scatter_floor_divide`/`diff`）——那是控制流，归"提升出图"，
不进清单也不发号。attention 段单独导出是 81 节点 / 24 种 ATen。

**它打穿的是一条几何承诺**：`SdkStoreKvDesc` 写着 `kv_width == heads_kv * head_dim`，
而 MLA 的缓存一行是 latent（`kv_lora_rank 16 + qk_rope_head_dim 8 = 24`），
`heads_kv*head_dim` 是 `4×16=64`，任何 head 数都对不上。所以这族写 cache 只能走
公共的 `KRT_OP_FUSED_MLA_KV_WRITE=19`，不许走 `KRT_OP_STORE_KVCACHE=5`。

这条现在由 `pkgen/kv_face.py` 判，两个方向都判：

| 声明 | 写 op | 结果 |
| --- | --- | --- |
| latent 24 | `StoreKvcache` | 拒：`SdkStoreKvDesc` 的几何承诺无法承载 |
| latent 24 | `FusedMlaKvWrite` | 放行 |
| 8×128 | `StoreKvcache` | 放行 |
| 8×128 | `FusedMlaKvWrite` | 拒：假声明 |

判据外部可复核：左边是 twist 头文件里的原话，右边是 gap 的退出码，不靠记忆。

op 账：9 个族，**7 个复用账本号**（`Add=64` `MatMul=76` `Mul=77` `Pow=79` `Softmax=87`
`Sub=90` `Concat=93`），只新发 `RSqrt=97`、`ReduceMean=98`——twist 只有 `ReduceSum`，
RMSNorm 的 `mean(dim=-1)` 得单开一族。

`use_default_artifacts: true` 是显式开关，不是隐式默认：只把**清单里真实存在**的
导出残留（`_assert_tensor_metadata` / `to.dtype` / `contiguous`）并进 artifact 桶，
扩进来的每一条都会打印；清单里没有的不会被硬塞（否则就是"分类了但不存在"，和
"存在但没分类"是同一类谎）。

### 顺带发现：同一个模型，两种闭包

整模型导出里 MLA 走的是 `aten.scaled_dot_product_attention`；单独导出 attention 模块时
（`_attn_implementation` 为 None，走手写路径）是 `matmul + softmax + matmul`。
**闭包取决于 attention dispatch，而不只取决于架构**——所以部署清单必须钉住导出路径，
否则同一份计划在另一台机器上会得到另一套算子。
