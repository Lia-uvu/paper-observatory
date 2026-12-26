# Observatory

`observatory/` 是院子里的独立公共观测设施：从外部公开来源收集结构化材料，保存来源与
时间证据，并按领域生成可检索的观测记录和报告。它有自己的数据库与发布边界，不使用
Neroli 作为数据库，也不存放任何私人房间的内容。

## 架构

```text
source adapter
  -> shared normalized item cards + versions + FTS
  -> domain membership / namespaced tags
  -> semantic + tag graph -> recursive Leiden tree
  -> time-bounded snapshots -> lineage/change material
  -> instance workbench renderer
  -> curator -> submission validation -> atomic report/database write
```

- `engine/` 只放可跨观测对象或领域复用的机制。
- `instances/<object>/` 按观测对象隔离生命周期与数据库。
- 一个 instance 可以有多个 `domains/<domain>/`；共享 raw item，但 query hit、
  taxonomy、筛选状态、抓取水位与报告都必须带 domain scope。
- instance 负责真实 source adapter、事件时间字段、workbench renderer 与 curator
  contract；不要为想象中的来源预造空 adapter。

纵向分层（由 `tests/test_architecture_invariants.py` 以 AST 硬性校验水平域隔离、纵向依赖纯度与未定义符号）：

| Vertical Layer | Modules | Rule |
|---|---|---|
| **Green · `PURE_CORE`** | `models`, `salience_core`, `submitcheck`, `tagging`, `treesnap_core` | 纯计算与排版。禁止导入 `INFRA_CORE`、任意域/编排模块，以及 `sqlite3`/`urllib`/`http`/`requests`/`httpx`/`socket`/`subprocess`/`shutil`/`pathlib`/`os`。 |
| **Red · `INFRA_CORE`** | `config`, `db` | 配置与 SQLite/迁移单出口。禁止导入任何域或编排模块。 |
| **Gray · `ORCHESTRATORS` & Domain Glue** | `cli`, `curation` 及 `ingest` / `index` / `midlayer` 域模块 | 负责把 `INFRA_CORE` 与 `PURE_CORE` 接起来；重逻辑尽量抽入 `PURE_CORE` 黑盒单测。 |

当前真实 instance 是 `papers`，使用一个共享 `papers.db`；当前聚焦单一 domain
`interp`（causal、mechanistic 与 behavioral/output-level interpretability）。抓取和确定性初筛
不为每篇论文调用模型。

## 目录地图

```text
observatory/
├── AGENTS.md
├── engine/                                      通用卡片、索引、树、中期层与运行机制
│   └── src/observatory/renderers/               真实 instance kind 的 renderer
├── instances/papers/                            共享论文 instance 与 papers.db
│   ├── domains/interp/
│   ├── workbench/<domain>/                      curator 的事实材料
│   └── reports/<domain>/                        通过验收的 curator 正文
├── bin/observatory                              CLI 入口
└── tests/                                       engine 与真实 domain 契约测试
```

## 数据与证据边界

- 默认输入是公开来源；不读取或保存任何私人工作区或私人房间内容。
- 保留 source、fetched time、first published、updated、instance/domain first seen；
  不把“首次发现”写成“首次发表”。
- `headline` / `content` 是通用卡片契约；arXiv adapter 映射为 title / abstract。
- PDF 暂不下载；abstract-screened 与以后 full-text-checked 的证据级别不得混写。
- taxonomy 是确定性候选规则，不冒充人工或模型确认。
- ingest 默认确定性且不调用模型；模型分析只能作为可选、有审计的阶段。
- 论文只存一份；query hit、taxonomy 与 candidate/included/excluded 状态带 domain scope。
- embedding 按 item content hash 缓存；内容变化后才重新计算。

## 树、时间与报告规则

- embedding kNN 是连通骨架，namespaced tag 共现提供领域结构；递归 Leiden 只在相对
  重连零模型显著时继续切分。
- cluster ID 是每次重建的派生产物；跨期身份只能由 snapshot member overlap/lineage
  判断，不能按编号直接比较。
- 外部活动由 instance 配置的 `event_time_field` 定义；split、merge、rename 只是
  lineage/topology 注记，不能自己宣布外部事件或趋势。
- `workbench/` 是模型工作材料，不能当周报发布。
- `reports/` 只放通过 instance contract 与通用 artifact gate 的 curator 正文；
  不含 watchlist。
- 周报每期从当前窗口事实与周树白纸重写，不读取上期 prose 续写。
- curator 只有产生新鲜 `submission.json` 并通过同一 validator 复验才算成功；
  stdout、exit code 0 或直接写 reports 都不算。
- `curation_runs` 保存模型、prompt、stdout/stderr、submission 与错误审计。

## 安装

依赖放在项目自己的虚拟环境，不引用 Bedrock/Neroli 的私有路径：

```sh
cd path/to/observatory
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

`.env` 配置 OpenAI-compatible embedding endpoint。

## 常用操作

```sh
cd path/to/observatory
./bin/observatory init instances/papers
./bin/observatory fetch instances/papers interp
./bin/observatory retag instances/papers interp
./bin/observatory tree instances/papers interp --until 2026-12-04 --backfill-weeks 5 --report
./bin/observatory salience instances/papers interp
./bin/observatory ignore instances/papers interp c0004 c0005
./bin/observatory unignore instances/papers interp c0004
./bin/observatory ignored instances/papers interp
./bin/observatory pin instances/papers interp c0095
./bin/observatory unpin instances/papers interp c0095
./bin/observatory pinned instances/papers interp
./bin/observatory workbench instances/papers interp --days 7 --write
./bin/drive-pack.sh push
./bin/observatory curate instances/papers interp --days 7
./bin/observatory weekly instances/papers
./bin/observatory search instances/papers 'activation patching' --domain interp
```

- `tree` 建 domain tree 并保存时间 snapshot；首次可回放若干周建立 lineage baseline。
- `workbench` 重建本期树并生成事实材料，不调用 curator。
- `curate` 启动 curator；只有 `./submit` 产物复验通过才落报告。
- `weekly` 对所选 domains 依次执行 fetch、tree/workbench、curator、验收与原子写入。

旧 schema 只通过显式迁移升级：

```sh
./bin/observatory migrate instances/papers
```

迁移前必须备份、递增 `PRAGMA user_version`，并在数据库旁留下版本备份；普通 `fetch`
不得静默迁移。

## 验证

push 前必须跑本地门禁（由 `.git/hooks/pre-push` 硬校验）：

```sh
./bin/gate.sh
```

`tests/test_architecture_invariants.py` 除 AST 架构约束与 schema 同步外，也校验公开仓边界（禁止被追踪的私有路径、secret 与本机绝对路径）。

**红区与锁定测试**：
- 锁定测试：`tests/test_architecture_invariants.py`、`tests/test_database.py`（不得删除或削弱现有断言，`check_gate.py --strict-contracts` 会拦截净负增减）。
- 红区路径（改动后须按 [.github/verify-rubric.md](.github/verify-rubric.md) 对 `git diff` 做独立只读 Verify 并盖章）：
  - `engine/src/observatory/db.py`、`engine/src/observatory/config.py`、`engine/src/observatory/submitcheck.py`
  - `engine/migrations/`
  - `bin/drive-pack.sh`、`bin/gate.sh`、`scripts/check_gate.py`
  - `.gitignore`、`.github/workflows/`
  - `tests/test_architecture_invariants.py`、`tests/test_database.py`

```sh
python3 scripts/check_gate.py --stamp-verify --note "<summary>"
python3 scripts/check_gate.py --check-ready
```

直接跑单测可用：

```sh
.venv/bin/python -m unittest discover -s tests -v
```

Thank you to arXiv for use of its open access interoperability.
