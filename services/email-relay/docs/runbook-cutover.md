# Email Relay V2 生产 Cutover Runbook

单用户、单版本、一次性迁移操作清单。**每一步都是人工检查点**：只执行你已明确授权、且已在下方确认的操作；任何结果不明（网络超时、响应丢失、状态异常）时停止，先通过只读 `GET /internal/delivery-v2/cutover` 确认实际状态，再决定下一步，绝不盲目重试。

- 服务：Cloudflare Worker `arxiv-daily-email-relay`（`services/email-relay/`）
- 公开地址：`https://mail.arxiv-daily.top`
- operator 令牌：`DELIVERY_V2_CUTOVER_TOKEN`（Worker secret，隐藏输入，不写入 argv/日志/PR）
- 所有 mutation（部署、凭据、cutover action、验证、邮件）都发生在工具之外，由你手工执行。

## 0. 准备

```bash
cd services/email-relay
npm ci
```

- 确认要部署的精确 commit SHA：`git rev-parse HEAD`（40 位 hex）。该 SHA 会成为永久 cutover build binding，之后不能静默更换。**把 `email-relay-v2-<该 SHA>` 记下来**：cutover 之后每一次发布都要继续注入这个 identity（第 9 节）。
- 确认 `IDENTITY_SECRET` 与 `TOKEN_SECRET`：前者必须长期稳定（轮换会锁定 automatic 并丢失已签发 token 的 identity），后者可轮换。
- 准备一个新的 64 位 hex 操作 ID（每次 action 一个，用于幂等收敛）：`openssl rand -hex 32`。

## 1. Preflight（只读）

```bash
npm run preflight            # 本地检查 + 远程 /health、/ready
node scripts/cutover-preflight.mjs --skip-login   # 无 wrangler 登录环境时
node scripts/cutover-preflight.mjs --check-readonly  # 静态自检（CI 亦会执行）
```

逐项确认：

- `gitHead`、`wranglerToml`、`wranglerDryRun` 必须 PASS；
- `wranglerLogin` 未登录时先 `npx wrangler login`；
- `wranglerSecrets` 必须列出全部四个 secret 名称：`RESEND_API_KEY`、`TOKEN_SECRET`、`IDENTITY_SECRET`、`DELIVERY_V2_CUTOVER_TOKEN`；
- `remoteReady` 为 **locked (503)** 是预期初始状态；若为其他失败，先修复再继续。

任何 FAIL 未解决前，不进行第 2 步。

## 2. 部署新 Worker（以 automatic-locked 启动）

```bash
npm run deploy -- --dry-run   # 只做检查并打印将要执行的命令
npm run deploy
```

`npm run deploy` 在 `services/email-relay` 下运行 `scripts/deploy-with-identity.mjs`：要求工作区干净（含未跟踪文件）、`HEAD` 是 40 位 SHA，读取线上 `GET /ready`（已绑定到别的 identity 时拒绝），然后只执行一次 `wrangler deploy --var "BUILD_IDENTITY:email-relay-v2-<HEAD>"`，不需要任何 secret。**不要运行不带 `--var` 的 `wrangler deploy`**：它会删掉 `BUILD_IDENTITY`，部署后自动邮件和验证链接全部 503，而测试邮件仍然成功（见第 8 节）。

- 部署后 `GET https://mail.arxiv-daily.top/ready` 必须返回 503 locked（新 Worker 不允许直接开放 automatic）。
- **确认点**：只读 status 显示 `phase: locked` 或 `inventoried` 之前的状态；若显示 ready，停止并调查（不允许在未完成 cutover 前 ready）。

## 3. 撤销旧 Resend 凭据（人工检查点）

在 Resend/凭据管理侧撤销旧 Worker 使用的 `RESEND_API_KEY`。撤销完成是建立跨 Worker provider fence 的前提；只有你能确认撤销事实，工具无法替你证明。

- **确认点**：确认旧凭据已失效（例如尝试一次已知会失败的调用），再继续。

## 4. 配置新凭据

```bash
npx wrangler secret put RESEND_API_KEY            # 新凭据，只交给仍锁 automatic 的新 Worker
npx wrangler secret put TOKEN_SECRET
npx wrangler secret put IDENTITY_SECRET           # 长期稳定
npx wrangler secret put DELIVERY_V2_CUTOVER_TOKEN # operator 令牌，隐藏输入
```

- **确认点**：`npx wrangler secret list` 名称齐全；不把 secret 值写入任何文件、argv、日志或 PR。

## 5. Cutover actions（每步一个 64-hex operationId，逐步确认）

只读查询：

```bash
curl -s -H "Authorization: Bearer $CUTOVER_TOKEN" \
  https://mail.arxiv-daily.top/internal/delivery-v2/cutover
```

按顺序执行（每个 action 单独确认后再发下一个）：

```bash
# 1) 盘点 legacy evidence
curl -s -X POST -H "Authorization: Bearer $CUTOVER_TOKEN" -H "Content-Type: application/json" \
  -d '{"action":"inventory","operationId":"<64-hex-1>"}' \
  https://mail.arxiv-daily.top/internal/delivery-v2/cutover

# 2) 声明 provider fence（必须精确引用 attestation 短语）
curl -s -X POST -H "Authorization: Bearer $CUTOVER_TOKEN" -H "Content-Type: application/json" \
  -d '{"action":"provider-fence","operationId":"<64-hex-2>","attestation":"old-resend-credential-revoked"}' \
  https://mail.arxiv-daily.top/internal/delivery-v2/cutover

# 3) observe 第一次：扫描 legacy evidence 并写入 audit marker（进入 sealed）
curl -s -X POST -H "Authorization: Bearer $CUTOVER_TOKEN" -H "Content-Type: application/json" \
  -d '{"action":"observe","operationId":"<64-hex-3>"}' \
  https://mail.arxiv-daily.top/internal/delivery-v2/cutover

# 4) observe 第二次：marker 观察，距上一次 ≥60 秒（seal 要求至少 2 次观察）
sleep 60
curl -s -X POST -H "Authorization: Bearer $CUTOVER_TOKEN" -H "Content-Type: application/json" \
  -d '{"action":"observe","operationId":"<64-hex-4>"}' \
  https://mail.arxiv-daily.top/internal/delivery-v2/cutover

# 5) observe 第三次：再次观察（每次间隔 ≥60 秒）
sleep 60
curl -s -X POST -H "Authorization: Bearer $CUTOVER_TOKEN" -H "Content-Type: application/json" \
  -d '{"action":"observe","operationId":"<64-hex-5>"}' \
  https://mail.arxiv-daily.top/internal/delivery-v2/cutover

# 6) seal：观察次数满足后直接进入 ready
curl -s -X POST -H "Authorization: Bearer $CUTOVER_TOKEN" -H "Content-Type: application/json" \
  -d '{"action":"seal","operationId":"<64-hex-6>"}' \
  https://mail.arxiv-daily.top/internal/delivery-v2/cutover
```

- 每个 action 响应丢失或结果不明时，用上面的只读 GET 查询实际 phase；已完成的 action 不必重发（幂等收敛于 operationId）。
- **确认点**：每步 status 中的 phase 依次为 `inventoried → observing → sealed → ready`；`seal` 前确认 observations 已达 2 次且每次间隔 ≥60 秒（达到 2 次后再次 `observe` 为幂等 no-op）；任何一步出现 `blocked`/`identity-locked` 或 binding 不一致，停止并走第 8 节。

## 6. Readiness 确认

```bash
curl -s https://mail.arxiv-daily.top/ready
```

必须返回 200，且 `automatic: "ready"`、`phase: "ready"`、`readyGeneration > 0`、`buildIdentity` 与第 2 步部署的 SHA 一致。

## 7. 工具外人工验证

- 触发一次验证邮件（插件设置页或 `/v1/verify/start`），打开 magic link 获取 device token，填入插件；
- 用插件发一封测试邮件，确认收件与内容正确；
- 确认 `delivery-state.json` 与插件侧无重复/阻断状态。

## 8. 异常与恢复

- **部署后自动邮件或验证链接 503、`/ready` 为 503**：先看 `curl -s https://mail.arxiv-daily.top/ready` 里的 `reason`（只有名字，不含值）。`build_identity_missing`：`BUILD_IDENTITY` 缺失或格式不对（典型原因是运行了裸 `wrangler deploy`），用 `npm run deploy -- --identity email-relay-v2-<第 0 步记录的 SHA>` 重新部署；`runtime_not_configured`：缺少 binding、secret 或 var；`cutover_locked`：identity 或 `IDENTITY_SECRET` 与永久 binding 不一致，或状态不可读，按下一条处理。注意此时**测试邮件仍会成功**，不能用它验证部署。
- **任何 fail closed**（`identity-locked`、binding 不匹配、marker 不一致、结果不明）：停止所有操作，只读查询 status 与 `/ready`，记录现场，按 fix-forward 修复（如重新注入正确 build identity、repair action），不盲目重试 mutation。
- **恢复**：所有恢复路径都以只读 status 判定为先；不能通过状态确认的操作一律视为未完成，需要你重新授权。
- **回滚**：不支持自动 rollback；旧 Worker 的凭据已撤销，恢复的唯一路径是 fix-forward 完成 cutover。

## 9. cutover 之后发布新代码

`BUILD_IDENTITY` 只标识 cutover 时绑定的“协议/ledger 世代”，不是每次代码发布的 SHA：binding 是永久的，之后任何不同的 identity 都会让 status、readiness、token 签发、automatic 授权和所有 cutover action（包括 `repair`）全部 locked，也没有重新绑定的动作。所以发布新代码时继续注入**第 0 步记录的 identity**：

1. 提交代码，`services/email-relay` 下 `npm test && npm run typecheck`，工作区保持干净。
2. `npm run deploy -- --dry-run`。线上 `/ready` 已绑定到别的 identity 时脚本会拒绝，并打印要传给 `--identity` 的值；`/ready` 读不到（locked 或不可达）时它也会拒绝自动选取新身份，此时必须显式传入第 0 步记录的值。首次部署且线上尚不存在时，显式传入本次选定并记录的 identity。
3. `npm run deploy -- --identity email-relay-v2-<绑定的 SHA>`。
4. 验证：`GET /ready` 返回 200，`automatic: "ready"`，`buildIdentity` 仍是绑定值、`readyGeneration` 不变；再确认一次**自动路径**（下一次日报，或带 `arxiv-daily:auto:` key 的真实投递），不要只发测试邮件。

绑定的 SHA 之后不再对应已部署的代码；要查线上跑的是哪个版本，用 Cloudflare 的 deployment/version 记录和 git tag，不要看 `/ready` 的 `buildIdentity`。换绑（新的 identity）等于新的 cutover 世代，是一次设计变更，不属于本 runbook。

## CI 边界

CI（`.github/workflows/email-relay.yml`）只执行测试、typecheck 和 Wrangler `--dry-run`，并运行 `cutover-preflight.mjs --check-readonly` 证明 preflight 脚本只读。任何 CI 步骤都不部署（`scripts/deploy-with-identity.mjs` 只由操作者在本地运行，其测试使用注入的假命令）、不读写生产 KV、不调用验证/投递端点。
