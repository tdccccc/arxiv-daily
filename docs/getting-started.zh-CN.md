[English](getting-started.md) · 简体中文

# 新手教程

在 Obsidian 里跑通第一份 **日报（Daily report）**，再按需打开定时与邮件。

产品总览见 [中文说明](README.zh-CN.md)。下面的分步教程以 **Obsidian 插件**为主；不使用 Obsidian 时也能从同一套日报与阅读流程开始。

## 选择使用入口

| 入口 | 开始方式 |
|---|---|
| Obsidian 桌面插件 | 安装并启用插件，按下方步骤设置 |
| 独立浏览器工作台 | `npm install -g arxiv-daily && arxiv-daily ui`；见[工作台指南](workbench.zh-CN.md) |
| DSH | `dsh plugin --profile web add dsh-arxiv-daily`，重启 DSH，再点击左栏“设置”上方的 `arxiv-daily`；见[安装与升级](../extensions/dsh-arxiv-daily/README.zh-CN.md) |

独立工作台首次打开时，配置保存目录、模型、arXiv 分类和研究主题。**设置修改后自动保存**：开关和下拉选择立即保存，文本输入稍停后保存，底部显示保存进度或错误。“完成”、× 和 Esc 会等待保存完成再关闭；失败时可重试，或明确放弃未保存的修改。关闭“每日发现”后，再打开设置仍保持关闭。完成首份日报后，是否开启自动日报由你决定。

左侧是日历与筛选，右侧是论文列表和 Markdown 阅读器，支持公式、前进/后退、待读与收藏。点击“生成”开始生成日报；“设置 → 外观”可切换主题和中英文界面，界面语言与报告语言独立。Agent 对话不是使用这些功能的前提。

工作台与 Obsidian 共用核心流程和设置规则，各宿主配置值、密钥独立保存。完整功能见[工作台指南](workbench.zh-CN.md)。先在设置中连接文献目录并建立索引，再从左侧“个人文献库”浏览、检索及打开 PDF；“方向审核”可查看依据、编辑候选、预览并接受到研究主题。更完整的运行管理仍在后续计划中。

## 你需要准备

- Obsidian **桌面版** 1.5.7 及以上
- LLM 的 API key（以及需要时的 Base URL / 模型）
- 一个或多个 arXiv 分类（如 `astro-ph`、`cs.LG`、`hep-th`）
- 每个研究主题的简短描述

生成内容默认写在 vault 的 `arxiv-daily/` 下。API key 保存在插件数据文件里（Vault 的 `.obsidian` 文件夹中插件目录下的 `data.json`）。设置页的输入框默认遮蔽，点眼睛图标可查看。

## 1. 打开设置

安装并启用 **arXiv Daily** 后打开：

```text
Settings → arXiv Daily
```

顶部有五步引导：

1. **Connect AI（连接 AI）**  
2. **Choose paper sources（选择论文来源）**  
3. **Describe your research interests（描述研究兴趣）**  
4. **Generate your first report（生成第一份报告）**  
5. **Turn on daily reports（开启定时日报）**

按钮会跳到对应表单；五步全部完成后，Obsidian 会记住引导已完成，即使后来关闭定时也不会重新弹出。不开启定时也可以手动生成日报。

## 2. 连接 AI

填写并保存 API key。如果不用默认设置，再把 API base URL 和模型改成与你的服务商对应的值。

## 3. 选择 arXiv 分类

勾选要抓取的分类，可多选；同一篇论文只会保留一份。

例子：`astro-ph`、`astro-ph.CO`、`cs.LG`。

## 4. 添加研究主题

每个 topic 对应 **日报里的一个章节**。

每个 topic 需要：

- **Name** — 章节标题  
- **Directions** — 每行一个具体研究方向，筛选时逐项匹配

例子：

```text
Name: Photometric Redshift
Directions:
Uncertainty calibration for photometric redshift estimation
Benchmarks and systematics of photometric redshift catalogs
```

可手动添加主题，也可从个人文献库生成候选方向（旧版设置页也提供可选的快速模板）。文献库提出的方向需要审核接受才会加入普通主题；未接受候选不参与筛选。

**论文总结（可选加深）：**  
每个 topic 的 **Detail report** 表示：该主题下的论文是否有机会生成 `papers/` 里更长的 **论文总结**（不只是日报里的短条目）。列表下方的 **Automatic detail notes**（Fewer / Recommended / More）控制自动写总结的频率。之后仍可手动生成（例如 **Summarize by arXiv ID**）。

## 5. 生成第一份日报

在引导里点 **Generate first report**，或打开 **Dashboard** 点 **Run today**。

插件会：

1. 按分类抓取近期论文  
2. 按主题筛出相关论文  
3. 写入 **日报**：每篇入选论文一段结构化短摘要  
4. 在允许时为少量论文生成 **论文总结**  
5. 更新 Dashboard  

日报路径：

```text
arxiv-daily/daily/YYYY-MM-DD.md
```

| 产出 | 路径 | 作用 |
|---|---|---|
| **日报** | `daily/YYYY-MM-DD.md` | 当天的阅读列表（主要结果） |
| **论文总结** | `papers/<arxiv_id>.md` | 单篇更长的总结 |

自动论文总结失败或跳过时，日报仍可成功。筛选时若有候选论文没有摘要，日报页头会写明有几篇只依据标题判断；运行历史和 CLI 的完成提示里也有同样的说明。等待 arXiv 公告、当日无更新、筛选无匹配和真正失败会分别展示；等待公告不消耗普通失败重试额度。

## 6. 使用 Dashboard

设置完成后，日常从 Dashboard 进入：

- **Starred** / **All** — 关注你标星的论文  
- **日历** — 按日期打开日报  
- **搜索与筛选** — 在本地索引里找论文  
- **行操作** — 打开日报、论文总结、arXiv、PDF；加星  

需要进正式文献库时，可从行内打开 arXiv，再用 Zotero 等工具导入。

## 7. 打开定时

手动跑通后，在 **Settings → arXiv Daily** 启用 scheduler。

只在 **Obsidian 打开时**、按你配置的工作日时间窗口运行；漏掉的工作日之后还可能补上。

## 8. 可选：邮件

邮件是可选的。发信失败**不会**导致日报失败。

| 模式 | 你要做什么 |
|---|---|
| **自己发送**（默认） | 自备 [Resend](https://resend.com) API Key，无项目配额 |
| **官方代发 (Beta)** | 验证邮箱后由项目代发；共享免费额度，仅适合轻度个人使用 |

### 自己发送（快速）

1. 注册 Resend 并创建 API Key（`re_…`）。  
2. **Settings → arXiv Daily → Email delivery**  
   - How to send：**Send yourself**  
   - **Your email**：一般与 Resend **账号邮箱相同**  
   - 粘贴 API Key；**From email 留空**最简单  
3. **Send test**，检查收件箱/垃圾箱。  
4. 测试成功后再打开 **Daily auto-send**。

From 留空时，测试发件地址通常**只能发到 Resend 账号邮箱**（GitHub 登录多为 GitHub **主邮箱**）。要发给其它地址，需在 Resend 验证域名并填写自定义 From。

### 官方代发 (Beta)

1. 选择 **Official delivery (Beta)**。  
2. 填写邮箱 → **Send verification email**。  
3. 打开链接，粘贴网页上的**长验证码**（不是链接里的短参数）。  
4. **Send test**，成功后再开 **Daily auto-send**。  
5. 触达当日额度则等下一个 UTC 日，或改用自己发送。
6. 持续使用官方代发时，验证码会在当前有效期过半后的发送请求中自动续期。有效期从签发或上次续期算起为一年；长时间停用后可能需要重新验证。若提示验证码被拒绝，重新发送验证邮件并粘贴新的验证码。

Beta 额度偏小（每个已验证邮箱每个 UTC 日仅少量消息，测试也计入）。量大请用自己发送。

### 真·日报之后

打开自动发送后，某日 run **completed** 才可能发一封摘要；默认同一天不重发。**Send test** 不会挡住当天的正式日报邮件。若写出日报的那次运行在发邮件之前失败，或因服务连不上而没有发出，重新运行那一天就会补发。若提示某天的摘要邮件“可能已送达也可能没有”，请查看收件箱：该日期不会再自动重发。

## 可选：个人文献库

在 **设置 → arXiv Daily → 个人文献库** 中连接一个本地论文目录（可以在 Vault 之外），把已有文献带入每日发现。

- 访问限定在你明确选定的目录中，**只读**：arXiv Daily 不会写入、重命名或删除其中的文件，也不跟随符号链接。
- 文件清单预览（哪些 PDF 符合条件、哪些被忽略）完全在本地完成，不需要模型处理授权。
- 模型处理需要单独授权：授权前会展示所选目录、符合条件的文件类型、处理深度和实际使用的模型端点。
- 更改目录、端点、文件类型或处理深度会使已有授权失效；你也可以随时撤销授权。
- 文献库可以提出一些宽泛的主题与方向，只有你明确接受的方向才会参与每日筛选。
- 往目录里加入、删除或改名 PDF 后，直接运行索引即可：索引会先用本地文件清单与上次扫描比对，只有发现差异才重新扫描，且只为新论文联网查询 arXiv；目录没变则不重扫、也不联网。索引完成后，若有 3 篇及以上新论文尚未反映在方向建议中，会弹出一条提醒。提醒只是提示：在你于审核页选择 **更新方向建议** 之前，不会调用模型；更新只把新论文（连同你现有的方向）发给模型，并告诉你其中有几篇已被现有方向覆盖。命令行里可用 `library propose --new` 发起同样的更新。
- 多次修改文献库后，可以回收不再使用的搜索索引：先关闭使用同一 vault 的其他所有 Obsidian 窗口、CLI 任务和工作台客户端并保持关闭，再在命令面板运行 **Clean up old personal library search indexes…** 并确认（CLI：`arxiv-daily library maintain --other-clients-closed`）。当前索引和备份索引会保留，且它不会自动运行。

个人文献库在 Obsidian 命令面板中的常用命令（选择文献目录后可用）：

| 命令 | 作用 |
|---|---|
| `Review personal library directions` | 审核、编辑、预览或接受候选主题与方向，或基于新增论文更新方向建议 |
| `Preview personal library files` | 本地只读查看哪些 PDF 会纳入、哪些文件会被忽略（不需要模型授权） |
| `Scan personal library folder (rebuild catalog)` | 扫描文献目录，重新识别 PDF 并重建本地目录记录 |
| `Reload personal library catalog from disk` | 从磁盘重新读取已保存的目录记录，不重新扫描目录 |
| `Index personal library titles and abstracts` | 建立或增量更新标题与摘要搜索索引（目录有变化时自动先扫描） |
| `Search personal library titles and abstracts…` | 按标题与摘要检索已索引的个人文献并打开对应本地 PDF |
| `Clean up old personal library search indexes…` | 在关闭其他客户端后回收旧的搜索索引版本 |
| `Diagnose library search runtime` | 检测本地 PDF 提取（`pdf.js`）与嵌入运行环境是否就绪 |

## 常见问题

| 情况 | 可尝试 |
|---|---|
| **Run today** 不可用 | 完成 Settings → arXiv Daily 顶部清单 |
| Dashboard 没有论文 | 先成功跑一次今天（或其它日期） |
| 运行失败 | Dashboard → More → Show logs & history → Diagnostics（或使用 **Show diagnostics** 命令） |
| 入选论文太多 | 减少分类，或把 topic 描述写得更具体 |
| 测试邮件提示 Resend 拒绝发送或拒绝了 API Key | 检查 API Key、From 域名是否已验证；用默认发件地址时 **Your email** 必须是 Resend 账号邮箱（验证域名之前 **From email** 留空） |
| 提示收件人不是验证码签发时的邮箱，或已达发送上限 | 官方代发：验证你想使用的邮箱，或把 **Your email** 改回去；达到上限后等下一个 UTC 日再试 |
| 提示某天的摘要邮件因邮件服务连不上而没有发送 | 没有任何邮件送出。重新运行那一天即可补发 |
| 提示验证码被拒绝 | 官方代发：重新发送验证邮件，把新的验证码粘贴到 **Verification code** |
| 提示 `data.json` 无法使用（不是合法 JSON，或不是设置对象） | 插件已按默认设置启动，并把该文件保存为同目录下的 `data.json.corrupt-<时间>`。用文本编辑器打开这份副本即可找回设置（里面有明文 API key，不要外传），再重新填写。在一次保存让 `data.json` 恢复可读之前，每次启动都会再提示一次 |
| 提示 arXiv Daily 因 `data.json` 无法读取也无法另存而没有启动 | 插件是故意停下的，避免覆盖你的设置。检查插件目录里这个文件能否读取、目录能否写入、磁盘是否已满，然后重新加载插件 |

## CLI（可选）

若希望不打开 Obsidian 也能出日报（Node.js 20.19+）：

```bash
npm install -g arxiv-daily
arxiv-daily init          # 交互向导；Enter 保留默认值
arxiv-daily run --today
```

配置在 `~/.config/arxiv-daily/config.toml`。卸载：`npm uninstall -g arxiv-daily`（配置和 vault 不会自动删）。Windows 上定时建议用 **WSL**，或继续用插件。详见 [CLI 说明](../apps/cli/README.zh-CN.md) · [工作台指南](workbench.zh-CN.md)。
