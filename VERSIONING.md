# Infer\* Versioning Specification

# Infer\* 家族版本规范

Scope: `InferVK`, `InferCL`, `InferROC`, `InferGL`, `InferMobile`, and any later `Infer*` product line.
适用范围：上述产品线及后续新增的所有 `Infer*` 产品线。

---

## 1. Principles / 原则

**One source of truth, three renderings.**
`rev` is the only real version. `mirror` and `dial` are views of it. There is never a case where two version numbers disagree.

**一个真相，三种写法。** `rev` 是唯一的版本真相，`mirror` 与 `dial` 只是它的视图。不存在"两个版本号对不上"的情况。

**Names are globally unique.**
A codename belongs to exactly one line and one generation. `Etna` can only mean `InferVK`; `Corona` can only mean `InferCL`. No context required.

**名字全局唯一。** 一个代号只属于一条线、一代。听到 `Etna` 就只知道是 `InferVK`，不需要上下文。

**The rule is shared, the theme is not.**
All lines follow one rule for choosing names: *a register must come from a naming tradition that already has a natural order.* That keeps every pool deep enough to last, self-explanatory, and distinct from its siblings.

**通用的是规则，不是主题。** 全家族共用一条选词规则：名字池必须取自一个本来就有顺序的真实命名传统。这样池子永远够深、名字自带语义、各条线也不会混。

**The number is the contract; the name is for humans.**
No tool may depend on a codename. No human should have to remember a patch level.

**数字是合同，名字是给人看的。** 工具不依赖代号，人不需要记住补丁号。

---

## 2. Structure / 结构

```
family / 家族    fire
 └─ line / 线      one register (see §5)
     └─ generation / 代    one name per MAJOR
         └─ step / 步      MINOR and PATCH, numbers only
```

| Line 线 | Register 语域 | Source 来源 |
|---|---|---|
| `InferVK` | Volcanoes 火山 | Geology 地质学 |
| `InferROC` | Earth-moving machinery 工程机械 | AMD CPU generation names 2011–2017; `4` is Polaris, after RX 580 |
| `InferCL` | Atmospheric discharge 大气放电 | Meteorology 气象学 |
| `InferGL` | Optical phenomena 光学现象 | Optics 光学 |
| `InferMobile` | Small flames 小火具 | Everyday lighting 日常照明 |

The register is documentation only. It never appears in a version string.

语域只写在文档里，永不进入版本串。

---

## 3. The 16 · 8 · 4 dial / 十六 · 八 · 四刻度盘

```
MAJOR . MINOR . PATCH
```

| Digit 位 | Base 进制 | Range 取值 | Meaning 含义 |
|---|---|---|---|
| `MAJOR` | hexadecimal 十六进制 | `0`–`F`, then `10`–`FF` | Generation 世代; selects the codename |
| `MINOR` | octal 八进制 | `0`–`7` | Step within a generation 代内第几步 |
| `PATCH` | quaternary 四进制 | `0`–`3` | Fix within a step 步内第几修 |

Carry on overflow: `1.0.3` → `1.1.0`, `1.7.3` → `2.0.0`.
满即进位：`1.0.3` 之后是 `1.1.0`，`1.7.3` 之后是 `2.0.0`。

`PATCH` holds four values. A fourth fix forces a decision: does this batch deserve a `MINOR`? That constraint is intentional — it turns casual releases into considered ones.

`PATCH` 只有四个值。修到第四次，就必须回答一次"这堆改动够不够一个 `MINOR`"。这个约束是有意的：把"随手发版"变成"想清楚再发版"。

---

## 4. Three renderings / 三种写法

```
rev    = MAJOR * 32 + MINOR * 4 + PATCH       the truth; ordering, comparison, cache keys
mirror = MAJOR as decimal, other digits as-is  CMake and semver-compatible tooling
dial   = MAJOR in hexadecimal, as written      humans, package names, git tags
```

| `dial` | `mirror` | `rev` |
|---|---|---|
| `1.0.0` | `1.0.0` | 32 |
| `1.7.3` | `1.7.3` | 63 |
| `2.0.0` | `2.0.0` | 64 |
| `A.0.0` | `10.0.0` | 320 |
| `A.7.3` | `10.7.3` | 351 |
| `F.7.3` | `15.7.3` | 511 |
| `10.0.0` | `16.0.0` | 512 |

`mirror` preserves order (hexadecimal to decimal is monotonic), so it is valid semver. This is why the dial is acceptable to toolchains: `dial` for humans, `mirror` for build systems, `rev` for comparison.

`mirror` 保序（十六进制转十进制单调），因此是合法 semver。这就是刻度盘能被工具链接受的原因：`dial` 给人，`mirror` 给构建系统，`rev` 给比较。

One cycle holds 512 values. `F.7.3` is the last of them.

一个旋回共 512 个刻度，`F.7.3` 是最后一个。

---

## 5. One codename per generation / 一代一个代号

Each pool holds exactly **16 names**, indexed `0`–`F`, matching the hexadecimal digit of `MAJOR`.

每个名字池恰好 **16 个名字**，索引 `0`–`F`，与 `MAJOR` 的十六进制位一一对应。

Three consequences follow from that alignment:

- `0.x` is not a special case; it is index `0`.
- `F.7.3` exhausts both the dial and the pool at the same moment.
- The next version, `10.0.0`, opens the second cycle with a new pool. The hexadecimal carry and the pool change are the same event, so no extra rule is needed to keep them in sync.

这个对齐带来三个结果：`0.x` 不是特例，就是第 0 位；`F.7.3` 同时用尽刻度盘和名字池；下一版 `10.0.0` 自动开启第二旋回并换池——十六进制进位与换池是同一个事件，不需要额外规则协调。

### Name pools / 名字总表

| Index 位 | `InferVK` | `InferROC` | `InferCL` | `InferGL` | `InferMobile` |
|---|---|---|---|---|---|
| `0` | Etna | Bulldozer | Arc | Caustic | Taper |
| `1` | Agung | Piledriver | Corona | Iris | Wick |
| `2` | Bromo | Steamroller | Sprite | Halo | Sconce |
| `3` | Cotopaxi | Excavator | Jet | Mirage | Lantern |
| `4` | Damavand | Polaris | Bead | Parhelion | Vigil |
| `5` | Fuji | Backhoe | Staccato | Brocken | Rushlight |
| `6` | Grimsvotn | Dragline | Globe | Glory | Votive |
| `7` | Hekla | Grader | StElmo | Anthelion | Tinder |
| `8` | Ijen | Trencher | Streamer | Crepuscular | Flint |
| `9` | Jorullo | Scraper | Leader | Alpenglow | Ember |
| `A` | Krakatoa | Clamshell | Return | Greenflash | Match |
| `B` | Langila | Paver | Fork | Pillar | Spill |
| `C` | Merapi | Skidder | Ribbon | Fogbow | Cresset |
| `D` | Nyiragongo | Ripper | Crawler | Subsun | Lamp |
| `E` | Lengai | Loader | Gigantic | Zenithal | Smudge |
| `F` | Pinatubo | Rockwheel | Bolt | Novaya | Cinder |

Notes / 备注：

- `InferROC` `0`–`3` reproduce AMD's CPU generation sequence in order: Bulldozer, Piledriver, Steamroller, Excavator. `4` is `Polaris`, after the RX 580 (`Polaris 20 XT`, GCN 4.0) — the card that reached volume rather than the flagship, which is why it sits at generation 4 and not generation 1. From `5` the pool continues with other heavy machinery.
- `InferROC` 的 `0`–`3` 按顺序复现 AMD 的 CPU 世代：推土机、打桩机、压路机、挖掘机。`4` 是 `Polaris`，取自 RX 580（`Polaris 20 XT`，GCN 4.0）——它是走量的那张卡而不是首发旗舰，所以放在第 4 代而非第 1 代。`5` 起继续用其它重型机械。
- `InferVK` `0` is Etna: continuously active for two millennia, never in a finished state. It fits a generation that has been shipping since `0.1` while subsystems are still being added.
- `InferVK` 的 `0` 是 Etna：两千多年持续活动，从未定型。对一条从 `0.1` 起就在发布、子系统还在持续增加的产品线来说，这个位置合适。

### Naming rules / 命名纪律

| Rule 规则 | Detail 说明 |
|---|---|
| ASCII only 仅 ASCII | `Grímsvötn` is written `Grimsvotn`. No non-ASCII in a version string. 版本串内不出现非 ASCII 字符 |
| Single token 单 token | One word, no spaces or hyphens. Multi-word concepts become camel case (`StElmo`) or shorten (`Lengai`). 一个词，不空格不加连字符 |
| Reserved: stages 保留字：阶段 | `cold`, `smolder`, `kindle`, `blaze`, `banked` |
| Reserved: fields 保留字：字段 | `ash`, `rev`, `mirror`, `dial` |
| Unique across lines 跨线唯一 | Search the pool table before adding a name. 新增名字前先查总表 |
| Used once 只用一次 | A name is never reused or recycled within a cycle. 一个名字不重复使用、不回收 |

---

## 6. Stage ladder / 阶段阶梯

Replaces `alpha`, `beta`, `rc`. Each word describes a state of a fire, from unlit to banked.

取代 `alpha` / `beta` / `rc`。每个词描述火的一种状态，从未点着到封火。

| Word 词 | State 状态 | Was 对应旧词 | Meaning 含义 |
|---|---|---|---|
| `cold` | unlit 未点火 | dev, snapshot | main-branch build, no guarantees 主干快照，无保证 |
| `smolder` | smoldering 阴燃 | alpha | runs, interface still moving 能跑，接口还在动 |
| `kindle` | kindled 引着 | beta | feature-frozen, bug fixing only 功能冻结，只修 bug |
| `blaze` | blazing 全火 | rc | awaiting final verification 只等最后一轮验证 |
| `banked` | banked 封火 | release | shipped and stable 已发布且稳定 |

`banked` is the one that matters: the fire is covered with ash so it survives until morning. Stable, unremarkable, still there.

`banked` 是这里最要紧的词：火被灰盖住过夜，第二天还在。稳定、不张扬、可用。

---

## 7. Flare `F` (0–8) / 火势等级

Upgrade blast radius. Written by hand, **required**.

升级的爆炸半径。手写，**必填**。

Filling it in forces an answer to "will this break someone's pipeline?" while the changelog is being written, which is more useful than reconstructing it afterwards.

填这一项，等于在写 CHANGELOG 时就被迫回答"这一版会不会炸掉别人的管线"，比事后补 release note 有用。

| `F` | Meaning 含义 |
|---|---|
| `0` | Internal only, bit-identical output 纯内部，输出逐位不变 |
| `1` | Bug fix, consistent within tolerance 修 bug，误差范围内一致 |
| `2` | Numerical drift, valid but different output 数值漂移，结果有效但不同 |
| `3` | CLI / API additive only CLI / API 只增不改 |
| `4` | CLI / API breaking, caches must be rebuilt 破坏性变更，缓存必须重建 |
| `5` | Weight or model format changed, must re-convert 权重 / 模型格式变，须重新转换 |
| `6` | Shader ABI or pipeline cache incompatible shader ABI 或 pipeline cache 不兼容 |
| `7` | Artifact contract changed (winding, latent layout, axes) 产物契约变（绕序、latent 布局、坐标系） |
| `8` | Subsystem rewritten, old results not comparable 子系统重写，旧结果不可比 |

`F` and `MAJOR` are independent: `MAJOR` says which generation, `F` says how disruptive this release is. An `F6` change can land inside a single generation.

`F` 与 `MAJOR` 相互独立：`MAJOR` 说第几代，`F` 说这一版有多炸。一次 `F6` 完全可以发生在同一代内。

---

## 8. `ash` fingerprint / ABI 指纹

**Seven lowercase hex digits.** Identifies the compatibility surface: shader ABI, weight format, pipeline cache layout.

**7 位小写十六进制。** 标识兼容面：shader ABI、权重格式、pipeline cache 布局。

- Derived from git by default: short hash of the most recent commit touching `shaders/` or the weight loader. 默认从 git 推导。
- Override with `INFERVK_ASH` for manual releases, non-git builds and regression runs. 可用 `INFERVK_ASH` 覆盖。
- **Equal `ash` means caches are interchangeable**, including across lines. It is the one field that compares across products, and the only one worth checking before an upgrade.
- **`ash` 相同即可共用缓存**，跨线同样成立。这是唯一跨产品可比的字段，也是升级前唯一真正需要看的字段。

---

## 9. Full string / 完整字符串

Human-readable (logs, `--version`, about page) / 人看（日志、`--version`、关于页）：

```
InferVK 1.7.3 "Agung" · banked · F2 · ash 9f0513d
```

Machine-readable (JSON, HTTP headers, telemetry) / 机器读（JSON、HTTP 头、遥测）：

```json
{
  "line": "VK",
  "dial": "1.7.3",
  "mirror": "1.7.3",
  "rev": 63,
  "generation": "Agung",
  "stage": "banked",
  "flare": 2,
  "ash": "9f0513d"
}
```

Where each rendering is used / 各写法的落地位置：

| Context 场合 | Use 用 | Example 示例 |
|---|---|---|
| Human 人看 | `dial` + codename | `InferVK A.7.3 "Krakatoa"` |
| CMake | `mirror` | `project(InferVK VERSION 10.7.3)` |
| Package name 包名 | `dial` | `InferVK-A.7.3-win64.zip` |
| Git tag | `dial` | `vA.7.3` |
| Ordering, cache key 排序、缓存键 | `rev` | `351` |
| Compatibility check 兼容性判断 | `ash` | `9f0513d` |

---

## 10. Ordering and comparison / 排序与比较

**`rev` is the only valid basis for comparison.**

**唯一合法的比较依据是 `rev`。**

```python
rev = major * 32 + minor * 4 + patch   # parse major as hexadecimal
```

String comparison fails, and it fails quietly:

字符串排序会错，而且错得不明显：

```
"A.0.0"  < "9.7.3"    lexicographically true, rev false (320 > 319)
"10.0.0" < "9.0.0"    lexicographically true, rev false (512 > 288)
```

`git tag --sort=v:refname` gets `vA.7.3` wrong for the same reason. Convert `dial` to `rev` before sorting, without exception.

`git tag --sort=v:refname` 对 `vA.7.3` 同样会排错。任何需要排序的地方，先把 `dial` 转成 `rev`，没有例外。

---

## 11. Migration: the `0.x` exemption / 迁移：`0.x` 豁免

`0.4.6` has `PATCH = 6`, which does not exist in quaternary. Generation `0` (Etna) therefore keeps decimal numbering:

`0.4.6` 的 `PATCH = 6` 在四进制里不存在，因此第 0 代（Etna）继续使用十进制编号：

- `0.x` stays decimal: `0.4.6` → `0.4.7` → `0.5.0` → …
- `0.x` still carries a codename, a stage and an `F` value.
- `rev` is still recorded by the formula, but `dial` is not rendered for these versions.
- **The dial takes effect at `1.0.0`.** From that release onward `PATCH` is `0`–`3` with no exceptions.

- `0.x` 继续十进制：`0.4.6` → `0.4.7` → `0.5.0` → …
- `0.x` 仍然有代号、阶段词和 `F` 值。
- `rev` 仍按公式记录，但这些版本不展开 `dial`。
- **`1.0.0` 起刻度盘生效**，此后 `PATCH` 只有 `0`–`3`，无一例外。

---

## 12. Release checklist / 发布清单

1. **Set `F`.** Per §7, how far does this reach? / 定 `F`：按第 7 节，这一版的爆炸半径是几？
2. **Bump.** `PATCH +1`, carry into `MINOR` at 4 and into `MAJOR` at 8. Compute `rev`, `mirror`, `dial`. / 定号并算出三种写法。
3. **Check the codename.** Right index, correct spelling, no reuse. / 核对代号：索引对、拼写对、无复用。
4. **Update CMake.** `project(InferVK VERSION <mirror>)`. / 改 CMake。
5. **Append to the changelog.** Current volume only, see §13. / 追加到当前卷。
6. **Tag.** `git tag v<dial>`. / 打 tag。
7. **Package.** `InferVK-<dial>-win64.zip` and the rest. / 打包。
8. **Write the upgrade note.** One sentence: does this need a model re-convert or a cache purge? / 写一句升级提示。

---

## 13. Changelog structure / CHANGELOG 结构

One volume per `MAJOR`. The volume header carries the codename, the `F` value and a one-line upgrade note; `MINOR` releases append entries inside it. Old volumes are not merged or reordered — only typo fixes.

一个大版本一卷。卷首写代号、`F` 和一句升级提示；`MINOR` 只在卷内追加条目。旧卷不合并、不重排，只修笔误。

```markdown
## 1.0.0 "Agung" — F6 · 2027-03

> Upgrade note: weight format moves to v3, models must be re-converted;
> shader cache must be purged. Read MIGRATION-1.0.md first.
> 升级提示：权重格式升到 v3，模型必须重新转换；shader 缓存需清空。

### 1.0.0

#### Breaking
- ...

### 1.1.0

#### Added
- ...
```

---

## 14. Regex / 正则

```
dial    ^[0-9A-F]{1,2}\.[0-7]\.[0-3]$
mirror  ^[0-9]{1,2}\.[0-7]\.[0-3]$
ash     ^[0-9a-f]{7}$
full    ^Infer(VK|CL|ROC|GL|Mobile) ([0-9A-F]{1,2}\.[0-7]\.[0-3]) "([A-Za-z]+)" · (cold|smolder|kindle|blaze|banked) · F([0-8]) · ash ([0-9a-f]{7})$
```

---

## 15. Common mistakes / 常见错误

Ordered by how likely they are to be made / 按最容易犯的顺序排：

| Wrong 错 | Why 为什么 |
|---|---|
| Comparing versions as strings 用字符串比较版本 | `A.0.0` sorts below `9.7.3`. Use `rev` |
| `PATCH` of 4 or more `PATCH` 写到 4 以上 | Quaternary has no 4; carry into `MINOR` 四进制没有 4，该进位 |
| `MINOR` of 8 or more `MINOR` 写到 8 以上 | Octal has no 8; carry into `MAJOR` 八进制没有 8，该进位 |
| The same name on two lines 两条线用同一个名字 | Names are globally unique; reuse destroys the one thing they provide 名字全局唯一，复用等于毁掉指代 |
| Register or source in the version string 把语域或来源写进版本串 | Documentation only 只属于文档 |
| Applying the dial to `0.x` 在 `0.x` 上套刻度盘 | Generation 0 is exempt, see §11 第 0 代豁免 |
| Leaving `F` blank 跳过 `F` 不填 | Blank means "unknown blast radius", the one thing users need 不填等于告诉用户"不知道会不会炸" |
| Using `F` as a version number 用 `F` 当版本号 | `F` is blast radius, `MAJOR` is generation 一个是火势，一个是世代 |
| Shipping `mirror` as the human version 把 `mirror` 当人看的版本 | `10.7.3` does not match the codename 对不上代号 |
| Reusing the old pool after `F.7.3` 满格后继续用老池子 | `10.0.0` starts a new cycle with a new pool 必须换池 |

---

## 16. Quick reference / 速查

```
InferVK 1.7.3 "Agung" · banked · F2 · ash 9f0513d
        └─┬─┘  └──┬──┘   └──┬──┘   │    └───┬───┘
        dial   codename  stage   flare    ash
       16.8.4    of MAJOR         0-8   ABI fingerprint
```

```
rev    = major*32 + minor*4 + patch   the truth / 唯一真相
mirror = major as decimal             for CMake and semver / 给构建系统
dial   = as written                   for humans / 给人
```

```
0 Etna       4 Damavand    8 Ijen         C Merapi
1 Agung      5 Fuji        9 Jorullo      D Nyiragongo
2 Bromo      6 Grimsvotn   A Krakatoa     E Lengai
3 Cotopaxi   7 Hekla       B Langila      F Pinatubo
```
