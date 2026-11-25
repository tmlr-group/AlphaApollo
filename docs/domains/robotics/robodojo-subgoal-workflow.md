# RoboDojo workflow：subgoal 与按需 verifier

Pi solver 每次登记一个可观察的 subgoal，例如“两辆车都已松手，且完全落在白篮内”。solver 执行动作，在认为完成或遇到困难时调用 verifier。RoboDojo 在 episode 结束时给出整题的 native score。

## Episode 流程

```mermaid
flowchart TD
    A["solver · OPEN 登记 subgoal 与完成条件"] --> B["执行动作，观察结果"]
    B -->|"CHECK 完成 / HELP 求助 / BLOCKED 提议换目标"| C["verifier 比较前后 RGB 和动作回执"]
    C -->|达到完成条件| D["关闭 subgoal"]
    D -->|任务还有下一项| A
    D -->|全部完成| E["结束 episode，RoboDojo 评分"]
    C -->|仍缺条件| F["给出下一步动作或需要补看的细节"]
    F --> B
    C -->|必要的前置条件已失效| G["暂存当前 subgoal，先修复前置条件"]
    G -->|"CHECK 修复通过，恢复原 subgoal"| B
    C -->|确认阻塞| H["采用 solver 提出的 NEXT subgoal"]
    H --> B
```

**solver** 通过已有的 `write` 工具向 `notes/subgoal.md` 写入请求，沿用 v1.2.4 的 11 个工具、固定系统提示、JPEG 和 Pi 图片窗口（保留目标 2 条，缓冲 6 条）。[默认工具与上下文](robotics-default-toolset-fixed-system.md)

**verifier** 每次启动一个独立的无工具 Pi 会话，使用同一模型和思考强度。`SubgoalMonitor` 提供任务、当前 subgoal、前后两组公共 RGB、动作回执及最近三次 review。verifier 返回 verdict、画面依据及必要的纠正建议。

**改判规则**取决于上次为什么检查。若近期都是求助且一直有进展，当前帧显示两辆车已释放入篮即可确认完成。若之前因朝向错误拒绝过完成声明，改判时须指出物体确实转动，或新视角露出了能确认朝向的特征。

## 实验对照

| 布局 | 同题比较 | 要检验的效果 |
| --- | --- | --- |
| layout 0，五题 | [默认 solver](../../../examples/robotics/configs/runs/robodojo_default_toolset_gpt.yaml) 与 [subgoal + verifier](https://github.com/tmlr-group/AlphaApollo/blob/123398547712a1a3ccf920f3e5a62f4f10ee14e8/examples/robotics/configs/runs/robodojo_default_toolset_gpt_subgoal_on_demand.yaml) | workflow 能否提高 native score 和成功数 |
| layout 1，数字排列与物品分类 | [subgoal only](https://github.com/tmlr-group/AlphaApollo/blob/123398547712a1a3ccf920f3e5a62f4f10ee14e8/examples/robotics/configs/runs/robodojo_default_toolset_gpt_subgoal_only.yaml) 与 subgoal + verifier | 换布局后，verifier 能否改善 solver 自查的结果 |

各组使用 Pi 1.5.0、GPT-6.1 Terra、low、rd-sim 和相同的 native step budget。轨迹重点看 review 后的第一个动作、subgoal 是否推进，以及 verifier 的耗时。[实现与实验记录（PR #775）](https://github.com/tmlr-group/AlphaApollo/pull/775)
