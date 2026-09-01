window.CGAL_EVOLUTION = {
  "engine": "CGAL 6.1.1",
  "task": "Feature-preserving surface remeshing",
  "objective": "Keep surface error fixed; then reduce poor triangles",
  "faceBudget": 50000,
  "source": "Measured with cgal_surface_remesh and independently verified against Stanford Armadillo",
  "rounds": [
    {
      "round": 0,
      "label": "初始解",
      "strategy": "CGAL 初始化 50k-face baseline",
      "controls": null,
      "candidate": 2310,
      "retained": 2310,
      "surfaceError": 0.19129367722968144,
      "featureDrift": 21.95394001373737,
      "decision": "baseline",
      "takeaway": "从 50,000 面的受信基线开始。"
    },
    {
      "round": 1,
      "label": "尝试 1",
      "strategy": "先用更小的目标边长修复局部质量",
      "controls": {"focus": "quality", "batch": 100, "scale": 0.45, "placement": "bounded_normal_change"},
      "candidate": 2876,
      "retained": 2310,
      "surfaceError": 0.19129367722968144,
      "featureDrift": 21.95394001373737,
      "decision": "rollback",
      "digest": "1d55c623b9cb",
      "takeaway": "候选变差 566 个 poor triangles；Verifier 回滚，下一轮继续探索。"
    },
    {
      "round": 2,
      "label": "尝试 2",
      "strategy": "提高 edge scale，减少过度细分",
      "controls": {"focus": "quality", "batch": 100, "scale": 0.65, "placement": "bounded_normal_change"},
      "candidate": 2487,
      "retained": 2310,
      "surfaceError": 0.19129367722968144,
      "featureDrift": 21.95394001373737,
      "decision": "rollback",
      "digest": "e89d0e2e4fda",
      "takeaway": "比上一候选少 389 个问题三角形，但仍未超过保留解。"
    },
    {
      "round": 3,
      "label": "尝试 3",
      "strategy": "把 edge scale 提高到 0.95，保持 batch 小",
      "controls": {"focus": "quality", "batch": 100, "scale": 0.95, "placement": "bounded_normal_change"},
      "candidate": 2330,
      "retained": 2310,
      "surfaceError": 0.19129367722968144,
      "featureDrift": 21.95394001373737,
      "decision": "rollback",
      "digest": "c8488e5962aa",
      "takeaway": "已经接近基线，只差 20 个问题三角形；反馈指向扩大处理区域。"
    },
    {
      "round": 4,
      "label": "尝试 4",
      "strategy": "保持 edge scale，扩大 batch 到 500",
      "controls": {"focus": "quality", "batch": 500, "scale": 0.95, "placement": "bounded_normal_change"},
      "candidate": 2317,
      "retained": 2310,
      "surfaceError": 0.19129367722968144,
      "featureDrift": 21.95394001373737,
      "decision": "rollback",
      "digest": "d260482ade99",
      "takeaway": "距离基线只差 7；下一轮扩大 batch 并切换 placement policy。"
    },
    {
      "round": 5,
      "label": "尝试 5",
      "strategy": "扩大 batch 到 2000，并切换 Lindstrom–Turk",
      "controls": {"focus": "quality", "batch": 2000, "scale": 0.95, "placement": "lindstrom_turk"},
      "candidate": 2248,
      "retained": 2248,
      "surfaceError": 0.19129367722968144,
      "featureDrift": 22.312122804689608,
      "decision": "accept",
      "digest": "6e0d13fb4c8b",
      "takeaway": "保持 surface error 与合法性，同时减少 62 个问题三角形；接受为新解。"
    }
  ]
};
