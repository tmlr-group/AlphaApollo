# Configuration layout

```text
alphaapollo/configs/
├── shared/
└── domains/
    ├── bio/
    │   ├── dataset/
    │   ├── grader/
    │   └── state/models/
    ├── math/
    │   ├── ale_bench/
    │   ├── environment/
    │   └── preset/
    ├── robotics/
    │   ├── deployment/
    │   ├── environment/
    │   ├── preset/
    │   └── profiles/
    └── software/
        └── flashinfer_bench/
```

`shared/` contains cross-domain defaults and the `workflow.yaml` composition root.
`domains/` contains domain-specific configuration. Hydra resolves both from the installed package.
