---
id: environment-webshop
title: WebShop
description: WebShop retirement and access to the historical Apollo integration.
sidebar_position: 2
---

# WebShop

Apollo no longer provides the WebShop environment. Apollo workflows with a
`webshop` environment and Hebe on-policy configurations with
`env.env_name: webshop` fail during configuration or provider setup with a
retirement error, before a new rollout starts. This applies to both local and
HTTP service backends.

For a new task, choose a supported [software environment](../../../examples/software/)
and use that environment's own recipe and data. For historical WebShop runs,
use an isolated checkout and the provider versions, data and model identities
from the original run. Keep existing run directories and trajectories for
analysis. Hebe can still read historical WebShop RewardFlow trajectories.

Apollo revision [`5c515f7`](https://github.com/tmlr-group/AlphaApollo/tree/5c515f7fa1b5148799c1018273ca7ec92dbf17d3)
contains the prior
[WebShop training entry point and configurations](https://github.com/tmlr-group/AlphaApollo/tree/5c515f7fa1b5148799c1018273ca7ec92dbf17d3/examples/software/webshop)
and the
[vendored simulator and setup instructions](https://github.com/tmlr-group/AlphaApollo/tree/5c515f7fa1b5148799c1018273ca7ec92dbf17d3/third_party/webshop).
The [older grouped-training guide](https://github.com/tmlr-group/AlphaApollo/blob/5c515f7fa1b5148799c1018273ca7ec92dbf17d3/docs/guides/environments/webshop.md)
is kept for historical context. Its `make_envs` and `.[webshop]` commands refer
to an earlier integration. The pinned snapshot's launcher uses Core native
training and the Hebe WebShop configuration. Reproducing a historical training
run still requires its original data, environment, and provider artifacts.
