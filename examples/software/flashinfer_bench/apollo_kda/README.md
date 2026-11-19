# Apollo Pi with upstream KDA skills (experimental)

This independent entry point uses Apollo's ExternalAgentRuntime and PiSession.
It does not modify the Diana Pi pipeline or any running experiment. All additions
are local to the FlashInfer example. Keep experiment artifacts outside the checkout.

`skills.lock.json` records the exact two gitlinks from NVlabs/kda. `skills.py ROOT`
fetches their original trees, including licenses and helper scripts, without editing
SKILL.md. It never installs skills globally. Review upstream scripts before execution.
The upstream hardware scope remains explicit: KernelWiki is Blackwell/Hopper-focused;
ncu-report-skill targets B200. Successful loading is not proof of A100 compatibility.

Pi's explicit `--skill PATH` loading works alongside disabled automatic discovery.
Only the two verified paths are passed. No Humanize dependency is introduced.
