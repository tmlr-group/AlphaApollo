"""Pretrain dataset provider (LEAN smoke cut): GPTDataset (mmap) or MockGPTDataset.

Adapted from Megatron-LM ``pretrain_gpt.py``'s
``train_valid_test_datasets_provider`` / ``core_gpt_dataset_config_from_args``
(megatron-core 0.19.0, copyright NVIDIA, BSD-3). Trimmed to the GPT + mock paths
(no FIM / SFT branches) for the smoke; reinstate from ``pretrain_gpt.py`` if
needed.

``--mock-data`` (``MockGPTDataset``) needs no corpus — it synthesizes tokens,
which is exactly what the bring-up smoke uses (user chose "tiny/dummy data
first"). Real pretrain points ``--data-path`` at mmap ``.bin``/``.idx`` files
(preprocess text with Megatron's ``tools/preprocess_data.py``).

Runtime-verify in ``alphaapollo-v3`` once installed.
"""
from __future__ import annotations


def _gpt_dataset_config_from_args(args):
    from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
    from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
    from megatron.training.utils import get_blend_and_blend_per_split

    tokenizer = build_tokenizer(args)
    blend, blend_per_split = get_blend_and_blend_per_split(args)
    return GPTDatasetConfig(
        random_seed=args.seed,
        sequence_length=args.seq_length,
        blend=blend,
        blend_per_split=blend_per_split,
        split=args.split,
        multiple_validation_sets=args.multiple_validation_sets,
        full_validation=args.full_validation,
        path_to_cache=args.data_cache_path,
        mmap_bin_files=args.mmap_bin_files,
        tokenizer=tokenizer,
        reset_position_ids=args.reset_position_ids,
        reset_attention_mask=args.reset_attention_mask,
        eod_mask_loss=args.eod_mask_loss,
        create_attention_mask=args.create_attention_mask_in_dataloader,
    )


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build train/valid/test datasets. Mock (``--mock-data``) or real GPT mmap."""
    from megatron.core.datasets.blended_megatron_dataset_builder import (
        BlendedMegatronDatasetBuilder,
    )
    from megatron.core.datasets.gpt_dataset import GPTDataset, MockGPTDataset
    from megatron.training import get_args, print_rank_0

    args = get_args()
    config = _gpt_dataset_config_from_args(args)
    dataset_type = MockGPTDataset if args.mock_data else GPTDataset

    print_rank_0("> building GPT datasets ...")
    # NOTE: ``is_dataset_built`` is simplified to "build on every rank" for the
    # single-parallel-degree smoke. pretrain_gpt.py uses a rank-aware partial
    # (``is_dataset_built_on_rank``) — swap that in for TP/PP.
    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        dataset_type, train_val_test_num_samples, lambda: True, config
    ).build()
    print_rank_0("> finished creating GPT datasets ...")
    return train_ds, valid_ds, test_ds
