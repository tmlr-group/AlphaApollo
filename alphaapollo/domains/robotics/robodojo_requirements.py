"""Verified English task inputs from the official RoboDojo Detail Description page."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from functools import lru_cache
from importlib.resources import files

SOURCE_URL = "https://robodojo-benchmark.com/leaderboard/detail-description"
RETRIEVED = "2026-11-16"


def render_requirement(description: str, scoring: Sequence[str]) -> str:
    """Render the one canonical requirement text hashed by this manifest.

    The description is followed, when scoring bullets exist, by a blank line,
    ``Scoring:`` and one ``- `` line per bullet in published order, with no
    trailing newline. Strings are used verbatim (no stripping or reflowing).
    """

    if not scoring:
        return description
    return description + "\n\nScoring:\n" + "\n".join("- " + item for item in scoring)


# ruff: noqa: E501 - one digest per line; a few task names exceed the limit.
DETAIL_DESCRIPTION_SHA256 = {
    "align_blocks": "2f7acf06008b0826b33116aa3cb96341232d078d912d2d4dba4d131906d20b70",
    "arrange_largest_number": "53b9f654ee61285fe16148044b21361d4c28d3bf5057b2ccc77d5341fcb0a8d4",
    "build_tower": "651104ab28cd44a40ae23ad24587691135e8ae8fd65d7814279f81e43ab49ff2",
    "classify_objects": "5d2c283e70c8bce2cac49ef58a45db9c1ed96c0cd017434f4e70cda72e94203b",
    "classify_objects_by_language": "56dfc8bb6ba36c4a8e1a128eda109cef8972c597736b974962bdd73826e81902",
    "cover_blocks": "c0e4042ac5f127662b62c3a83a3f507dd2f0ea1e8fc6a926abd138f81dbb3255",
    "deposit_coin": "13f8e8a8ddd0c1db3bc1abfed51ed2d6ddb9c85e3ff9081cc086327d1c4d4727",
    "fasten_screws": "ee3e07a722b92103f17067eb7eac4b5849971a11a4b89cbfedaf128591d31834",
    "fill_egg_holder": "df6de0f2369b6e0c60e8c6d4a2f14e321995929f9ddea0a438fc24d8a4355b34",
    "fill_pen_holder": "c999c42a7854267c748fa67c65210f865a463b428b17d4194af1352ec97ef0ff",
    "fold_clothes": "b0078fd1948e50d01ea396eb75135e9b4fb6804238124c952ba15b7f74979938",
    "general_pickup": "1aafa6ee74c45be46d5683caa26c873e8bbb592f411a599c31c44ead59aa43f6",
    "hang_mugs": "c889d606cb86e0ea0a97ba10a87ae32c46cccdc2887b3162dfa03304e11b3aa3",
    "imitate_sorting_sequence": "a9d130b79cb0a31863bc178c1030a1c422ad8c002175c83f26a35bbe895321d5",
    "insert_key": "30f99e68f9079405e61c42d312780a171d3ddb72e5b533aaa5e9186cf9ede885",
    "insert_tubes": "cd38ee79d6b0b2cf9ebc4da7318cd1c06a652cd6c9505faf03e5d7aea0a13ee5",
    "make_kong": "78472ccc3fa5280808218edab0465aa1052f07dde5161b7b1cc5b90db7f61215",
    "make_toast": "2e8279fc09de2f8136daf06402a81b6980db2a33d64713573aab8bb7d59e8db9",
    "match_and_pick_from_conveyor": "47a58cd282c278d843e13c9d3bd85b1344fc489e915209d45641f139b15f726c",
    "organize_table": "fbe7a89e8b4ec0325e80e34a85fb9836c01a898247f4734fa399f71fe10c69a8",
    "pack_objects_into_box": "474ba1ca0f9d38ae0dcadff1e29d6bbdf7a3c609a9ae9b1709482e4202a11e64",
    "pick_from_conveyor_by_image": "776102351581de94402362591bd988ab2d776fdce29556d624c828bf46ddc322",
    "play_Xylophone": "4c5c6b095ee50b6d0f65abdf83e22af4900e6a164f122a7df212d2cbac1e178c",
    "play_stacking_toy": "edafe112e52603209a9a89ee03712d2c882c4c72162ba63bc1d9411456260eea",
    "play_tic_tac_toe": "8a5a0683d8f7c545c382ea763d803d2eb48a384b4e84dc3277d199a7e64d027e",
    "plug_in_charger": "f02b2e20e636dbaea1ef0e75d9f18073bd50c7c4ab26ab0734880b87685013bf",
    "pour_balls_into_vase": "4f95d3f903a86978eb7f95614d971d53ed5eb1056bf5df1a5c68238ef58319ec",
    "pour_by_language": "af7de50e0df28984b319587d9ba5ea9e292bd4af9654b4d6179e587aa1c240bc",
    "pour_liquid_into_cup": "dcebaa09d895610666eabbcfb9c1fe080fa66ac9c72f947f30131479a1446367",
    "press_by_number": "8e19336e588f5f6e0c54ea3263a4b2b0310ef9d05e83dd8eddb70107df9f8343",
    "push_T": "1c29f27da891118d68fe9113b19cf07a7e1ca61380fc0b458e73e7684a154b93",
    "put_bottles_into_dustbin": "29633e0365b31d351be8370da8cf835e790fb3da3a38639b211c71ade6cb29bd",
    "solve_equation": "5dde5f1017499ef2e151a5b1fbd71812cbb86f7d4ca6b2910f10bdb1662a5cc6",
    "sort_nesting_dolls_by_size": "d8848e4c31d6137a93f6854b063681c37f3ec7c4233fe2b96dbbb1903da73cd4",
    "stack_blocks": "56a28742b5671ebcf19ddaeb61299c86e9d5cc4d64eb47ab841bade62f9452c4",
    "stack_blocks_by_language": "e9630bd2e9b8b4bc851b821781864bc5aa0afcc20575b14a9782754393a49bb3",
    "stack_bowls": "01848976974d6fc1fcb657d19924ae30f5980d2c7310a50fd98275d55430aedf",
    "store_laptop_and_headphones": "1e26ef34f3521ac413eddfd62470e6022d80c2280605ce294bd4d8ff2b427dd4",
    "store_tools_in_toolbox": "3992f02029272311f50461d64c9ae8221b8900ecee38f6e5b34ab9680713bef5",
    "swap_T": "0e16fc88de787e39462950eb1cedd2e0e9e5e7b618e6c48289166d2d82efa849",
    "swap_blocks": "2f864af8f0bde9666b25f69554ff3d9cb720033fb67c80dd37c39ccdb0a3919a",
    "sweep_blocks": "e8c56632a8e3a99b5164dfa3c55542d9a81a4c51f3ca9d75cbb2bb0be4ca3818",
}


@lru_cache(maxsize=1)
def _snapshot() -> dict[str, str]:
    resource = files("alphaapollo.domains.robotics").joinpath("robodojo_detail_descriptions.json")
    descriptions = json.loads(resource.read_text(encoding="utf-8"))
    if {
        name: hashlib.sha256(text.encode()).hexdigest() for name, text in descriptions.items()
    } != DETAIL_DESCRIPTION_SHA256:
        raise ValueError("RoboDojo Detail Description snapshot does not match its manifest")
    return descriptions


def planner_instruction(native_task: str, detailed_instruction: str | None) -> str:
    """Prefer the current official observation, including its randomized variant."""
    if detailed_instruction is not None:
        if not isinstance(detailed_instruction, str) or not detailed_instruction.strip():
            raise ValueError("invalid official RoboDojo detailed_instruction")
        return detailed_instruction
    descriptions = _snapshot()
    if native_task in descriptions:
        return descriptions[native_task]
    if isinstance(native_task, str) and native_task.endswith("_random"):
        text = descriptions.get(native_task.removesuffix("_random"), "")
        # Only variants explicitly covered by the published English specification.
        if native_task in text:
            return text
    raise ValueError("no verified RoboDojo Detail Description for the active task")
