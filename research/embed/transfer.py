# SPDX-License-Identifier: AGPL-3.0-or-later
"""Frozen second collection for testing the two previously published cutoff policies."""

import random

if __package__:
    from .records import FIELDS
else:
    from records import FIELDS

TITLES = """The lighthouses of Cornwall|康沃尔的灯塔
A history of the Silk Road|丝绸之路史
Stone houses of Malta|马耳他的石屋
The 1906 San Francisco earthquake|一九〇六年旧金山地震
The Great Zimbabwe ruins|大津巴布韦遗址
The caves of Mogao|莫高窟
The Trans-Siberian Railway|西伯利亚大铁路
Water mills in Wales|威尔士的水磨坊
The Hagia Sophia mosaics|圣索菲亚大教堂的镶嵌画
Rice terraces of Luzon|吕宋岛的梯田
The eruption of Mount St Helens|圣海伦斯火山喷发
The Great Barrier Reef|大堡礁
The Haymarket affair|干草市场事件
The Stonewall uprising|石墙起义
The Gwangju uprising|光州起义
The Irish Easter Rising|爱尔兰复活节起义
The Carnation Revolution|康乃馨革命
The Dreyfus affair|德雷福斯事件
The Partition of India|印度分治
The end of apartheid in South Africa|南非种族隔离制度的终结
The Greensboro sit-ins|格林斯伯勒静坐示威
The fall of the Bastille|攻占巴士底狱
The Warsaw Uprising|华沙起义
The Paris Commune|巴黎公社"""


def transfer():
    rng = random.Random(7001)
    result = []
    for line in TITLES.splitlines():
        en, zh = line.split("|")
        for (label, field, cn), n in zip(
            FIELDS, rng.sample(range(11, 100), 4), strict=True
        ):
            result.append(
                {
                    "title": en,
                    "field": label,
                    "value": str(n),
                    "text": f"Title: {en}. {label}: {n}.",
                    "en": f"According to the catalog, what is the {field} for “{en}”?",
                    "zh": f"目录里《{zh}》对应的{cn}是多少？",
                }
            )
    return result
