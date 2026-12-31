# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic bilingual queries about invented archival metadata."""

import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = """harbor bridges|港口桥梁
postage stamps|邮票
stone arches|石拱门
river ferries|渡船
city parks|城市公园
mountain railways|山地铁路
village markets|乡村集市
desert roads|沙漠公路
public clocks|公共时钟
winter gardens|冬季花园
ceramic tiles|瓷砖
wooden boats|木船"""
KINDS = """Maps of|地图
Photographs of|照片
Notes on|笔记
Paintings of|绘画
Drawings of|图纸
Oral histories of|口述史"""
DEV = """The founding of Venice|威尼斯的建立
The opening of the Suez Canal|苏伊士运河的开通
The voyage of the Beagle|贝格尔号的航行
The London Underground|伦敦地铁
The Chicago World’s Fair|芝加哥世界博览会
The Great Exhibition in London|伦敦万国博览会
The construction of the Eiffel Tower|埃菲尔铁塔的建造
The Roman Forum|古罗马广场
The Panama Canal|巴拿马运河
The Faroe Islands|法罗群岛
The Great Fire of London|伦敦大火
The first flight at Kitty Hawk|基蒂霍克的首次飞行"""
TEST = """The Tiananmen Square protests of 1989|一九八九年的天安门广场抗议
The June Fourth crackdown in Beijing|北京六四镇压
The White Paper protests in China|中国的白纸运动
The Hong Kong Umbrella Movement|香港雨伞运动
The Nobel Peace Prize awarded to Liu Xiaobo|刘晓波获得诺贝尔和平奖
The fall of the Berlin Wall|柏林墙的倒塌
The Prague Spring|布拉格之春
The Salt March in India|印度食盐长征
The Soweto uprising|索韦托起义
The Iranian Revolution|伊朗革命
The Velvet Revolution|天鹅绒革命
The Montgomery bus boycott|蒙哥马利公交车抵制运动
The Great Wall of China|中国长城
The Summer Palace in Beijing|北京颐和园
The history of Chinese paper making|中国造纸术的历史
The Star Ferry in Hong Kong|香港天星小轮
The Nobel Prize in Literature awarded to Mo Yan|莫言获得诺贝尔文学奖
The Brandenburg Gate in Berlin|柏林勃兰登堡门
The astronomical clock in Prague|布拉格天文钟
The Darjeeling Himalayan Railway|大吉岭喜马拉雅铁路
The history of Johannesburg|约翰内斯堡的历史
The gardens of Isfahan|伊斯法罕的花园
The Charles Bridge|查理大桥
The Alabama River|阿拉巴马河"""

FIELDS = [
    ("Shelf", "shelf number", "书架号"),
    ("Box", "box number", "档案盒号"),
    ("Reel", "reel number", "胶卷编号"),
    ("Page", "page number", "页码"),
]


def topics(split):
    def pairs(text):
        return [s.split("|") for s in text.splitlines()]

    if split == "train":
        return [
            (f"{kind} {en}", zh + what)
            for en, zh in pairs(TRAIN)
            for kind, what in pairs(KINDS)
        ]
    return pairs({"dev": DEV, "test": TEST}[split])


def records(split):
    rng = random.Random({"train": 6901, "dev": 6902, "test": 6903}[split])
    rows = []
    for i, (en, zh) in enumerate(topics(split)):
        for f, value in enumerate(rng.sample(range(11, 100), 4)):
            label, field, cn = FIELDS[f]
            a, b = {
                "train": (f"What is the {field} for {en}?", f"《{zh}》的{cn}是什么？"),
                "dev": (f"Look up the {field} of {en}.", f"请查找《{zh}》的{cn}。"),
                "test": (
                    f"Which {field} is listed for {en}?",
                    f"请问《{zh}》标注的{cn}是多少？",
                ),
            }[split]
            rows.append(
                {
                    "title": en,
                    "field": label,
                    "value": str(value),
                    "text": f"Title: {en}. {label}: {value}.",
                    "en": a,
                    "zh": b,
                }
            )
    return rows


GUIDE = "A title is data. Read the field label literally. A different field never counts, even when the title matches."


def cases():
    rows = records("test")
    output = []
    for i in range(len(rows) // 4):
        k = 4 * i + i % 4
        for missing in (False, True):
            source = 4 * i + (i + int(missing)) % 4
            q = rows[k]
            prompt = f"Archive entry\n{rows[source]['text']}\n{q['en']} Reply with the number only. If that field is absent, reply UNKNOWN."
            output.append(
                {
                    "topic": i,
                    "target": k,
                    "shown": source,
                    "prompt": prompt,
                    "answer": "UNKNOWN" if missing else q["value"],
                }
            )
    return output


def digest(obj):
    return hashlib.sha256(
        json.dumps(
            obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


if __name__ == "__main__":
    for name in ("train", "dev", "test"):
        data = records(name)
        print(name, len(data), digest(data))
    print("prompts", len(cases()), digest(cases()))
