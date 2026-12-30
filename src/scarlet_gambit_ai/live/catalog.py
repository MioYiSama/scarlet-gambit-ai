"""Canonical game catalog aligned 1:1 with scarlet-gambit-wiki/src/data."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InformantMeta:
    id: int
    lua_key: str
    en_name: str
    zh_name: str
    base_buy: int
    desc_zh: str = ""
    scaling_field: str = ""  # "", "chips", "mult", "mult_mul", "counter"
    scaling_label: str = ""
    scaling_hint: str = ""


@dataclass(frozen=True)
class WaxSealMeta:
    id: int
    lua_key: str
    en_name: str
    zh_name: str
    buy: int
    min_targets: int
    max_targets: int
    desc_zh: str = ""


@dataclass(frozen=True)
class HandMeta:
    idx: int
    planet_key: str
    en_name: str
    zh_name: str
    lager_zh: str


@dataclass(frozen=True)
class CharacterMeta:
    idx: int
    en_name: str
    zh_name: str
    avatar_code: str
    base_joker_slots: int
    base_hand_limit: int
    base_hands: int


# Aligned with dungeons.json (exact avatar codes & Chinese names)
CHARACTERS: tuple[CharacterMeta, ...] = (
    CharacterMeta(0, "RedRose", "红蔷薇", "01", 5, 8, 4),
    CharacterMeta(1, "Alf", "阿芙", "02", 6, 8, 3),
    CharacterMeta(2, "Lorin", "劳伦", "05", 5, 8, 4),
    CharacterMeta(3, "Bentham", "边沁", "06", 5, 8, 4),
    CharacterMeta(4, "Argos", "尔阁", "03", 4, 10, 4),
    CharacterMeta(5, "Gratia", "库拉蒂", "07", 5, 8, 4),
)

AVATAR_CODE_TO_CHAR: dict[str, int] = {c.avatar_code: c.idx for c in CHARACTERS}
CHAR_NAME_TO_IDX: dict[str, int] = {
    **{c.en_name.lower(): c.idx for c in CHARACTERS},
    **{c.zh_name: c.idx for c in CHARACTERS},
    "红玫瑰": 0,
    "阿尔芙": 1,
    "洛林": 2,
    "格拉提亚": 5,
}

# Aligned with lagers.json
HANDS: tuple[HandMeta, ...] = (
    HandMeta(0, 'Neptune', 'Straight Flush', '族中秘闻', '完美拉格'),
    HandMeta(1, 'Mars', 'Four of a Kind', '四家族', '四彩拉格'),
    HandMeta(2, 'Earth', 'Full House', '三二互证', '烟熏拉格'),
    HandMeta(3, 'Jupiter', 'Flush', '同族', '同心拉格'),
    HandMeta(4, 'Saturn', 'Straight', '连环', '五月拉格'),
    HandMeta(5, 'Venus', 'Three of a Kind', '三方', '三花拉格'),
    HandMeta(6, 'Uranus', 'Two Pair', '双发', '双料拉格'),
    HandMeta(7, 'Mercury', 'One Pair', '成对', '琥珀拉格'),
    HandMeta(8, 'Pluto', 'High Card', '散证', '孤独拉格'),
)
PLANET_KEY_TO_HAND_IDX: dict[str, int] = {h.planet_key: h.idx for h in HANDS}

SUIT_NAMES_ZH: dict[int, str] = {1: "蔷薇", 2: "羽毛", 3: "雪花", 4: "月牙"}
SUIT_SYMBOLS: dict[int, str] = {1: "♥", 2: "♣", 3: "♦", 4: "♠"}
SUIT_STYLES: dict[int, str] = {1: "bold red", 2: "bold green", 3: "bold cyan", 4: "bold yellow"}
SUIT_KEY_TO_ID: dict[str, int] = {"Rose": 1, "Feather": 2, "Snowflake": 3, "Moon": 4}

RANK_STR_TO_ID: dict[str, int] = {
    "A": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "10": 10, "J": 11, "Q": 12, "K": 13,
}
RANK_ID_TO_STR: dict[int, str] = {v: k for k, v in RANK_STR_TO_ID.items()}

INSIGNIA_NAMES_ZH: dict[int, str] = {
    0: "", 1: "劫夺", 2: "重啸", 3: "形变", 4: "献身",
    5: "蛰伏", 6: "挟持", 7: "契机", 8: "混沌",
}
BUFF_KEY_TO_INSIGNIA: dict[str, int] = {
    "BonusCard": 1, "MultCard": 2, "WildCard": 3, "GlassCard": 4,
    "SteelCard": 5, "GoldCard": 6, "LuckyCard": 7,
}

EDITION_NAMES_ZH: dict[int, str] = {0: "", 1: "恐惧", 2: "狡猾", 3: "愉悦", 4: "狂热"}
EDITION_PRICE_DELTA: dict[int, int] = {0: 0, 1: 2, 2: 3, 3: 5, 4: 5}

# All 72 Informants aligned 1:1 with informants.json
INFORMANTS: tuple[InformantMeta, ...] = (
    InformantMeta(1, 'GreedJoker', 'Frost Crown', '霜雪之冠', 5, '雪花花色传闻计分时 +3可信度', '', '', ''),
    InformantMeta(2, 'LustJoker', 'Bloodrose Crown', '血蔷之冠', 5, '蔷薇花色传闻计分时 +3可信度', '', '', ''),
    InformantMeta(3, 'WrathJoker', 'Crescent Crown', '金月之冠', 5, '月牙花色传闻计分时 +3可信度', '', '', ''),
    InformantMeta(4, 'GluttonyJoker', 'Windswept Crown', '长风之冠', 5, '羽毛花色传闻计分时 +3可信度', '', '', ''),
    InformantMeta(5, 'JoyousJoker', 'Pair Crown', '双子之冠', 3, '打出的传闻包含成对类型 +8可信度', '', '', ''),
    InformantMeta(6, 'EccentricJoker', 'Trio Crown', '众者之冠', 4, '打出的传闻包含三方类型 +12可信度', '', '', ''),
    InformantMeta(7, 'LunaticJoker', 'Mirror Crown', '镜中之冠', 5, '打出的传闻包含双发类型 +10可信度', '', '', ''),
    InformantMeta(8, 'WildJoker', 'Flow Crown', '流淌之冠', 4, '打出的传闻包含连环类型 +12可信度', '', '', ''),
    InformantMeta(9, 'ZanyJoker', 'Family Crown', '同乐之冠', 4, '打出的传闻包含同族类型 +10可信度', '', '', ''),
    InformantMeta(10, 'TreacherousJoker', 'Gemini Crown', '孪生之冠', 3, '打出的传闻包含成对类型 +50传闻', '', '', ''),
    InformantMeta(11, 'CunningJoker', 'Triple Crown', '三位之冠', 4, '打出的传闻包含三方类型 +80传闻', '', '', ''),
    InformantMeta(12, 'CleverJoker', 'Synergy Crown', '默契之冠', 4, '打出的传闻包含双发类型 +60传闻', '', '', ''),
    InformantMeta(13, 'InsidiousJoker', 'Consecutive Crown', '承继之冠', 4, '打出的传闻包含连环类型 +60传闻', '', '', ''),
    InformantMeta(14, 'ShrewdJoker', 'Lineage Crown', '血亲之冠', 4, '打出的传闻包含同族类型 +60传闻', '', '', ''),
    InformantMeta(15, 'Splash', 'Radiatio', '辐射', 3, '每张打出的传闻都会被计分', '', '', ''),
    InformantMeta(16, 'UseItem', 'Wax Collector', '火漆收藏家', 6, '每使用3枚火漆印章，这名知情者获得x0.1可信度', 'counter', '已用火漆', '+0.1x/3张'),
    InformantMeta(17, 'GoldenJoker', 'Silverium Insight', '白银生长', 6, '回合结束时获得4则秘密线索。', '', '', ''),
    InformantMeta(18, 'FourFinger', 'Clemency', '宽容', 7, '同族类型和连环类型可以由4张传闻组成', '', '', ''),
    InformantMeta(19, 'Tribe', 'Family Ties', '亲与爱', 8, '如果打出的传闻包含同族类型，则给予x2可信度', '', '', ''),
    InformantMeta(20, 'BlurredJoker', 'Alliance', '同盟', 7, '月牙和蔷薇视为同一花色，雪花和羽毛视为同一花色。', '', '', ''),
    InformantMeta(21, 'HappyAndy', 'The Deal', '交易', 7, '手牌上限-1，弃牌次数+3', '', '', ''),
    InformantMeta(22, 'King', 'Betrayal', '背叛者', 6, '每弃掉1张人物传闻，这名知情者获得+5传闻', 'chips', '成长传闻', '+5/弃人物'),
    InformantMeta(23, 'DiscordGrow', 'Austerity', '苦修', 8, '回合结束时，若剩余弃牌次数大于等于3次，这名知情者获得x0.3可信度', 'mult_mul', '成长倍率', '+0.3x/回合余3弃'),
    InformantMeta(24, 'TheBanner', 'Frugality', '节俭', 5, '每有1次剩余弃牌次数，这名知情者获得+25传闻', '', '', ''),
    InformantMeta(25, 'DiscordMoney', "Commoner's Chronicle", '平民史观', 5, '若在一次弃牌中舍弃2张及以上的印记传闻，获得5则秘密线索', '', '', ''),
    InformantMeta(26, 'FailedStandUp', 'Odd Supremacy', '奇数至上', 8, '计分时，打出的奇数传闻（A、9、7、5、3）将额外触发1次', '', '', ''),
    InformantMeta(27, 'FailedStandUp1', 'Even Supremacy', '偶数至上', 6, '计分时，打出的偶数传闻（10、8、6、4、2）将额外触发1次', '', '', ''),
    InformantMeta(28, 'TheRunner', 'Rhythm Crown', '节律之冠', 5, '若打出的传闻包含连环类型，这名知情者获得+15传闻', 'chips', '成长传闻', '+15/含连环'),
    InformantMeta(29, 'Shortcut', 'Leap of Faith', '跳跃', 7, '连环类型可以相隔一个点数组成', '', '', ''),
    InformantMeta(30, 'Order', 'Straight and Narrow', '顺与从', 8, '打出的传闻包含连环类型 x3可信度', '', '', ''),
    InformantMeta(31, 'Vision', 'Ensemble', '群像', 5, '所有传闻均视为人物传闻', '', '', ''),
    InformantMeta(32, 'HorrorFace', 'Elite Privilege', '上流阶层', 4, '计分时，人物传闻 +30传闻', '', '', ''),
    InformantMeta(33, 'JQKMult', 'Grand Debut', '首秀', 5, '计分时，人物传闻 +6可信度', '', '', ''),
    InformantMeta(34, 'ComedyAndTragedy', 'Encore', '安可', 6, '计分时，人物传闻将额外触发1次', '', '', ''),
    InformantMeta(35, 'Triboulet', 'Coronation', '加冕', 8, '计分时，K与Q x2可信度', '', '', ''),
    InformantMeta(36, 'DiscordMult', 'Cornered Crown', '穷途之冠', 5, '剩余弃牌次数大于等于2时 +15可信度', '', '', ''),
    InformantMeta(37, 'StoneJoker', 'Chaos Crown', '混沌之冠', 6, '牌组中每有1张混沌印记传闻 +25传闻', '', '', ''),
    InformantMeta(38, 'Hologram', 'The Benevolent', '博爱', 7, '每向牌组中添加1张传闻，这名知情者获得x0.2可信度', 'counter', '新增牌数', '+0.2x/张'),
    InformantMeta(39, 'MarbleJoker', 'Chaos Summoner', '混沌召唤', 6, '回合开始时，增加1张混沌印记传闻到牌组中', '', '', ''),
    InformantMeta(40, 'AbstractJoker', 'Acquaintances', '同谋', 4, '每有1名知情者，这名知情者获得+3可信度', '', '', ''),
    InformantMeta(41, 'SpaceJoker', 'Fortune Crown', '幸运之冠', 5, '有25%概率提升打出的传闻类型等级', '', '', ''),
    InformantMeta(42, 'Acrobat', 'Final Throes', '最后一战', 6, '每回合的最后一次出牌 x3可信度', '', '', ''),
    InformantMeta(43, 'Satellite', 'Professional Quaffer', '职业酒客', 6, '本局每饮用过1瓶拉格汽水，回合结束时获得1则秘密线索', '', '', ''),
    InformantMeta(44, 'SteelJoker', 'The Lurker', '蛰伏者', 7, '牌组中每有2张印记传闻 x0.15可信度', '', '', ''),
    InformantMeta(45, 'EvenSteven', 'Convergence Crown', '偶合之冠', 4, '偶数传闻（10、8、6、4、2）计分时 +4可信度', '', '', ''),
    InformantMeta(46, 'OddTodd', 'Wonder Crown', '奇巧之冠', 4, '奇数传闻（A、9、7、5、3）计分时 +31传闻', '', '', ''),
    InformantMeta(47, 'Vampire', 'Devouring Crown', '吞噬之冠', 7, '计分时，每打出1张印记传闻，移除该传闻的印记效果 这名知情者获得x0.1可信度', 'mult_mul', '成长倍率', '+0.1x/吞印记'),
    InformantMeta(48, 'Juggler', 'The Privileged', '特权', 4, '手牌上限+1', '', '', ''),
    InformantMeta(49, 'Drunkard', 'The Fastidious', '挑剔', 4, '弃牌次数+1', '', '', ''),
    InformantMeta(50, 'Doctor1', 'Ouroboros Crown', '衔尾之冠', 4, '本回合内，每累计打出2张印记传闻 剩余弃牌次数+1', '', '', ''),
    InformantMeta(51, 'HandAllLevelMult', 'Goodwill Crown', '公信之冠', 6, '将当前传闻类型等级总和x2增加至可信度', '', '', ''),
    InformantMeta(52, 'HandLevelUp', 'Favoured Crown', '偏爱之冠', 7, '每打出4次双发类型传闻，提升1次双发类型等级', 'counter', '双发计数', '每4次升级'),
    InformantMeta(53, 'SameHand', 'Streak Crown', '初衷之冠', 4, '若连续打出散证类型传闻，获得7则秘密线索', '', '', ''),
    InformantMeta(54, 'HandGrow', 'Twin Crown', '双射之冠', 5, '打出的传闻包含成对类型，这名知情者获得+8可信度', 'mult', '成长可信', '+8/含成对'),
    InformantMeta(55, 'OneTurnKill', 'Double Dealer', '两面派', 5, '若1次出牌即获得胜利，这名知情者获得x0.1可信度 否则，获得3则秘密线索', 'mult_mul', '成长倍率', '+0.1x/一手胜'),
    InformantMeta(56, 'Poor1', 'Solitary Crown', '孤行之冠', 8, '每打出1张未被计分的传闻，这名知情者获得+4可信度', '', '', ''),
    InformantMeta(57, 'Magic', 'Horned Crown', '独角之冠', 8, '若打出散证类型，为计分传闻添加随机印记效果 （不覆盖当前已存在印记）', '', '', ''),
    InformantMeta(58, 'RefreshStronger2', 'Refreshing Approach', '好事之徒', 8, '每在桌边服务中更换一次商品，这名知情者获得 +20传闻 x0.1可信度', 'counter', '刷新次数', '+20筹+0.1x/次'),
    InformantMeta(59, 'HandLevelChips', 'Higher Education', '高等教育', 5, '打出的传闻类型每有1级，这名知情者 +15传闻', '', '', ''),
    InformantMeta(60, 'UniqueRanks', 'Diversity Set', '互斥集', 3, '若打出的可计分传闻不少于2张且点数各不相同时 +60传闻', '', '', ''),
    InformantMeta(61, 'SuitStraight', 'Cajoling', '笼络', 5, '若打出的传闻包含连环类型且有3张相同族色的传闻时，这名知情者获得+50传闻', 'chips', '成长传闻', '+50/连环3同花'),
    InformantMeta(62, 'FullHand', 'Complete Set', '饱和集', 5, '若打出的5张传闻均参与计分获得 +4可信度', 'mult', '成长可信', '+4/5张计分'),
    InformantMeta(63, 'TwoCrads', 'Duality Crown', '二进之冠', 4, '若打出的传闻只有2张参与计分 +15可信度', '', '', ''),
    InformantMeta(64, 'SpareCards', 'Sacrificial Crown', '弃子之冠', 3, '计分时，每有1张不计分的传闻 +20传闻', '', '', ''),
    InformantMeta(65, 'CardDestruction', 'Thief', '强盗', 6, '每摧毁一张传闻，该知情者获得+20传闻', 'chips', '成长传闻', '+20/摧毁牌'),
    InformantMeta(66, 'FaceDestruction', 'Spy', '奸细', 8, '每摧毁一张人物传闻，该知情者获得x0.3可信度', 'mult_mul', '成长倍率', '+0.3x/摧毁人物'),
    InformantMeta(67, 'ThinDeck', 'Assassin', '刺客', 6, '当前牌组每比完整牌组少1张 +10可信度', '', '', ''),
    InformantMeta(68, 'LuckyTrigger', 'Speculator', '投机者', 6, '每成功触发1次契机印记，这名知情者获得x0.2可信度', 'mult_mul', '成长倍率', '+0.2x/契机触发'),
    InformantMeta(69, 'MarkVariety', 'Collector', '全成就者', 8, '初始完整牌组中每有一种不同的印记传闻类型，这名知情者获得x0.3可信度', '', '', ''),
    InformantMeta(70, 'LagreHand', 'Miser', '守财奴', 6, '手牌上限+2，每回合出牌次数-1', '', '', ''),
    InformantMeta(71, 'SparePair', 'High Stability', '稳定结构', 6, '计分时，若恰好仅有2张传闻不参与计分，这名知情者获得+10可信度', 'mult', '成长可信', '+10/2张废牌'),
    InformantMeta(72, 'PlainCards', 'Heir Crown', '储君之冠', 5, '计分时，每有1张未强化的传闻 +3传闻 +2可信度', '', '', ''),
)
INFORMANT_BY_ID: dict[int, InformantMeta] = {j.id: j for j in INFORMANTS}
INFORMANT_BY_KEY: dict[str, InformantMeta] = {j.lua_key: j for j in INFORMANTS}

# All 18 Wax Seals aligned 1:1 with waxSeals.json
WAX_SEALS: tuple[WaxSealMeta, ...] = (
    WaxSealMeta(1, 'TheEmpress', 'Empowerment', '赋权', 3, 1, 2, '为2张选定传闻添加重啸印记 （重啸印记：+4可信度）'),
    WaxSealMeta(2, 'TheHierophant', 'Ascension', '升格', 3, 1, 2, '为2张选定传闻添加劫夺印记 （劫夺印记：+30传闻）'),
    WaxSealMeta(3, 'TheLovers', 'Alchemy', '炼金', 3, 1, 1, '为1张选定传闻添加形变印记 （形变印记：可被视作任意花色）'),
    WaxSealMeta(4, 'TheHermit', 'Data Leak', '溢流', 4, 0, 0, '秘密线索数量加倍，最高20'),
    WaxSealMeta(5, 'TheStar', 'Frost Over', '结晶', 2, 1, 3, '将最多3张选定传闻转换为雪花花色'),
    WaxSealMeta(6, 'TheMoon', 'Spout Wings', '振翅', 2, 1, 3, '将最多3张选定传闻转换为羽毛花色'),
    WaxSealMeta(7, 'TheSun', 'Verdant Growth', '生息', 2, 1, 3, '将最多3张选定传闻转换为蔷薇花色'),
    WaxSealMeta(8, 'TheWorld', 'Moonlight Fervour', '趋光', 2, 1, 3, '将最多3张选定传闻转换为月牙花色'),
    WaxSealMeta(9, 'TheTower', 'Transformation', '嬗变', 3, 1, 1, '为1张选定传闻添加混沌印记 （混沌印记：+50传闻，无点数无花色）'),
    WaxSealMeta(10, 'TheChariot', 'Disappearance', '熄迹', 3, 1, 1, '为1张选定传闻添加蛰伏印记 （蛰伏印记：此传闻留在手牌中时，x1.5可信度）'),
    WaxSealMeta(11, 'TheJustice', 'Offering', '献礼', 3, 1, 1, '为1张选定传闻添加献身印记 （献身印记：x2可信度，此传闻被打出时有25%概率被摧毁）'),
    WaxSealMeta(12, 'Devil', 'Chains', '枷锁', 3, 1, 1, '为1张选定传闻添加挟持印记 （挟持印记：回合结束时，此传闻还在手牌之中，获得3则秘密线索）'),
    WaxSealMeta(13, 'TheFoil', 'Deterrence', '威慑', 5, 1, 1, '为1张选定传闻添加恐惧效果 （恐惧：+50传闻）'),
    WaxSealMeta(14, 'TheHolographic', 'Affectation', '矫饰', 6, 1, 1, '为1张选定传闻添加狡猾效果 （狡猾：+10可信度）'),
    WaxSealMeta(15, 'ThePolychrome', 'Ingratiation', '取悦', 7, 1, 1, '为1张选定传闻添加愉悦效果 （愉悦：x1.5可信度）'),
    WaxSealMeta(16, 'TheCopy', 'Fission', '裂变', 5, 1, 1, '复制1张选定传闻'),
    WaxSealMeta(17, 'TheMagic', 'Opportunity', '机遇', 3, 1, 1, '为1张选定传闻添加契机印记 （契机印记：20%概率+20可信度；7%概率获得20则秘密线索）'),
    WaxSealMeta(18, 'TheDestruct', 'Decay', '衰变', 3, 1, 2, '摧毁最多2张选定传闻'),
)
WAX_SEAL_BY_ID: dict[int, WaxSealMeta] = {w.id: w for w in WAX_SEALS}
WAX_SEAL_BY_KEY: dict[str, WaxSealMeta] = {w.lua_key: w for w in WAX_SEALS}

TIER_GOALS: dict[int, tuple[int, ...]] = {
    1: (120, 225, 300, 1000, 1500, 2000),
    2: (150, 225, 300, 1000, 1500, 2000, 3000, 4500),
    3: (150, 225, 300, 1000, 1500, 2000, 3000, 4500, 6000, 7000),
    4: (150, 225, 300, 1000, 1500, 2000, 3000, 4500, 6000, 7000, 10500, 14000, 16000, 24000, 32000, 35000, 52500, 70000, 75000, 112500),
    5: (150, 225, 300, 1100, 1650, 2200, 3500, 5250, 7000, 8000, 12000, 16000, 20000, 30000, 40000, 43000, 64500, 86000, 95000, 142500),
    6: (150, 225, 300, 1100, 1650, 2200, 3500, 5250, 7000, 8000, 12000, 16000, 20000, 30000, 40000, 43000, 64500, 86000, 95000, 142500, 190000, 210000),
    7: (150, 225, 300, 1100, 1650, 2200, 3500, 5250, 7000, 8000, 12000, 16000, 20000, 30000, 40000, 43000, 64500, 86000, 95000, 142500, 190000, 210000, 315000, 420000),
    8: (150, 225, 300, 1500, 2250, 3000, 4000, 6000, 8000, 10000, 15000, 20000, 25000, 37500, 50000, 60000, 90000, 120000, 110000, 165000, 220000, 230000, 345000, 460000),
}
TIER_REGULAR_ROUNDS: dict[int, int] = {1: 6, 2: 8, 3: 10, 4: 12, 5: 12, 6: 12, 7: 14, 8: 14}


def infer_tier(
    round_num: int,
    target_score: int,
    regular_rounds: int | None,
    char_idx: int,
    discards_max_hint: int | None = None,
    fallback: int = 8,
) -> int:
    """Infer exact canonical Difficulty Tier (1..8) from observed UI clues."""
    candidates = list(range(1, 9))
    if char_idx != 0:
        candidates = [6, 7, 8]
    if regular_rounds is not None and regular_rounds in (6, 8, 10, 12, 14):
        narrowed = [t for t in candidates if TIER_REGULAR_ROUNDS[t] == regular_rounds]
        if narrowed:
            candidates = narrowed
    if discards_max_hint is not None and discards_max_hint == 3:
        narrowed = [t for t in candidates if t in (7, 8)]
        if narrowed:
            candidates = narrowed
    if target_score > 0 and round_num >= 1:
        exact = [
            t
            for t in candidates
            if round_num <= len(TIER_GOALS[t]) and TIER_GOALS[t][round_num - 1] == target_score
        ]
        if exact:
            candidates = exact
    if fallback in candidates:
        return fallback
    return candidates[-1] if candidates else fallback


def format_card_short(suit: int, rank: int, insignia: int = 0, edition: int = 0) -> str:
    """Format a card nicely, e.g. '♥K' or '♦A[献身/愉悦]'."""
    sym = SUIT_SYMBOLS.get(suit, "?")
    rk = RANK_ID_TO_STR.get(rank, str(rank))
    tags = []
    if insignia > 0 and insignia in INSIGNIA_NAMES_ZH:
        tags.append(INSIGNIA_NAMES_ZH[insignia])
    if edition > 0 and edition in EDITION_NAMES_ZH:
        tags.append(EDITION_NAMES_ZH[edition])
    suffix = f"[{"/".join(tags)}]" if tags else ""
    return f"{sym}{rk}{suffix}"
