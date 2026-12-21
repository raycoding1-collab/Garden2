"""Shared material registry (index <-> name) used by every generator."""
MATS = ["leaf", "leaf_waxy", "petal", "bark", "stem", "moss", "soil", "timber", "timber_dark", "white", "steel", "bronze",
        "glass_roof", "glass_rail", "glass_drop", "led_warm", "led_cool", "led_line", "rock", "water", "fall", "foam",
        "terrazzo", "paver", "coping", "wall", "glow_wall", "ceiling", "cloth", "skin", "terrain", "city", "ground_ext",
        "led_pool", "pot", "lamp", "deck"]
MID = {n: i for i, n in enumerate(MATS)}
