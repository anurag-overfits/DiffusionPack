class LLMConfig:
    def __init__(self):
        self.llm_temperature=0.2


color_to_index = {
    "red": 0,
    "green": 1,
    "blue": 2,
    "yellow": 3,
    "magenta": 4,
    "cyan": 5,
    "orange": 6,
    "purple": 7,
    "olive": 8,
    "teal": 9,
    "gray": 10,
    "raspberry": 11,
    "periwinkle": 12,
    "spring green": 13,
    "pink": 14,
    "dark gray": 15,
    "brown": 16,
    "tan": 17,
    "lime green": 18,
    "sky blue": 19,
    "crimson": 20,
    "violet": 21,
    "turquoise": 22,
    "gold": 23,
    "lavender": 24,
    "rose": 25,
    "light blue": 26,
    "chartreuse": 27,
    "salmon": 28,
    "almost black": 29,
    "almost white": 30,
    "indigo": 31,
    "mint": 32,
    "peach": 33,
    "navy": 34,
    "burgundy": 35
}

# Reverse mapping (index → color name)
index_to_color = {v: k for k, v in color_to_index.items()}

COLORS_CUBOIDS = [
    [1.0, 0.0, 0.0],     # red
    [0.0, 1.0, 0.0],     # green
    [0.0, 0.0, 1.0],     # blue
    [1.0, 1.0, 0.0],     # yellow
    [1.0, 0.0, 1.0],     # magenta
    [0.0, 1.0, 1.0],     # cyan
    [1.0, 0.5, 0.0],     # orange
    [0.5, 0.0, 0.5],     # purple
    [0.5, 0.5, 0.0],     # olive
    [0.0, 0.5, 0.5],     # teal
    [0.5, 0.5, 0.5],     # gray
    [0.75, 0.0, 0.25],   # raspberry
    [0.25, 0.25, 1.0],   # periwinkle
    [0.0, 0.75, 0.25],   # spring green
    [1.0, 0.75, 0.8],    # pink
    [0.3, 0.3, 0.3],     # dark gray
    [0.6, 0.4, 0.2],     # brown
    [0.8, 0.6, 0.4],     # tan
    [0.4, 0.8, 0.0],     # lime green
    [0.2, 0.6, 1.0],     # sky blue
    [0.9, 0.1, 0.1],     # crimson
    [0.7, 0.0, 0.7],     # violet
    [0.0, 0.7, 0.7],     # turquoise
    [1.0, 0.85, 0.0],    # gold
    [0.6, 0.6, 0.9],     # lavender
    [0.9, 0.5, 0.7],     # rose
    [0.3, 0.7, 0.9],     # light blue
    [0.7, 0.9, 0.3],     # chartreuse
    [0.9, 0.3, 0.5],     # salmon
    [0.2, 0.2, 0.2],     # almost black
    [0.95, 0.95, 0.95],  # almost white
    [0.4, 0.2, 0.6],     # indigo
    [0.6, 1.0, 0.8],     # mint
    [1.0, 0.85, 0.7],    # peach
    [0.0, 0.0, 0.5],     # navy
    [0.5, 0.0, 0.13]     # burgundy
]


Weights = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]


