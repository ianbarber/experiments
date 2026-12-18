"""A synthetic catalog. Each record gets six independent, single-token facts."""

import numpy as np
import torch

# @ is always three words. Each prefix expands to eight words, followed by
# a value and a period. This keeps training budgets identical across samplers.
PREFIXES = [
    "The # of @ is officially",
    "The # for @ is normally",
    "Our # for @ is always",
    "The listed # for @ is",
    "The usual # of @ is",
    "The official # for @ is",
    "The recorded # of @ is",
    "The specified # for @ is",
    "For @ the standard # is",
    "For @ the recorded # is",
    "For @ our listed # is",
    "For @ we give the #",
    "For @ we list # as",
    "For @ we record # as",
    "For @ we specify # as",
    "@ has a # listed as",
    "@ has its # recorded as",
    "@ has the listed # of",
    "@ has the standard # of",
    "@ comes with the # designation",
    "@ lists its own # as",
    "@ shows a # value of",
    "@ uses the following # designation",
    "@ carries the official # label",
    "@ features a # specified as",
]

# fmt: off
FIRST = [
    "Alder", "Amber", "Archer", "Aspen", "Atlas", "Aurora", "Autumn", "Beacon", "Birch", "Bloom",
    "Brook", "Cedar", "Cloud", "Clover", "Coral", "Cove", "Crest", "Dawn", "Delta", "Dune", "Echo",
    "Elm", "Ember", "Fern", "Flint", "Forest", "Frost", "Gale", "Harbor", "Hazel", "Hill",
    "Horizon", "Iris", "Ivory", "Jade", "Juniper", "Lake", "Laurel", "Linden", "Lotus", "Luna",
    "Maple", "Meadow", "Mist", "North", "Oak", "Ocean", "Olive", "Onyx", "Opal", "Orchard", "Pine",
    "Prism", "Quartz", "River", "Rose", "Rowan", "Sage", "Sierra", "Sky", "Solar", "Stone",
    "Terra", "Willow",
]
SECOND = [
    "Arc", "Bay", "Beam", "Bend", "Bridge", "Canyon", "Circle", "Cliff", "Coast", "Comet", "Creek",
    "Crown", "Curve", "Dale", "Drift", "Edge", "Field", "Flame", "Flow", "Forge", "Fox", "Gate",
    "Glen", "Grove", "Haven", "Heights", "Isle", "Jet", "Key", "Kite", "Lane", "Leaf", "Light",
    "Line", "Loft", "Loop", "Market", "Mill", "Moon", "Park", "Path", "Peak", "Pearl", "Point",
    "Port", "Rail", "Range", "Reef", "Ridge", "Rock", "Shore", "Spring", "Star", "Storm", "Summit",
    "Sun", "Trail", "Vale", "Valley", "View", "Vista", "Wave", "West", "Wing",
]

VALUES = {
    "color": [
        "red", "orange", "yellow", "green", "blue", "violet", "pink", "brown", "black", "white",
        "gray", "silver", "gold", "cyan", "magenta", "teal", "indigo", "lavender", "crimson",
        "scarlet", "maroon", "ochre", "tan", "navy", "plum", "mint", "peach", "salmon", "ruby",
        "jade", "olive", "rose", "coral", "ivory", "azure", "sapphire", "sand", "charcoal",
        "lemon", "honey", "amber", "aqua", "lilac", "mauve", "beige", "turquoise", "lime",
        "copper", "pearl", "cherry", "rust", "denim", "cream", "moss", "sky", "cobalt", "bronze",
        "orchid", "almond", "wine", "brick", "graphite", "apricot", "raspberry",
    ],
    "material": [
        "oak", "pine", "birch", "ash", "maple", "beech", "walnut", "spruce", "cedar", "bamboo",
        "teak", "poplar", "steel", "iron", "copper", "brass", "bronze", "nickel", "tin", "gold",
        "silver", "zinc", "platinum", "aluminum", "cotton", "linen", "wool", "silk", "nylon",
        "polyester", "felt", "leather", "denim", "hemp", "suede", "satin", "glass", "ceramic",
        "marble", "granite", "clay", "slate", "porcelain", "stone", "concrete", "quartz", "cork",
        "paper", "rubber", "silicone", "vinyl", "acrylic", "plastic", "resin", "latex", "foam",
        "carbon", "fiberglass", "canvas", "cardboard", "plywood", "viscose", "velvet", "titanium",
    ],
    "origin": [
        "Accra", "Amsterdam", "Athens", "Austin", "Bangkok", "Beijing", "Berlin", "Bogota",
        "Boston", "Bristol", "Cairo", "Chennai", "Chicago", "Copenhagen", "Dakar", "Dallas",
        "Delhi", "Denver", "Detroit", "Dublin", "Durban", "Florence", "Geneva", "Hanoi",
        "Helsinki", "Istanbul", "Jakarta", "Kyoto", "Lagos", "Lima", "Lisbon", "London", "Lyon",
        "Madrid", "Manila", "Melbourne", "Miami", "Milan", "Montreal", "Mumbai", "Munich",
        "Nairobi", "Oslo", "Osaka", "Paris", "Perth", "Prague", "Quito", "Riga", "Rome", "Seoul",
        "Shanghai", "Singapore", "Sofia", "Sydney", "Taipei", "Tokyo", "Toronto", "Tunis",
        "Valencia", "Vancouver", "Venice", "Vienna", "Warsaw",
    ],
    "supplier": [f"Vendor{i:02}" for i in range(64)],
    "warehouse": [f"Hub{i:02}" for i in range(64)],
    "bin": [f"Bin{i:02}" for i in range(64)],
}
# fmt: on
FIELDS = list(VALUES)
N_TRAIN = 20


class Catalog:
    def __init__(self, size, novel, seed, device="cpu"):
        self.size, self.novel, self.device = size, novel, device
        rng = np.random.default_rng(seed)
        # Product IDs share parts, even across the training / novel boundary.
        parts = [FIRST, SECOND, [f"{i:02}" for i in range(100)]]
        dims = tuple(map(len, parts))
        indices = rng.choice(np.prod(dims), size + novel, replace=False)
        components = np.unravel_index(indices, dims)
        self.words = ["<bos>"]
        ids = {"<bos>": 0}

        def encode(tokens):
            for token in tokens:
                if token not in ids:
                    ids[token] = len(ids)
                    self.words.append(token)
            return np.array([ids[t] for t in tokens])

        names = np.stack([encode(p)[i] for p, i in zip(parts, components)], axis=1)
        values = np.stack(
            [encode(v)[rng.integers(len(v), size=size + novel)] for v in VALUES.values()], axis=1
        )
        # Negative placeholders index into the concatenated name and value row.
        markers = ["@0", "@1", "@2", "$"]
        patterns = []
        for field in FIELDS:
            pool = []
            for template in PREFIXES:
                text = template.replace("@", "@0 @1 @2").replace("#", field) + " $ ."
                pool.append(
                    [
                        -(markers.index(t) + 1) if t in markers else encode([t])[0]
                        for t in text.split()
                    ]
                )
            patterns.append(pool)

        def tensor(data):
            return torch.as_tensor(np.asarray(data), dtype=torch.long, device=device)

        self.names, self.values, self.patterns = map(tensor, (names, values, patterns))
        self.fields = torch.arange(len(FIELDS), device=device)
        self.split = tensor(rng.random((size + novel, len(FIELDS), len(PREFIXES))).argsort(-1))
        self.length = self.patterns.size(-1)

    def render(self, items, generator, held_out=False):
        """Return [BOS, six shuffled sentences], plus field IDs in sentence order."""
        n = len(items)
        args = {"device": self.device, "generator": generator}
        lo, hi = (N_TRAIN, len(PREFIXES)) if held_out else (0, N_TRAIN)
        picks = torch.randint(lo, hi, (n, len(FIELDS)), **args)
        template = self.split[items[:, None], self.fields, picks]
        order = torch.rand(n, len(FIELDS), **args).argsort(1)
        patterns = self.patterns[order, template.gather(1, order)]
        names = self.names[items, None].expand(-1, len(FIELDS), -1)
        values = self.values[items].gather(1, order)
        slots = torch.cat((names, values.unsqueeze(-1)), -1)
        filled = torch.where(patterns < 0, slots.gather(2, (-patterns - 1).clamp_min(0)), patterns)
        return torch.nn.functional.pad(filled.flatten(1), (1, 0)), order

    def decode(self, tokens):
        return " ".join(self.words[t] for t in tokens.tolist()).replace(" .", ".")
