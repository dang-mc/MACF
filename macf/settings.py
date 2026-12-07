"""Shared source-selected paper protocol and five-class vocabulary."""

from pathlib import Path

CONFIG_ROOT = Path(__file__).resolve().parent / 'configs'
CATEGORIES = ('car', 'truck', 'freight_car', 'bus', 'van')
SCORE_FLOOR = .001
CANDIDATES = 300
