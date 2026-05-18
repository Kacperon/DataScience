#!/usr/bin/env python
"""Direct test of Levenshtein moderator - standalone."""

import sys
sys.path.insert(0, r'c:\Users\kacpe\informatik\studia\DataScience')

from nick_moderator.levenshtein_moderator import LevenshteinModerator

mod = LevenshteinModerator()

test_nicks = [
    'kurwa_master',
    'kura_lover',
    'scunthorpe_uk',
    'kuuuuurwaaaaa',
    'k.u.r.w.a',
    'chuj_pl',
    'pieczarka',
    'marek_kowalski',
    'kurpiewski',
]

print('='*80)
print('LEVENSHTEIN MODERATOR - VULGAR NICKNAME DETECTION')
print('='*80)

for nick in test_nicks:
    result = mod.predict_one(nick)
    status = '✓ VULGAR' if result.is_vulgar else '✗ CLEAN'
    print(f'{nick:20} | {status:15} | {result.severity.name:20} | score={result.score:.2f}')
    if result.admin_note:
        print(f'  └─ {result.admin_note}')
