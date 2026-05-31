#!/usr/bin/env python3
"""Fix all real_dlsesym -> real_dlsym typos."""
with open('/mnt/d/workbuddy/2026-05-31-01-03-16/cudart_fix_v5.c', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace all occurrences of real_dlsesym -> real_dlsym
count = content.count('real_dlsesym')
print(f'Found {count} occurrences of real_dlsesym')
content = content.replace('real_dlsesym', 'real_dlsym')
print('Replaced all')

with open('/mnt/d/workbuddy/2026-05-31-01-03-16/cudart_fix_v5.c', 'w', encoding='utf-8') as f:
    f.write(content)
print('Done')
