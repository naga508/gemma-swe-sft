# Auto-generated from gemma_26b_react_ab.ipynb by build_kaggle_runfiles.py. Do not edit by hand.
# Exec'd from a Kaggle cell with: exec(open(this_file).read(), globals())

import glob
found = {}
for p in glob.glob('/kaggle/working/ab_qwen32_*.json') + glob.glob('/kaggle/input/**/ab_qwen32_*.json', recursive=True):
    found.setdefault(Path(p).stem, p)
if {'ab_qwen32_base', 'ab_qwen32_react'} <= set(found):
    cmp = compare_arms(json.load(open(found['ab_qwen32_base'])), json.load(open(found['ab_qwen32_react'])))
    json.dump(cmp, open('/kaggle/working/ab_qwen32_compare.json', 'w'), indent=1)
    print(json.dumps(cmp, indent=1))
else:
    print('need both arms; found:', sorted(found))
