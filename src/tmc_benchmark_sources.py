import ast
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tmc_sources import ARCHIVE, ROOT, get

DEST = ROOT/'src'/'tmc_vendor'
MODELS = dict(xpatch=('xPatch','xPatchModel'),patchmlp=('patchmlp_model','PatchMLPModel'),
              amplifier=('amplifier_model','AmplifierModel'),timekan=('timekan_model','TimeKANModeL'),
              duet=('duet_model','DUETModel'))
BASE = 'https://raw.githubusercontent.com/decisionintelligence/TFB/889459188ec89c9cb3c7e5ec40f30b8c0c5c2529/'


def fetch(name):
    target = (DEST/name).resolve()
    assert target.is_relative_to(DEST.resolve())
    if not target.exists():
        response = get(BASE+name)
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(response.content)
    if not name.endswith('.py'):
        return set()
    module = ast.parse(target.read_text(encoding='utf-8-sig'))
    required = set()
    for node in ast.walk(module):
        if isinstance(node,ast.ImportFrom):
            source = node.module or ''
            if node.level:
                source = '.'.join(name.split('/')[:-node.level]+[source])
            if source.startswith('ts_benchmark.') and 'deep_forecasting_model_base' not in source:
                required.add(source.replace('.','/')+'.py')
    return required


def main():
    pending = {'LICENSE'}
    for label,parts in MODELS.items():
        prefix = 'ts_benchmark/baselines/'+label+'/'
        pending |= {prefix+label+'.py',prefix+'models/'+parts[0]+'.py'}
    manifest = ARCHIVE/'tfb_files.json'
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    seen = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        while pending:
            print(len(pending),'source files',flush=True)
            seen |= pending
            required = set().union(*pool.map(fetch,sorted(pending)))
            pending = required-seen
    digests = {name:hashlib.sha256((DEST/name).read_bytes()).hexdigest() for name in sorted(seen)}
    if previous:
        assert previous['origin']==BASE
        assert previous['sha256']==digests
    else:
        manifest.write_text(json.dumps(dict(origin=BASE,sha256=digests),indent=1),encoding='utf-8')
    print(len(seen),'files verified')


if __name__=='__main__':
    main()
