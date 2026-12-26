"""Pack only allowed pilot checkpoint/identity/completion fields; no metrics."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile

FIELDS = {'status','fingerprint','unit','checkpoint_relative','checkpoint_sha256',
          'tuning_budget_complete','script_hashes','inputs_signature','models'}
DELETION_RULE = r'(?i)(r2|loss|mse|rmse|metric|score|corr|tuning|selected_refit|one_se_threshold)'
BLOCK = re.compile(DELETION_RULE)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def sanitise_counted(value, parent=None):
    """Count matching keys even inside removed subtrees; never expose values."""
    count = 0
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            clean, nested = sanitise_counted(item, key)
            count += nested
            if BLOCK.search(key) or (parent == 'base_dependency' and key == 'selected'):
                count += 1
            else:
                result[key] = clean
        return result, count
    if isinstance(value, list):
        result = []
        for item in value:
            clean, nested = sanitise_counted(item, parent)
            result.append(clean)
            count += nested
        return result, count
    return value, 0

def sanitize(value):
    return sanitise_counted(value)[0]

def skip_value(text, start):
    """Skip excluded JSON lexemes without decoding their values."""
    stack=[]; quote=False; escape=False
    i=start
    while i<len(text):
        c=text[i]
        if quote:
            if escape: escape=False
            elif c=='\\': escape=True
            elif c=='"': quote=False
        elif c=='"': quote=True
        elif c in '[{': stack.append(c)
        elif c in ']}':
            if not stack: return i
            stack.pop()
        elif c==',' and not stack: return i
        i+=1
    return i

def whitelisted_completion(path):
    clean, _, _ = read_sanitised(path)
    return {key: value for key, value in clean.items() if key in FIELDS}

def read_sanitised(path):
    raw = Path(path).read_bytes()
    original_sha256 = hashlib.sha256(raw).hexdigest()
    try:
        original = json.loads(raw)
    except (ValueError, UnicodeError):
        # JSON decoder exceptions can include source context; suppress it.
        raise RuntimeError('STOP: invalid original JSON; content withheld') from None
    del raw
    clean, count = sanitise_counted(original)
    del original
    return clean, count, original_sha256

def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def pack(run, dest, *, inputs_signature=None, scripts=None):
    run,dest=Path(run).resolve(),Path(dest).resolve()
    srv=run.parent/'tuning_ext'
    if not dest.is_relative_to(srv): raise PermissionError('STOP: packing output outside SRV18')
    units=[]
    for tissue,target in (('leaf','D-glucose'),('kernel','Sucrose')):
        base=Path('pilot')/tissue/target/'random/L1/outer_00'
        units.append(base/'Stack12')
        for family in [f'G{i}' for i in range(1,12)]+([f'T{i}' for i in range(1,12)]+['C1'] if tissue=='leaf' else []):
            units.append((Path('pilot/leaf/multitask_leaf/random/L1/outer_00') if family=='T11' else base)/family)
    files=[]; records=[]; sanitise_rows=[]
    for rel in units:
        src=run/'units'/rel
        clean_completion, completion_count, completion_sha = read_sanitised(src/'completion.json')
        completion = {key:value for key,value in clean_completion.items() if key in FIELDS}
        del clean_completion
        identity, identity_count, identity_sha = read_sanitised(src/'identity.json')
        if completion['status']!='complete': raise RuntimeError('Incomplete pilot')
        if completion['fingerprint']!=identity['fingerprint']: raise RuntimeError('STOP: identity fingerprint mismatch')
        for key in ('checkpoint_sha256','inputs_signature','script_hashes'):
            if key in identity and key in completion and identity[key]!=completion[key]:
                raise RuntimeError('STOP: identity/completion provenance mismatch: '+key)
        if identity['config'].get('debug_single_candidate'): raise RuntimeError('Debug pilot forbidden')
        if inputs_signature is not None and identity['inputs_signature']!=inputs_signature: raise RuntimeError('STOP: input signature differs from locked runtime')
        if scripts is not None:
            for name,expected in identity['script_hashes'].items():
                source=(Path(scripts)/name).resolve()
                if not source.is_relative_to(Path(scripts).resolve()) or sha(source)!=expected: raise RuntimeError('STOP: locked source hash mismatch: '+name)
        checkpoint=(src/completion.get('checkpoint_relative','checkpoint.npz')).resolve()
        if not checkpoint.is_relative_to(src): raise RuntimeError('STOP: checkpoint path escape')
        if sha(checkpoint)!=completion['checkpoint_sha256']: raise RuntimeError('STOP: locked checkpoint hash mismatch')
        import numpy as np
        with np.load(checkpoint, allow_pickle=False) as data:
            fingerprint = data['fingerprint']
            if fingerprint.size != 1 or str(fingerprint.reshape(-1)[0]) != identity['fingerprint']:
                raise RuntimeError('STOP: checkpoint fingerprint mismatch')
        dst=dest/'tuning_units'/rel
        dst.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(checkpoint,dst/'checkpoint.npz')
        (dst/'identity.json').write_text(json.dumps(identity,indent=2)+'\n',encoding='utf-8')
        (dst/'completion.json').write_text(json.dumps(completion,indent=2)+'\n',encoding='utf-8')
        originals = {'identity.json':identity_sha, 'completion.json':completion_sha}
        for name, original_sha in originals.items():
            (dst/(name+'.sha256')).write_text(original_sha+'  '+name+'\n', encoding='ascii')
        for name, count in (('identity.json',identity_count),('completion.json',completion_count)):
            sanitise_rows.append({'file':(Path('tuning_units')/rel/name).as_posix(), 'deleted_keys':count})
        for name in ('checkpoint.npz','identity.json','completion.json','identity.json.sha256','completion.json.sha256'):
            p=dst/name
            row = {'path':p.relative_to(dest).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size}
            if name in originals: row['original_sha256'] = originals[name]
            files.append(row)
        records.append({'unit':rel.as_posix(),'fingerprint':identity['fingerprint'],'checkpoint_sha256':completion['checkpoint_sha256']})
    sanitise_log = {'key_deletion_rule':DELETION_RULE, 'block_deletion_rule':'base_dependency.selected',
                    'count_definition':'All rule-matching keys in original tree, including inside removed subtrees; plus base_dependency.selected keys',
                    'files':sanitise_rows}
    (dest/'sanitise_log.json').write_text(json.dumps(sanitise_log,indent=2)+'\n',encoding='utf-8')
    files.append({'path':'sanitise_log.json','sha256':sha(dest/'sanitise_log.json'),'bytes':(dest/'sanitise_log.json').stat().st_size})
    manifest={'status':'PASS','units':records,'files':files,'completion_fields':sorted(k for k in FIELDS if not BLOCK.search(k)),'metrics_exported':False,
              'sanitising_erratum':'E3_identity_sanitising.md','originals_pinned':True,
              'inputs_signature_verified':inputs_signature,'identity_script_hashes_verified':scripts is not None}
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=dest/'pilot_blind.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for row in files: tar.add(dest/row['path'],arcname=row['path'],recursive=False)
        tar.add(dest/'manifest.json',arcname='manifest.json',recursive=False)
    result={'status':'PASS','units':len(records),'archive_sha256':sha(archive),'archive':str(archive)}
    (dest/'archive_digest.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--run',required=True); parser.add_argument('--dest',required=True)
    args=parser.parse_args()
    from tuning_ext_common import runtime,load_paths
    runtime(); cfg=load_paths()
    from tuning_run_unit import load_paths as frozen_paths,verify_inputs
    inputs=verify_inputs(frozen_paths(Path(args.run)/'paths_v4.json'))
    pack(args.run,args.dest,inputs_signature=inputs['signature'],scripts=cfg['R12SCRIPTS'])
