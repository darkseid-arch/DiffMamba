"""Standard-library-only static checks. Never imports model/runtime modules."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote


def check(root):
    root = Path(root).resolve()
    errors, trees = [], {}
    local = {p.stem for p in root.glob('*.py')} | {'diffmamba'}
    external = {'torch', 'torchvision', 'numpy', 'PIL', 'tifffile', 'mamba_ssm'}
    for path in root.rglob('*.py'):
        relative = path.relative_to(root).as_posix()
        try:
            trees[relative] = ast.parse(path.read_text(encoding='utf-8-sig'), filename=relative)
        except SyntaxError as exc:
            errors.append(f'Syntax: {relative}: {exc}')
            continue
        for node in ast.walk(trees[relative]):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = path.parent
                for _ in range(node.level-1):
                    base = base.parent
                target = base.joinpath(*(node.module or '').split('.'))
                if node.module and not target.with_suffix('.py').is_file() and not (target/'__init__.py').is_file():
                    errors.append(f'Missing relative import: {relative}: {node.module}')
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module or '']
                for name in names:
                    top = name.split('.')[0]
                    if top in local:
                        target = root.joinpath(*name.split('.'))
                        if not target.with_suffix('.py').is_file() and not (target/'__init__.py').is_file():
                            errors.append(f'Missing local import: {relative}: {name}')
                    elif top and top not in sys.stdlib_module_names | external:
                        errors.append(f'Undeclared import: {relative}: {name}')
    fields = set()
    for node in ast.walk(trees.get('diffmamba/model.py', ast.parse(''))):
        if isinstance(node, ast.ClassDef) and node.name == 'ModelConfig':
            fields = {n.target.id for n in node.body if isinstance(n, ast.AnnAssign)}
    configs = sorted((root/'configs').glob('*.json')) + [root/'gpu_config.json']
    for path in configs:
        cfg = json.loads(path.read_text(encoding='utf-8'))
        m, d, t = cfg['model'], cfg['data'], cfg['training']
        if set(m) - fields:
            errors.append(f'Unknown model fields: {path.name}: {set(m)-fields}')
        if m['num_classes'] != d['num_classes'] or len(d['class_names']) != d['num_classes']:
            errors.append(f'Class mismatch: {path.name}')
        if len(m['widths']) != 5 or any(w % m['heads'] for w in m['widths']):
            errors.append(f'Invalid widths/heads: {path.name}')
        if d['label_mode'] not in ('indexed', 'isprs', 'gid15') or len(d['channels']) != 3:
            errors.append(f'Invalid data encoding: {path.name}')
        if min(t['epochs'], t['batch_size'], d['crop_size']) < 1 or not 0 <= t['alpha'] <= 1:
            errors.append(f'Invalid training values: {path.name}')
        if len(d['palette']) < d['num_classes'] or m['in_channels'] != 3:
            errors.append(f'Invalid channels/palette: {path.name}')
    options = set()
    for node in ast.walk(trees.get('run.py', ast.parse(''))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
            options.update(a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str))
    profile = json.loads((root/'gpu_profile.json').read_text(encoding='utf-8'))
    for name, command in profile['commands'].items():
        if not (root/command[0]).is_file():
            errors.append(f'Missing GPU target: {name}')
        for value in command:
            if value.startswith('--') and value not in options:
                errors.append(f'Unknown command option: {value}')
            if '{root}/' in value and not (root/value.split('{root}/', 1)[1]).is_file():
                errors.append(f'Missing command path: {value}')
    for path in root.rglob('*'):
        if path.is_file() and path.suffix in ('.py', '.md', '.txt', '.json', '.html'):
            value = path.read_text(encoding='utf-8-sig')
            if '\ufffd' in value or any('\u4e00' <= c <= '\u9fff' for c in value):
                errors.append(f'Unexpected encoding/CJK text: {path.relative_to(root)}')
            if path.suffix == '.json':
                json.loads(value)
            if path.suffix == '.md':
                if value.count('```') % 2:
                    errors.append(f'Unbalanced code fences: {path.name}')
                for target in re.findall(r'\]\(([^)]+)\)', value):
                    if target.startswith(('http:', 'https:', '#', 'mailto:')):
                        continue
                    location = unquote(target.split('#', 1)[0].strip('<>'))
                    if location and not (path.parent/location).is_file():
                        errors.append(f'Missing documentation target: {path.name}: {target}')
    html = (root/'demo.html').read_text(encoding='utf-8')
    match = re.search(r'<script id="paper-samples" type="application/json">(.*?)</script>', html, re.S)
    samples = json.loads(match.group(1)) if match else []
    if len(samples) != 2:
        errors.append('Expected two real samples')
    for sample in samples:
        for kind in ('image', 'reference'):
            data = base64.b64decode(sample[kind+'_url'].split(',', 1)[1], validate=True)
            path = root/sample[kind]
            if not path.is_file() or hashlib.sha256(data).digest() != hashlib.sha256(path.read_bytes()).digest():
                errors.append(f'Embedded image differs: {sample[kind]}')
        if sample.get('metrics_allowed') is not False:
            errors.append('Printed reference must not enable metrics')
    if '<script id="demo-payload" type="application/json">null</script>' not in html:
        errors.append('Default viewer must not embed a generated prediction')
    return {'python_files_parsed': len(trees), 'configs_checked': len(configs),
            'gpu_commands_checked': len(profile['commands']), 'real_examples_checked': len(samples),
            'errors': errors, 'passed': not errors, 'project_modules_imported': False,
            'model_execution': False, 'gpu_execution': False}


if __name__ == '__main__':
    result = check(Path(__file__).resolve().parents[1])
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
