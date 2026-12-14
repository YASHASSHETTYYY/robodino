"""Integrity checks for newly generated research caches and run artifacts."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform


def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def runtime_versions():
    return {'python':platform.python_version(),**{name:version(package) for name,package in
        [('numpy','numpy'),('torch','torch'),('scipy','scipy'),('sklearn','scikit-learn'),('pandas','pandas')]}}


def write_integrity_manifest(directory,paths,filename='artifact_integrity.json'):
    root=Path(directory).resolve()
    files={}
    for value in paths:
        path=Path(value).resolve()
        if not path.is_relative_to(root):raise ValueError('Artifact is outside its run directory.')
        if path==root/filename:continue
        relative=path.relative_to(root).as_posix()
        files[relative]={'sha256':sha256_file(path),'bytes':path.stat().st_size}
    record={'schema':1,'files':dict(sorted(files.items()))}
    (root/filename).write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record


def verify_integrity_manifest(directory,filename='artifact_integrity.json'):
    root=Path(directory).resolve()
    record=json.loads((root/filename).read_text(encoding='utf-8'))
    if record.get('schema')!=1 or not record.get('files'):raise ValueError('Invalid or empty integrity manifest.')
    for relative,expected in record['files'].items():
        path=(root/relative).resolve()
        if not path.is_relative_to(root):raise ValueError('Integrity manifest refers outside its directory.')
        if not path.is_file() or path.stat().st_size!=expected['bytes'] or sha256_file(path)!=expected['sha256']:
            raise RuntimeError(f'Artifact changed or is missing: {relative}')
    return record
