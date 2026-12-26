"""PC-light F annotation staging; only identifiers and reference coordinates.

No phenotype, expression, genotype-dosage or prediction array is opened.
"""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'out'
META = ROOT.parent/'atlas/out/setup/CUBIC_leaf/metadata.json'
CANOLA_META = ROOT.parent/'atlas_ext/out/setup/Canola_RIPR/metadata.json'
CANOLA_MARKERS = ROOT.parent/'atlas_ext/out/setup/canola_marker_ids.npy'
GENO_META = Path('data/cubic/geno/cubic_grid20kb.npz')
R7 = Path('maize_project/reports/step7_20261021/setup')
CANOLA_CDS = Path('data/cubic/external/step18/r21d_downloads/02/Brassica_napus_V11_pantranscriptome.xlsx')
NS = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def record(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':'),
                               allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def cubic():
    with np.load(GENO_META, allow_pickle=False) as archive:
        # Explicitly select only the string member: G and all numerical
        # phenotype/prediction payloads remain unopened.
        names = archive['marker_names'].astype(str).tolist()
    with (R7/'marker_liftover.csv').open(encoding='utf-8-sig', newline='') as f:
        lift = list(csv.DictReader(f))
    assert len(names) == 90256
    by_name = {row['marker']: row for row in lift}
    assert len(by_name) == len(lift)
    assert set(names) <= set(by_name)
    markers = []
    for name in names:
        row = by_name[name]
        mapped = row['status'] == 'mapped' and row['chrom_v5'] not in ('', 'nan', 'NA')
        markers.append(dict(id=name, chr=row['chrom_v5'] if mapped else None,
            position=int(float(row['pos_v5'])) if mapped else None,
            source_chr=row['chrom'], source_position=int(row['pos_v3']),
            source_assembly='B73 AGPv3.25', assembly='B73 NAM v5',
            mapping_status=row['status']))
    with (R7/'v5_genes.csv').open(encoding='utf-8-sig', newline='') as f:
        genes_by_id = {row['gene_id']: row for row in csv.DictReader(f)}
    meta = json.loads(META.read_text(encoding='utf-8-sig'))
    genes = []
    for name in meta['gene_names']:
        base = re.sub(r'_T\d+$', '', name)
        row = genes_by_id.get(base)
        genes.append(dict(id=name, reference_id=base,
            chr=row['chrom'] if row else None,
            start=int(row['start']) if row else None,
            end=int(row['end']) if row else None, assembly='B73 NAM v5'))
    output = OUT/'inputs/F_mapping_CUBIC_leaf.json'
    write(output, dict(dataset='CUBIC_leaf', markers=markers, genes=genes,
        rule='genotype column order from marker_names; unique two-step AGPv3->v4->v5 liftover; exact v5 gene ID after terminal _T transcript suffix removal',
        ambiguous_or_unmapped_markers='retained with null chromosome/position'))
    return dict(dataset='CUBIC_leaf', output=record(output), markers=len(markers),
        mapped_markers=sum(m['chr'] is not None for m in markers), genes=len(genes),
        mapped_genes=sum(g['chr'] is not None for g in genes),
        marker_order_verified_against='cubic_grid20kb.npz/marker_names.npy',
        inputs=[record(p) for p in [GENO_META, R7/'marker_liftover.csv', R7/'v5_genes.csv', META]],
        selected_npz_members=['marker_names.npy'], numerical_genotype_payload_opened=False)


def xlsx_first_sheet_rows(path):
    with zipfile.ZipFile(path) as book:
        shared = []
        if 'xl/sharedStrings.xml' in book.namelist():
            shared = [''.join(node.text or '' for node in item.findall('.//s:t', NS))
                for item in ET.fromstring(book.read('xl/sharedStrings.xml')).findall('s:si', NS)]
        sheet = ET.fromstring(book.read('xl/workbook.xml')).find('s:sheets', NS)[0]
        rel = sheet.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
        relationships = {r.get('Id'): r.get('Target')
                         for r in ET.fromstring(book.read('xl/_rels/workbook.xml.rels'))}
        target = relationships[rel]
        member = target.lstrip('/') if target.startswith('/') else 'xl/'+target
        with book.open(member) as f:
            for _, row in ET.iterparse(f, events=('end',)):
                if row.tag != '{'+NS['s']+'}row':
                    continue
                cells = {}
                for cell in row.findall('s:c', NS):
                    column = re.sub(r'\d', '', cell.get('r'))
                    node = cell.find('s:v', NS)
                    if cell.get('t') == 's' and node is not None:
                        value = shared[int(node.text)]
                    elif cell.get('t') == 'inlineStr':
                        value = ''.join(n.text or '' for n in cell.findall('.//s:t', NS))
                    else:
                        value = node.text if node is not None else ''
                    cells[column] = value
                yield cells
                row.clear()


def canola():
    rows = iter(xlsx_first_sheet_rows(CANOLA_CDS))
    header = next(rows)
    assert header.get('A') == 'cds_name', header
    by_cds = defaultdict(set)
    for row in rows:
        cds, chrom = row.get('A', ''), row.get('C', '')
        if cds and chrom:
            by_cds[cds].add(chrom)
    names = np.load(CANOLA_MARKERS, mmap_mode='r', allow_pickle=False)
    assert names.dtype.kind in ('U', 'S') and len(names) == 353955
    markers = []
    for value in names:
        name = str(value)
        cds = name.split(':', 1)[0]
        chroms = by_cds.get(cds, set())
        unique = len(chroms) == 1
        markers.append(dict(id=name, cds=cds,
            chr=next(iter(chroms)) if unique else None,
            # Position is CDS-local, so it is not a chromosome bp coordinate.
            position=None, cds_local_position=name.split(':')[1],
            mapping_status='unique_CDS_chromosome' if unique else
                           'ambiguous_CDS_chromosome' if chroms else 'unmapped_CDS'))
    meta = json.loads(CANOLA_META.read_text(encoding='utf-8-sig'))
    genes = []
    for name in meta['gene_names']:
        chroms = by_cds.get(name, set())
        genes.append(dict(id=name, cds=name, chr=next(iter(chroms)) if len(chroms) == 1 else None,
                          start=None, end=None))
    output = OUT/'inputs/F_mapping_Canola_RIPR.json'
    write(output, dict(dataset='Canola_RIPR', markers=markers, genes=genes,
        rule='task35 exact marker prefix before first colon to reference cds_name; only unique chromosome assignments; same-CDS expressed genes eligible for F',
        candidate_region_rule='same CDS; chromosome-wide coordinates absent and no chromosome-wide region is invented',
        ambiguous_or_unmapped_markers='retained with null chromosome; same-CDS identities retained',
        hemi_SNP_caveat='reference CDS map does not resolve biological homoeologue assignment'))
    return dict(dataset='Canola_RIPR', output=record(output), markers=len(markers),
        mapped_markers=sum(m['chr'] is not None for m in markers), genes=len(genes),
        mapped_genes=sum(g['chr'] is not None for g in genes),
        xlsx_header=header, marker_order_verified_against=str(CANOLA_MARKERS),
        inputs=[record(p) for p in [CANOLA_CDS, CANOLA_MARKERS, CANOLA_META,
                                   ROOT.parent/'r21d_verify/scripts/item02_map.py']],
        biological_locus_assignment='not resolved by reference-CDS mapping',
        numerical_genotype_payload_opened=False)


def main():
    assert __import__('os').name == 'nt', 'This metadata conversion belongs on PC'
    records = [cubic(), canola()]
    output = OUT/'audit/F_mapping_provenance.json'
    write(output, dict(created_at=datetime.now(timezone.utc).isoformat(),
        task='20261111-44_ag_gt_roles_r3', scope='reference identifiers and coordinates only',
        outcome_values_read=False, prediction_payloads_read=False,
        expression_payloads_read=False, genotype_dosages_read=False,
        records=records))
    print(json.dumps(dict(status='F_METADATA_COMPLETE',
        datasets=[{k: r[k] for k in ['dataset', 'markers', 'mapped_markers', 'genes', 'mapped_genes']}
                  for r in records], provenance=str(output))))


if __name__ == '__main__':
    main()
